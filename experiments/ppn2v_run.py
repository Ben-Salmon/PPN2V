"""Bootstrapped PPN2V with the noise models compared in Low-COSDD.

Each step reads a dataset config (see experiments/*/config.yaml) and writes to its output-dir:

  n2v CONFIG                  Train (Structured) N2V, then save its predictions on training images
                              as pseudo ground truth: pseudo_gt.npz.
  noise-model CONFIG VARIANT  Fit a noise model to the pseudo ground truth: VARIANT/noise_model.*
  train CONFIG VARIANT        Train PN2V with that noise model: VARIANT/last_VARIANT.net
  predict CONFIG VARIANT      Denoise the test images. MMSE estimates are saved to SAVE_DIR/mmse and
                              prior means to SAVE_DIR/prior (unless --no-prior), with the noisy
                              images' file names. pn2v.predict-batch-size tiles (default 1) are
                              denoised at once, and only the first pn2v.max-images 2D images
                              (default all) are denoised. Images already denoised are skipped.

VARIANT is one of cg, cl, dqg, dql, dg, dl (continuous / dequantised / discretised, Gaussian /
logistic), or orig for PPN2V's original GMM noise model with its `min_sigma` floor.

Hyperparameters follow the PPN2V paper and its example notebooks.
"""

import argparse
import glob
import os
import time
from pathlib import Path

import numpy as np
import tifffile
import torch
import yaml

from ppn2v.pn2v import gaussianMixtureNoiseModel, prediction, training
from ppn2v.pn2v.parametricNoiseModel import ParametricNoiseModel
from ppn2v.unet import UNet

VARIANTS = {
    "cg": ("gaussian", "continuous"),
    "cl": ("logistic", "continuous"),
    "dqg": ("gaussian", "dequantised"),
    "dql": ("logistic", "dequantised"),
    "dg": ("gaussian", "discretised"),
    "dl": ("logistic", "discretised"),
    "orig": None,
}
TIF_PATTERNS = ("*.tif", "*.tiff")


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def expand_dirs(specs):
    """Directories matching each of `specs`, which may contain globs and environment variables."""
    if isinstance(specs, str):
        specs = [specs]
    dirs = []
    for spec in specs:
        spec = os.path.expanduser(os.path.expandvars(spec))
        matches = sorted(p for p in glob.glob(spec) if os.path.isdir(p))
        assert matches, f"No directories match {spec}"
        dirs.extend(Path(p) for p in matches)
    return dirs


def tif_files(directory):
    return sorted({f for pattern in TIF_PATTERNS for f in Path(directory).glob(pattern)})


def load_directory(directory, n_files=None, rng=None):
    """A list of the 2D images in the tifs in `directory`, splitting stacks (SYX) and volumes (ZYX)
    into slices, and the directory's (min, max) intensity bounds over the images loaded.
    `n_files` random files are loaded if given, otherwise all of them."""
    files = tif_files(directory)
    assert files, f"No tifs in {directory}"
    if n_files is not None and n_files < len(files):
        files = sorted(rng.choice(files, n_files, replace=False))
    images = []
    for f in files:
        image = tifffile.imread(f)
        assert image.dtype.kind in "ui", f"{f} holds {image.dtype} data, but the discretised noise models need integers"
        images.extend(image.reshape(-1, *image.shape[-2:]))
    bounds = (float(min(im.min() for im in images)), float(max(im.max() for im in images)))
    return images, bounds


def load_movies(dirs, n_files=None, rng=None):
    """A list of the images in every directory, whose shapes can differ between directories,
    and an [n_images, 2] array of each image's directory's bounds."""
    images, bounds = [], []
    for d in dirs:
        ims, b = load_directory(d, n_files, rng)
        print(f"Loaded {len(ims)} images of shape {ims[0].shape} from {d}, bounds {b}")
        images.extend(ims)
        bounds.append(np.tile(np.array(b, dtype=np.float32), (len(ims), 1)))
    return images, np.concatenate(bounds)


def intensity_bounds(cfg, bounds):
    """`bounds` (a (min, max) pair, or an [n, 2] array of them), replaced by the config's
    data.intensity-bounds if it is set. Discretised noise models treat the bounds as clipping
    limits, whose edge bins absorb everything beyond them. The observed minimum and maximum are
    right for data that are clipped there; for data that never reach the detector's limits, such
    as data quantised from a wider range, the limits of the digital range must be given instead,
    or the lowest and highest grey levels are wrongly treated as clipped."""
    override = cfg["data"].get("intensity-bounds")
    if override is None:
        return bounds
    lo, hi = (float(v) for v in override)
    observed = np.asarray(bounds, dtype=np.float32).reshape(-1, 2)
    assert lo <= observed[:, 0].min() and observed[:, 1].max() <= hi, (
        f"Intensities from {observed[:, 0].min()} to {observed[:, 1].max()} lie outside data.intensity-bounds {override}")
    if np.ndim(bounds) == 1:
        return lo, hi
    return np.tile(np.array([lo, hi], dtype=np.float32), (len(bounds), 1))


def load_training_data(cfg):
    """Lists of training and validation images, in their integer dtype to save memory, and their bounds."""
    data = cfg["data"]
    rng = np.random.default_rng(cfg.get("seed", 0))
    n_files = data.get("files-per-directory")
    images, bounds = load_movies(expand_dirs(data["train-dirs"]), n_files, rng)
    if data.get("val-dirs"):
        val_images, val_bounds = load_movies(expand_dirs(data["val-dirs"]), n_files, rng)
    else:
        order = rng.permutation(len(images))
        n_val = max(1, int(round(len(images) * data["val-fraction"])))
        val_images, val_bounds = [images[i] for i in order[:n_val]], bounds[order[:n_val]]
        images, bounds = [images[i] for i in order[n_val:]], bounds[order[n_val:]]
    print(f"{len(images)} training and {len(val_images)} validation images")
    return images, intensity_bounds(cfg, bounds), val_images, intensity_bounds(cfg, val_bounds)


def output_dir(cfg, variant=None):
    out = Path(cfg["output-dir"])
    if variant is not None:
        out = out / variant
    out.mkdir(parents=True, exist_ok=True)
    return out


def noise_model_path(cfg, variant):
    return output_dir(cfg, variant) / ("noise_model.npz" if variant == "orig" else "noise_model.pt")


def load_noise_model(cfg, variant, device):
    path = noise_model_path(cfg, variant)
    if variant == "orig":
        return gaussianMixtureNoiseModel.GaussianMixtureNoiseModel(params=np.load(path), device=device)
    return ParametricNoiseModel.load(path, device=device)


def load_net(path, device):
    # Whole pickled networks, as saved by trainNetwork
    return torch.load(path, map_location=device, weights_only=False)


def train_n2v(cfg):
    p = cfg["n2v"]
    device = get_device()
    images, bounds, val_images, _ = load_training_data(cfg)
    out = output_dir(cfg)
    net = UNet(1, depth=p["depth"])
    training.trainNetwork(
        net=net, trainData=images, valData=val_images, noiseModel=None, postfix="n2v", directory=str(out),
        device=device, numOfEpochs=p["epochs"], stepsPerEpoch=p["steps-per-epoch"],
        virtualBatchSize=p["virtual-batch-size"], batchSize=p["batch-size"], learningRate=p["learning-rate"],
        patchSize=p["patch-size"], numMaskedPixels=p["patch-size"] ** 2 / 32.0,
        structSpan=cfg["struct-span"],
    )

    # Pseudo ground truth for the noise models, from the last network as in the PPN2V notebooks
    net = load_net(out / "last_n2v.net", device)
    rng = np.random.default_rng(cfg.get("seed", 0))
    n = min(p["bootstrap-images"], len(images))
    idx = np.sort(rng.choice(len(images), n, replace=False))
    signal = [
        prediction.tiledPredict(images[i], net, ps=p["predict-patch-size"], overlap=p["predict-overlap"],
                                device=device, noiseModel=None).astype(np.float32)
        for i in idx
    ]
    # Images can differ in shape, so saved as flat arrays of pixels, each with its image's bounds
    np.savez(
        out / "pseudo_gt.npz",
        signal=np.concatenate([s.ravel() for s in signal]),
        observation=np.concatenate([images[i].ravel() for i in idx]),
        bounds=np.concatenate([np.tile(bounds[i], (images[i].size, 1)) for i in idx]),
    )
    print(f"Saved pseudo ground truth of {n} images to {out / 'pseudo_gt.npz'}")


def fit_noise_model(cfg, variant, plot=False):
    p = cfg["noise-model"]
    device = get_device()
    pseudo_gt = np.load(output_dir(cfg) / "pseudo_gt.npz")
    # Flat arrays of pixels, and their [n_pixels, 2] bounds
    signal, observation = pseudo_gt["signal"], pseudo_gt["observation"].astype(np.float32)
    # The pseudo ground truth's bounds are those of its run, so are replaced if the config's have changed since
    bounds = intensity_bounds(cfg, pseudo_gt["bounds"])
    # As in the PPN2V bootstrap notebooks
    min_signal, max_signal = np.percentile(signal, p["lower-clip"]), np.percentile(signal, p["upper-clip"])
    path = noise_model_path(cfg, variant)
    train_args = dict(batchSize=p["batch-size"], n_epochs=p["iterations"], learning_rate=p["learning-rate"],
                      lowerClip=p["lower-clip"], upperClip=p["upper-clip"])
    if variant == "orig":
        model = gaussianMixtureNoiseModel.GaussianMixtureNoiseModel(
            min_signal=min_signal, max_signal=max_signal, path=str(path.parent) + "/", weight=None,
            n_gaussian=p["components"], n_coeff=p["coefficients"], device=device, min_sigma=p["min-sigma"])
        # As a single image, which is how it pairs observations with signals pixel by pixel
        model.train(signal[None], observation[None], name="noise_model_checkpoint.npz", **train_args)
        # GaussianMixtureNoiseModel.train saves only at its first and middle iterations
        model.save(path)
    else:
        distribution, mode = VARIANTS[variant]
        model = ParametricNoiseModel(distribution, mode, min_signal, max_signal, n_components=p["components"],
                                     n_coeff=p["coefficients"], device=device)
        model.train(signal, observation, bounds[:, 0], bounds[:, 1], path, init=p.get("init", "ppn2v"), **train_args)
    if plot:
        plot_noise_model(cfg, variant, signal, observation, bounds, device)


def plot_noise_model(cfg, variant, signal, observation, bounds, device, n_signals=4):
    """p(x|s) at a few signals, over histograms of the observations whose pseudo ground truth is near them."""
    import matplotlib.pyplot as plt

    model = load_noise_model(cfg, variant, device)
    lo, hi = bounds[:, 0].min(), bounds[:, 1].max()
    # From the lowest observation, which is the lower bound unless data.intensity-bounds extends below the data
    start = observation.min()
    queries = np.percentile(signal, np.linspace(5, 95, n_signals))
    fig, axes = plt.subplots(1, n_signals, figsize=(4 * n_signals, 3.5))
    for ax, s in zip(axes, queries):
        near = np.abs(signal - s) < 0.5
        obs = observation[near]
        xs = np.arange(start, min(hi, np.percentile(obs, 99) + 1) + 1)
        ax.hist(obs, bins=np.append(xs, xs[-1] + 1) - 0.5, density=True, color="0.7", label="pseudo GT pairs")
        with torch.no_grad():
            x = torch.from_numpy(xs.astype(np.float32)).to(device)
            log_p = model.log_likelihood(x, torch.full_like(x, float(s)), float(lo), float(hi))
        p_x = log_p.exp().cpu().numpy()
        ax.plot(xs, p_x, color="C3", label=f"{variant} noise model")
        # Log scale, so the mass at the lower bound and the tail are both visible
        ax.set_yscale("log")
        ax.set_ylim(1e-6, 1)
        ax.set_title(f"s = {s:.1f}  ({near.sum()} pixels)\n"
                     f"P(x = {start:.0f}): data {np.mean(obs == start):.3f}, model {p_x[0]:.3f}"
                     f"{'' if start == lo else f'  (bounds {lo:.0f}, {hi:.0f})'}", fontsize=9)
        ax.set_xlabel("observation x")
    axes[0].set_ylabel("p(x | s)")
    axes[0].legend()
    fig.tight_layout()
    path = output_dir(cfg, variant) / "noise_model.png"
    fig.savefig(path, dpi=120)
    print(f"Saved {path}")


def train_pn2v(cfg, variant):
    p = cfg["pn2v"]
    device = get_device()
    images, bounds, val_images, val_bounds = load_training_data(cfg)
    noise_model = load_noise_model(cfg, variant, device)
    net = UNet(p["samples"], depth=p["depth"])
    training.trainNetwork(
        net=net, trainData=images, valData=val_images, noiseModel=noise_model, postfix=variant,
        directory=str(output_dir(cfg, variant)), device=device, numOfEpochs=p["epochs"],
        stepsPerEpoch=p["steps-per-epoch"], virtualBatchSize=p["virtual-batch-size"], batchSize=p["batch-size"],
        learningRate=p["learning-rate"], patchSize=p["patch-size"], numMaskedPixels=p["patch-size"] ** 2 / 32.0,
        trainBounds=bounds, valBounds=val_bounds, structSpan=cfg["struct-span"],
    )


def test_selection(cfg, test_dir):
    """The test files to denoise, each with the shape its results are saved with: all of every file,
    unless pn2v.max-images is set. Then only that many 2D images are denoised, in file order. Stacks
    (evaluate-axes without Z) are cut to their first frames; volumes are only denoised whole, so the
    selection ends at the last volume that fits, but always holds at least one."""
    max_images = cfg["pn2v"].get("max-images")
    volumes = "Z" in cfg.get("evaluate-axes", "SYX")
    selection, total = [], 0
    for f in tif_files(test_dir):
        with tifffile.TiffFile(f) as t:
            shape = tuple(t.series[0].shape)
        n = int(np.prod(shape[:-2]))
        if max_images is not None:
            if total >= max_images:
                break
            if total + n > max_images:
                if volumes and selection:
                    break
                if not volumes:
                    n = max_images - total
                    shape = (n, *shape[-2:])
        selection.append((f, shape))
        total += n
    return selection


def saved_shape(path):
    if not path.is_file():
        return None
    with tifffile.TiffFile(path) as t:
        return tuple(t.series[0].shape)


def predict(cfg, variant, test_dir=None, save_dir=None, save_prior=True):
    p = cfg["pn2v"]
    device = get_device()
    test_dir = Path(os.path.expandvars(test_dir or cfg["data"]["test-dir"]))
    save_dir = Path(save_dir) if save_dir else output_dir(cfg, variant) / "denoised"
    estimates = ("mmse", "prior") if save_prior else ("mmse",)
    selection = test_selection(cfg, test_dir)
    selected = {f.relative_to(test_dir) for f, _ in selection}
    # cosdd-evaluate measures every image in the directory, so none may be left from a larger selection
    extra = [str(f.relative_to(save_dir / e)) for e in estimates for f in tif_files(save_dir / e)
             if f.relative_to(save_dir / e) not in selected]
    assert not extra, (f"{save_dir} holds denoised images that aren't in the test selection "
                       f"(pn2v.max-images {p.get('max-images')}): {', '.join(sorted(set(extra)))}. Delete them first")
    net = load_net(output_dir(cfg, variant) / f"last_{variant}.net", device)
    noise_model = load_noise_model(cfg, variant, device)
    # The bounds of the whole directory, as in training
    bounds = intensity_bounds(cfg, load_directory(test_dir)[1])
    print(f"Denoising {sum(int(np.prod(shape[:-2])) for _, shape in selection)} images in {len(selection)} files "
          f"of {test_dir}, bounds {bounds}")
    for f, shape in selection:
        outs = [save_dir / e / f.relative_to(test_dir) for e in estimates]
        if all(saved_shape(out) == shape for out in outs):
            print(f"Already denoised {f.name}")
            continue
        # Metrics measured before these images were (re)denoised are out of date
        for csv in save_dir.glob("*.csv"):
            print(f"Deleting {csv}, as it was measured on other denoised images")
            csv.unlink()
        start = time.perf_counter()
        image = tifffile.imread(f)
        slices = image.reshape(-1, *image.shape[-2:])[:int(np.prod(shape[:-2]))]
        mmse, prior = [], []
        loaded = time.perf_counter()
        for im in slices:
            means, mse_est = prediction.tiledPredict(im, net, ps=p["predict-patch-size"], overlap=p["predict-overlap"],
                                                     device=device, noiseModel=noise_model, bounds=bounds,
                                                     batchSize=p.get("predict-batch-size", 1))
            prior.append(means)
            mmse.append(mse_est)
        denoised = time.perf_counter()
        for out, result in zip(outs, (mmse, prior)):
            out.parent.mkdir(parents=True, exist_ok=True)
            tifffile.imwrite(out, np.stack(result).reshape(shape).astype(np.float32))
        print(f"Denoised {f.name}: {len(slices)} images of {slices.shape[1:]}, "
              f"{loaded - start:.1f} s loading, {denoised - loaded:.1f} s denoising, {time.perf_counter() - denoised:.1f} s saving")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=["n2v", "noise-model", "train", "predict"])
    parser.add_argument("config")
    parser.add_argument("variant", nargs="?", choices=list(VARIANTS))
    parser.add_argument("--plot", action="store_true", help="noise-model: plot p(x|s) against the pseudo ground truth")
    parser.add_argument("--test-dir", help="predict: directory of noisy images, instead of the config's data.test-dir")
    parser.add_argument("--save-dir", help="predict: where to save results, instead of output-dir/VARIANT/denoised")
    parser.add_argument("--no-prior", action="store_true", help="predict: save only the MMSE estimates, not the prior means")
    args = parser.parse_args()
    if args.step != "n2v" and args.variant is None:
        parser.error(f"{args.step} needs a VARIANT")
    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    np.random.seed(cfg.get("seed", 0))
    torch.manual_seed(cfg.get("seed", 0))

    if args.step == "n2v":
        train_n2v(cfg)
    elif args.step == "noise-model":
        fit_noise_model(cfg, args.variant, args.plot)
    elif args.step == "train":
        train_pn2v(cfg, args.variant)
    else:
        predict(cfg, args.variant, args.test_dir, args.save_dir, save_prior=not args.no_prior)


if __name__ == "__main__":
    main()
