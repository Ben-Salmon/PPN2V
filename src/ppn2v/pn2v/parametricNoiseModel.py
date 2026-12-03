import math

import numpy as np
import torch
import torch.nn.functional as F

from .probability_density_functions import (
    MIN_LOG_SCALE,
    DiscreteGaussian,
    DiscreteLogistic,
    log_logistic_pdf,
    log_normal_pdf,
)
from .utils import fastShuffle

LOG_PDFS = {"gaussian": log_normal_pdf, "logistic": log_logistic_pdf}
DISCRETE_PMFS = {"gaussian": DiscreteGaussian, "logistic": DiscreteLogistic}
MODES = ("continuous", "dequantised", "discretised")


class ParametricNoiseModel:
    """A mixture noise model p(x|s) parameterised like `GaussianMixtureNoiseModel`,
    whose density can be evaluated as continuous, dequantised or discretised.

    The weights, means and variances of the components are polynomials in the
    normalised signal, as in `GaussianMixtureNoiseModel`: the variance
    polynomial has non-negative coefficients, and the means are shifted so the
    mixture's mean equals the signal. There are two differences. There is no
    `min_sigma` floor: scales are only clamped below by `MIN_LOG_SCALE`, the same
    bound as the discretised distributions use. And outside [min_signal, max_signal]
    the parameters are held at their values at the ends of the range, see
    `polynomialRegressor`.

    The variance polynomial is the variance of every component, whatever its
    `distribution`, so a logistic component of variance v has scale sqrt(3v)/pi.

    Log-likelihoods are computed in log space throughout.

    Parameters
    ----------
    distribution: str
        "gaussian" or "logistic".
    mode: str
        "continuous": the density of the observations.
        "dequantised": the density of the observations plus U(-1/2, 1/2) noise
            when `dequantise=True` (training), and of the observations otherwise.
        "discretised": the probability mass of the integer observations between
            the bounds `min_bound` and `max_bound`, with the tails absorbed by the
            bins at the bounds.
    n_components: int
        Number of mixture components.
    n_coeff: int
        Number of coefficients of each polynomial (2 is linear).
    min_signal, max_signal: float
        Signal range that the polynomials' argument is normalised by.
    device: torch.device
    weight: torch.Tensor, optional
        [3*n_components, n_coeff] polynomial coefficients. Initialised as in
        `GaussianMixtureNoiseModel` if None.
    """

    def __init__(self, distribution, mode, min_signal, max_signal, n_components=3, n_coeff=2, device=None, weight=None):
        if distribution not in LOG_PDFS:
            raise ValueError(f"`distribution` must be one of {list(LOG_PDFS)}, not {distribution!r}")
        if mode not in MODES:
            raise ValueError(f"`mode` must be one of {MODES}, not {mode!r}")
        self.distribution = distribution
        self.mode = mode
        self.device = device if device is not None else torch.device("cpu")
        self.min_signal = float(min_signal)
        self.max_signal = float(max_signal)
        if weight is None:
            weight = np.random.randn(n_components * 3, n_coeff)
            weight[n_components : 2 * n_components, 1] = np.log(max_signal - min_signal)
            weight = torch.from_numpy(weight.astype(np.float32))
        self.weight = weight.float().to(self.device)
        self.n_components = self.weight.shape[0] // 3
        self.n_coeff = self.weight.shape[1]

    def polynomialRegressor(self, weightParams, signals):
        """Evaluates the polynomials with coefficients `weightParams` [..., n_coeff]
        at the normalised `signals`, giving [*signals.shape, ...].

        Signals are clamped to [min_signal, max_signal], the range the model is
        fitted on, so the parameters stay at their values at the ends of the range
        rather than being extrapolated. This keeps the variance positive (its
        coefficients are non-negative) without a floor.
        """
        x = ((signals - self.min_signal) / (self.max_signal - self.min_signal)).clamp(0, 1)
        powers = torch.stack([x**i for i in range(self.n_coeff)], dim=-1)
        return powers @ weightParams.T

    def getParameters(self, signals):
        """The mixture's logits, locations and log scales at `signals`, each with
        the shape of `signals` plus a trailing component axis."""
        K = self.n_components
        mu = self.polynomialRegressor(self.weight[:K], signals)
        variance = self.polynomialRegressor(torch.exp(self.weight[K : 2 * K]), signals)
        logits = self.polynomialRegressor(self.weight[2 * K :], signals)

        # Shift the means so the mixture's mean is the signal
        alpha = torch.softmax(logits, dim=-1)
        mu = mu - (alpha * mu).sum(-1, keepdim=True) + signals[..., None]

        log_scale = 0.5 * torch.log(variance)
        if self.distribution == "logistic":
            # Variance of a logistic with scale s is s**2 * pi**2 / 3
            log_scale = log_scale + 0.5 * math.log(3) - math.log(math.pi)
        log_scale = log_scale.clamp(min=MIN_LOG_SCALE)
        return logits, mu, log_scale

    def log_likelihood(self, observations, signals, min_bound=None, max_bound=None, dequantise=False):
        """log p(observations | signals).

        `observations` and `signals` are broadcast against each other, e.g. observations
        [B, H, W] and signals [N, B, H, W] for N samples of the signal. For the discretised
        mode, `min_bound` and `max_bound` are the bounds of the integer intensities
        and must broadcast against `observations`.
        """
        if self.mode == "dequantised" and dequantise:
            observations = observations + torch.rand_like(observations) - 0.5
        shape = torch.broadcast_shapes(observations.shape, signals.shape)
        observations = torch.broadcast_to(observations, shape)
        signals = torch.broadcast_to(signals, shape)
        logits, loc, log_scale = self.getParameters(signals)

        if self.mode == "discretised":
            if min_bound is None or max_bound is None:
                raise ValueError("The discretised noise model needs `min_bound` and `max_bound`")
            min_bound = torch.broadcast_to(torch.as_tensor(min_bound, dtype=signals.dtype, device=signals.device), signals.shape)
            max_bound = torch.broadcast_to(torch.as_tensor(max_bound, dtype=signals.dtype, device=signals.device), signals.shape)
            pmf = DISCRETE_PMFS[self.distribution](min_bound, max_bound, num_vals=max_bound - min_bound + 1)
            return pmf(observations, loc, log_scale, logits)

        log_p = LOG_PDFS[self.distribution](observations[..., None], loc, torch.exp(log_scale))
        return torch.logsumexp(log_p + F.log_softmax(logits, dim=-1), dim=-1)

    def getSignalObservationPairs(self, signal, observation, min_bound, max_bound, lowerClip, upperClip):
        """[n_pixels, 4] array of (signal, observation, min_bound, max_bound),
        without pixels whose signal is outside the `lowerClip` and `upperClip`
        percentiles of `signal`. The bounds are broadcast against `signal`."""
        lb = np.percentile(signal, lowerClip)
        ub = np.percentile(signal, upperClip)
        # float32 holds integer intensities exactly, in half the memory of float64
        columns = np.broadcast_arrays(signal, observation, min_bound, max_bound)
        pairs = np.stack([c.ravel() for c in columns], axis=1).astype(np.float32)
        pairs = pairs[(pairs[:, 0] > lb) & (pairs[:, 0] < ub)]
        return fastShuffle(pairs, 2)

    def initialiseFromResiduals(self, residuals):
        """Starts the components spread over the noise, instead of all at the signal.

        `GaussianMixtureNoiseModel`'s initialisation draws the mean coefficients from N(0, 1), so
        on data whose noise spans hundreds of grey levels every component starts at the signal.
        The fit then gives all the weight to one component and the others get no gradient, leaving
        a single symmetric component however skewed the noise is. Here, with residuals
        observation - signal, component k's mean offset starts at the residuals' (15 + 70k/(K-1))th
        percentile, its variance at var(residuals) * (1/c_k + x) for c_k from 4 down to 1 and the
        normalised signal x, and the weights start equal. Higher polynomial coefficients start at 0
        (variance coefficients at exp(0) = 1, negligible next to the residuals' variance).
        """
        K, n_coeff = self.n_components, self.n_coeff
        residuals = np.asarray(residuals, dtype=np.float64)
        variance = residuals.var()
        weight = np.zeros((3 * K, n_coeff), dtype=np.float32)
        weight[:K, 0] = np.percentile(residuals, np.linspace(15, 85, K))
        weight[K : 2 * K, 0] = np.log(variance / np.linspace(4, 1, K))
        if n_coeff > 1:
            weight[K : 2 * K, 1] = np.log(variance)
        self.weight = torch.from_numpy(weight).to(self.device)

    def train(self, signal, observation, min_bound, max_bound, path, learning_rate=1e-1, batchSize=250000, n_epochs=2000, lowerClip=0, upperClip=100, init="ppn2v"):
        """Fits the noise model to signal-observation pairs by maximum likelihood,
        as `GaussianMixtureNoiseModel.train` does, and saves it to `path`.

        signal, observation: arrays of (pseudo) ground truth and noisy pixels, of the same shape.
        min_bound, max_bound: the intensity bounds of the pixels, broadcastable against `signal`,
            e.g. [n, 1, 1] arrays for the bounds of each of n images.
        init: "ppn2v" to start from the weights the model was created with (by default
            `GaussianMixtureNoiseModel`'s random initialisation), or "residuals" for
            `initialiseFromResiduals` on the pairs used for fitting.
        """
        pairs = self.getSignalObservationPairs(signal, observation, min_bound, max_bound, lowerClip, upperClip)
        if init == "residuals":
            self.initialiseFromResiduals(pairs[:, 1] - pairs[:, 0])
        elif init != "ppn2v":
            raise ValueError(f"`init` must be 'ppn2v' or 'residuals', not {init!r}")
        counter = 0
        self.weight.requires_grad_(True)
        optimizer = torch.optim.Adam([self.weight], lr=learning_rate)
        for t in range(n_epochs):
            if (counter + 1) * batchSize >= pairs.shape[0]:
                counter = 0
                pairs = fastShuffle(pairs, 1)

            batch = torch.from_numpy(pairs[counter * batchSize : (counter + 1) * batchSize].astype(np.float32)).to(self.device)
            log_p = self.log_likelihood(batch[:, 1], batch[:, 0], batch[:, 2], batch[:, 3], dequantise=True)
            loss = -log_p.mean()

            if t % 100 == 0:
                print(t, loss.item())

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            counter += 1

        self.weight = self.weight.detach()
        # A component whose weight is ~0 everywhere has collapsed
        with torch.no_grad():
            signals = torch.linspace(self.min_signal, self.max_signal, 3, device=self.device)
            weights = torch.softmax(self.getParameters(signals)[0], -1).cpu().numpy()
        for signal_, w in zip(signals.tolist(), weights):
            print(f"Mixture weights at signal {signal_:.1f}: {np.round(w, 3)}")
        self.save(path)
        print("The trained noise model is saved at", path)

    def config(self):
        return {
            "distribution": self.distribution,
            "mode": self.mode,
            "min_signal": self.min_signal,
            "max_signal": self.max_signal,
        }

    def save(self, path):
        torch.save({"weight": self.weight.detach().cpu(), **self.config()}, path)

    @classmethod
    def load(cls, path, device=None):
        params = torch.load(path, map_location="cpu")
        weight = params.pop("weight")
        return cls(weight=weight, device=device, **params)
