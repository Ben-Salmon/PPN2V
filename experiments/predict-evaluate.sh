# Denoises a dataset's test data with each variant's PN2V, and measures the SI-PSNR and SSIM of the
# MMSE estimates against the high SNR images with DiscretisedCOSDD's cosdd-evaluate (--ssim).
# With `evaluate-prior: true` in the config, or PRIOR=1 (PRIOR=1 sbatch ...), the prior means are saved and
# measured too. PRIOR=0 turns them off whatever the config says.
# With `scale-variant-psnr: true` in the config, plain PSNR (cosdd-evaluate --scale-variant) is measured too.
# Results: <output-dir>/<variant>/denoised/{mmse,prior}/, and {si-psnr,psnr,ssim}-{mmse,prior}.csv next to
# them, where output-dir is set in experiments/<dataset>/config.yaml.
# PSNRs are of each image with the config's evaluate-axes and evaluate-dimensions (default SYX and 2, i.e.
# each frame of a stack; two-p-*: ZYX and 3, each volume). SSIM is always of each 2D image (each Z slice).
# With pn2v.max-images set, only the first that many 2D images are denoised and measured (whole volumes for two-p-*).
# Variants without a trained network, or with results already, are skipped. Denoised images that are already
# saved aren't predicted again, so resubmitting after adding a metric only evaluates.
# Submit from the repo root, naming the dataset and the variants (default: all six):
#   sbatch experiments/predict-evaluate.sh dendrite
#   for c in black orange white red; do sbatch experiments/predict-evaluate.sh two-p-$c cg dl; done
set -euo pipefail
export PYTHONUNBUFFERED=1  # So the log shows progress as it happens, not when Python's buffer fills
dataset=$1
shift
variants=("$@")
[[ ${#variants[@]} -eq 0 ]] && variants=(cg cl dqg dql dg dl)
config=experiments/$dataset/config.yaml
config_value() {  # Prints a config entry, e.g. config_value data gt-dir, or nothing if it isn't set
    uv run python -c "import sys, yaml; v = yaml.safe_load(open(sys.argv[1]))
for k in sys.argv[2:]: v = (v or {}).get(k)
print('' if v is None else v)" "$config" "$@"
}
results=$(config_value output-dir)
axes=$(config_value evaluate-axes)
axes=${axes:-SYX}
dims=$(config_value evaluate-dimensions)
dims=${dims:-2}
metrics=(si-psnr)
[[ $(config_value scale-variant-psnr) == True ]] && metrics+=(psnr)
metrics+=(ssim)
estimates=(mmse)
predict_options=(--no-prior)
prior=${PRIOR:-}
[[ -z $prior && $(config_value evaluate-prior) == True ]] && prior=1
if [[ $prior == 1 ]]; then
    estimates+=(prior)
    predict_options=()
fi

evaluate() {  # denoised_dir groundtruth_dir axes number_dimensions output [cosdd-evaluate options]
    echo "$(date +%T) Evaluating $5"
    uv run --project ../DiscretisedCOSDD --no-sync --with careamics cosdd-evaluate "$1" "$2" \
        --axes "$3" --number-dimensions "$4" --output "$5" "${@:6}"
}

# With pn2v.max-images, stacks are cut to their first frames, so they're compared with the ground truth's first frames
evaluate_options=()
[[ -n $(config_value pn2v max-images) ]] && evaluate_options=(--first-frames)
gt_dir=$(config_value data gt-dir)
for variant in "${variants[@]}"; do
    if [[ ! -f $results/$variant/last_$variant.net ]]; then
        echo "Skipping $variant: no $results/$variant/last_$variant.net"
        continue
    fi
    denoised=$results/$variant/denoised
    echo "=== $variant"
    # Images that are already denoised are skipped. Any that are denoised again delete the CSVs measured before
    echo "$(date +%T) Predicting"
    uv run python experiments/ppn2v_run.py predict "$config" "$variant" --save-dir "$denoised" "${predict_options[@]}"
    for metric in "${metrics[@]}"; do
        options=()
        metric_axes=$axes
        metric_dims=$dims
        [[ $metric == psnr ]] && options=(--scale-variant)
        if [[ $metric == ssim ]]; then
            # 2D SSIM of every slice: a 7x7x7 window would leave only the middle 2 of 8 Z slices
            options=(--ssim)
            metric_axes=${axes/Z/S}
            metric_dims=2
        fi
        for estimate in "${estimates[@]}"; do
            result=$denoised/$metric-$estimate.csv
            if [[ -f $result ]]; then
                echo "Skipping $metric of $variant's $estimate: $result exists"
            else
                evaluate "$denoised/$estimate" "$gt_dir" "$metric_axes" "$metric_dims" "$result" "${options[@]}" "${evaluate_options[@]}"
            fi
        done
    done
done

echo "$(date +%T) Done"

# Mean PSNR and SSIM of every variant
echo "metric,variant,estimate,n_images,value"
for variant in cg cl dqg dql dg dl; do
    for estimate in mmse prior; do
        for metric in "${metrics[@]}"; do
            result=$results/$variant/denoised/$metric-$estimate.csv
            if [[ -f $result ]]; then
                tail -n 1 "$result" | sed "s/^mean,/$metric,$variant,$estimate,/"
            fi
        done
    done
done

