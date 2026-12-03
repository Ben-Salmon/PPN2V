# Fits each variant's noise model to the pseudo ground truth from n2v.sh, then trains PN2V with it.
# Submit from the repo root, naming the dataset and the variants (default: all six):
#   sbatch experiments/train.sh dendrite
#   for m in cg cl dqg dql dg dl orig; do sbatch experiments/train.sh soma $m; done  # a job each
#   sbatch --dependency=afterok:<n2v job id> experiments/train.sh two-p-black dl
set -euo pipefail
export PYTHONUNBUFFERED=1  # So the log shows progress as it happens, not when Python's buffer fills
dataset=$1
shift
variants=("$@")
[[ ${#variants[@]} -eq 0 ]] && variants=(cg cl dqg dql dg dl)
config=experiments/$dataset/config.yaml

for variant in "${variants[@]}"; do
    echo "=== $dataset $variant"
    uv run python experiments/ppn2v_run.py noise-model "$config" "$variant" --plot
    uv run python experiments/ppn2v_run.py train "$config" "$variant"
done
