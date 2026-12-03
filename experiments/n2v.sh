# Trains (Structured) N2V on a dataset and saves its pseudo ground truth for the noise models.
# Submit from the repo root, once per dataset, before train.sh:
#   sbatch experiments/n2v.sh dendrite
set -euo pipefail
export PYTHONUNBUFFERED=1  # So the log shows progress as it happens, not when Python's buffer fills
dataset=$1
uv run python experiments/ppn2v_run.py n2v experiments/$dataset/config.yaml
