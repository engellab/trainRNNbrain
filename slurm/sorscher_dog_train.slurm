#!/bin/bash
# DoG-target test in the Sorscher path-integration code: one condition per array task, its 3 seeds run
# concurrently on one GPU. Rules: docs/project_trajectory/2026-11-29_0902_rules-sorscher-dog-target.md.
# Submitted by slurm/sorscher_dog_submit_della.sh, which sets REPO and OUT. The array index picks the condition
# (the only swept values: condition and seed; everything else is configs/sorscher_dog.yaml).
# GPU-hour bound: 5 array tasks x 23 h = 115 GPU-hours, under the 150 cap.
#SBATCH --job-name=SorDoG
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --constraint=nomig
#SBATCH --time=23:00:00
#SBATCH --array=0-4
#SBATCH --output=/home/pt1290/trainRNNbrain_logs/%x.%A_%a.out
#SBATCH --error=/home/pt1290/trainRNNbrain_logs/%x.%A_%a.err
set -eo pipefail
CONDS=(A B C64 C128 D)
C=${CONDS[$SLURM_ARRAY_TASK_ID]}
module load anaconda3/2024.10
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate torch-env  # its activate.d scripts read unset variables, so set -u comes after
set -u
cd "$REPO"
echo "commit $(git rev-parse --short HEAD) condition $C host $(hostname) $(nvidia-smi --query-gpu=name --format=csv,noheader)"
for S in 1 2 3; do
  python -u trainRNNbrain/experiments_and_analysis/sorscher_dog_train.py configs/sorscher_dog.yaml "$C" "$S" "$OUT" \
    > "$HOME/trainRNNbrain_logs/SorDoG_${C}_s${S}.$SLURM_ARRAY_JOB_ID.log" 2>&1 &
done
wait
