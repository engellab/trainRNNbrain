#!/bin/bash
# DoG-target test in the Sorscher path-integration code: the whole chain on Della in one submission.
# Rules: docs/project_trajectory/2026-11-29_0902_rules-sorscher-dog-target.md (pushed before any run).
# Run from the Mac:  ssh della 'bash -s <PIN>' < slurm/sorscher_dog_submit_della.sh
# <PIN> is the short commit of the clone ~/trainRNNbrain_sorscher. Chain: training array (5 conditions x 3 seeds,
# 23 h, gpu-short) -> read (CPU, after the array ends however it ends) -> verdict (CPU, after the read).
set -euo pipefail
PIN=$1
export REPO=$HOME/trainRNNbrain_sorscher
export OUT=/scratch/gpfs/TENGEL/pt1290/trainRNNbrain/data/sorscher_dog
[ "$(git -C "$REPO" rev-parse --short HEAD)" = "$PIN" ] || { echo "FATAL: $REPO is not at $PIN" >&2; exit 1; }
[ -z "$(git -C "$REPO" status --porcelain)" ] || { echo "FATAL: $REPO is dirty" >&2; exit 1; }
[ ! -e "$OUT" ] || { echo "FATAL: $OUT exists" >&2; exit 1; }
mkdir -p "$OUT" "$HOME/trainRNNbrain_logs"
cd "$REPO"
cpu() {  # cpu <job name> <dependency> <stage>: a CPU job running sorscher_dog_read.py <stage>; prints the job id
  sbatch --parsable --job-name="$1" --dependency="$2" --nodes=1 --ntasks=1 --cpus-per-task=8 --mem=48G \
    --time=08:00:00 --chdir="$REPO" --output="$HOME/trainRNNbrain_logs/%x.%j.out" \
    --error="$HOME/trainRNNbrain_logs/%x.%j.err" --wrap "module load anaconda3/2024.10; \
source \"\$(conda info --base)/etc/profile.d/conda.sh\"; conda activate torch-env; export CUDA_VISIBLE_DEVICES=; \
python -u trainRNNbrain/experiments_and_analysis/sorscher_dog_read.py $3 configs/sorscher_dog.yaml $OUT"
}
T=$(sbatch --parsable --chdir="$REPO" --export=ALL slurm/sorscher_dog_train.slurm)
RD=$(cpu SorDoGRead "afterany:$T" read)
V=$(cpu SorDoGVerdict "afterany:$RD" verdict)
echo "train $T, read $RD, verdict $V; output $OUT"
