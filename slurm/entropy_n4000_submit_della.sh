#!/bin/bash
# THE ENTROPY SET POINT (lambda_ent = 0.1) AT N = 4,000 ON 3BFF AND CDDM, PLUS THE TWO OPEN N = 1,000 READS: one submission.
# Rules: docs/project_trajectory/2026-11-29_0843_rules-entropy-setpoint-n4000.md (committed before any run).
# Run once from the Mac, after the Mac's Maze_suite N=1000_act=relu{,_cont}/s1-3 are copied to ~/entn4k_maze_ctrl and
# the independent check to ~/entn4k_scripts/oracle_n4000.py:
#   ssh della 'bash -s <PIN>' < slurm/entropy_n4000_submit_della.sh
# <PIN> is the short commit of the clean clones ~/trainRNNbrain_entn4k (training) and ~/trainRNNbrain_entn4k_ana (reads).
# Submits, all at once and chained by Slurm dependencies, so nothing waits on the Mac:
#   3BFF N = 4,000: 8 segments of 25,000 iterations; CDDM N = 4,000: 2 segments of 50,000 (23 h limits, 80 GB A100s), every
#   training job behind the GPU-hour guard of entropy_sizes_job.slurm (cap 600 over the EntN4k{FF,CD} jobs);
#   a CPU read of each N = 4,000 cell after its last segment, however that segment ended;
#   the reads of 3BFF N = 1,000 at 175,000 iterations (ff1000l) and Maze N = 1,000, at once;
#   the independent check and the verdict, once after the two early reads and once after every read.
set -euo pipefail
PIN=$1
export REPO=$HOME/trainRNNbrain_entn4k
export SAVE_TO=/scratch/gpfs/TENGEL/pt1290/trainRNNbrain/data/trained_RNNs
export GUARD_CAP=600 GUARD_JOBS='^EntN4k(FF|CD)' GUARD_SINCE=2026-11-29T00:00
DATA=$HOME/trainRNNbrain/data
ANA=$HOME/trainRNNbrain_entn4k_ana
for C in "$REPO" "$ANA"; do
  [ "$(git -C "$C" rev-parse --short HEAD)" = "$PIN" ] || { echo "FATAL: $C is not at $PIN" >&2; exit 1; }
  [ -z "$(git -C "$C" status --porcelain)" ] || { echo "FATAL: $C is dirty" >&2; exit 1; }
done
[ "$(readlink -f "$DATA/trained_RNNs")" = "$(readlink -f "$SAVE_TO")" ] || { echo "FATAL: two data trees" >&2; exit 1; }
cd "$REPO"
EX=--exclude=della-i14g[1-20]
GPU="nomig&gpu80"
JOB=slurm/entropy_sizes_job.slurm
READS=/scratch/gpfs/TENGEL/pt1290/trainRNNbrain/data/entropy_n4000_reads
OLD=/scratch/gpfs/TENGEL/pt1290/trainRNNbrain/data/entropy_sizes_reads
CTRL=$HOME/entn4k_maze_ctrl                        # the Mac's Maze_suite N=1000_act=relu and _cont, s1-3 (light files)
RECORDED=$HOME/entsizes_recorded                   # remedies_catalogue.json and g6_reads.json, from the Mac
ORACLE=$HOME/entn4k_scripts/oracle_n4000.py
FFR=NBitFlipFlop_entropy_setpoint; CDR=CDDM_entropy_setpoint
FF=slurm/entropy_setpoint_della.slurm; CD=slurm/entropy_setpoint_cddm_della.slurm; TOP=slurm/SilentReLU_ff_topup200k_della.slurm
R=trainRNNbrain/experiments_and_analysis/entropy_sizes_read.py
MZARM=$DATA/trained_RNNs_rl_maze_epc/Maze_interventions          # ent0.1_cont: updates 2,001-4,000 of the N = 1,000 networks
MZ1=$DATA/trained_RNNs_rl_maze_entsp_N1000/Maze_interventions     # ent0.1: their updates 1-2,000

for p in "$SAVE_TO/$FFR/EqType=h_N=4000_arm=ent0.1" "$SAVE_TO/$CDR/EqType=h_N=4000_arm=ent0.1" "$READS"; do
  [ ! -e "$p" ] || { echo "FATAL: $p exists" >&2; exit 1; }
done
for f in "$CTRL/N=1000_act=relu/s1" "$CTRL/N=1000_act=relu_cont/s3" "$RECORDED/remedy_reads_31oct/remedies_catalogue.json" "$ORACLE"; do
  [ -e "$f" ] || { echo "FATAL: $f is missing" >&2; exit 1; }
done
# the 25 Nov cell reads, so that the verdict and the figures cover every size (ff1000 at 75,000 is replaced by ff1000l)
mkdir -p "$READS"
for k in ff500 ff2000 cddm500 cddm1000 cddm2000; do cp "$OLD/$k.json" "$OLD/r2cache_$k.json" "$READS/"; done
cp "$OLD/maze500.json" "$READS/"

first() {  # first <launcher> <iters> <job name>: first segment of three N = 4,000 networks; prints the job id
  N=4000 ITERS_OVERRIDE=$2 LAUNCHER=$(basename "$1") sbatch --parsable --chdir="$REPO" --export=ALL --time=23:00:00 \
    --constraint="$GPU" $EX --job-name="$3" --array=4-6 $JOB
}
cont() {   # cont <parent root> <target> <job name> <parent job>: continue the three N = 4,000 networks to <target>
  PARENTS="$SAVE_TO/$1/EqType=h_N=4000_arm=ent0.1/*/" TARGET=$2 KEEP=1 LAUNCHER=$(basename $TOP) sbatch --parsable \
    --chdir="$REPO" --export=ALL --time=23:00:00 --constraint="$GPU" $EX --job-name="$3" --dependency="afterok:$4" \
    --kill-on-invalid-dep=yes --array=1-3 $JOB
}
cpu() {    # cpu <job name> <dependency> <command>: a CPU job in the analysis clone; prints the job id
  sbatch --parsable --job-name="$1" --dependency="$2" --nodes=1 --ntasks=1 --cpus-per-task=8 --mem=64G --time=08:00:00 \
    --chdir="$ANA" --output="$HOME/trainRNNbrain_logs/%x.%j.out" --error="$HOME/trainRNNbrain_logs/%x.%j.err" --wrap \
    "module load anaconda3/2024.10; source \"\$(conda info --base)/etc/profile.d/conda.sh\"; conda activate torch-env; export PYTHONPATH=$ANA CUDA_VISIBLE_DEVICES=; $3"
}

# 3BFF: 25,000 iterations, then continuations to 50,000 ... 200,000 (each lands in <root>_c<target>)
J=$(first $FF 25000 EntN4kFF1); FFJ="$J"; PARENT=$FFR
for k in 2 3 4 5 6 7 8; do
  T=$((25000 * k))
  J=$(cont "$PARENT" $T "EntN4kFF$k" "$J"); FFJ="$FFJ $J"; PARENT=${FFR}_c$T
done
RFF=$(cpu EntN4kRead_ff4000 "afterany:$J" "python -u $R read $READS --cell ff4000")
echo "3BFF N=4000 segments: $FFJ; read $RFF"

# CDDM: 50,000, then to 100,000
C1=$(first $CD 50000 EntN4kCD1)
C2=$(cont $CDR 100000 EntN4kCD2 "$C1")
RCD=$(cpu EntN4kRead_cddm4000 "afterany:$C2" "python -u $R read $READS --cell cddm4000")
echo "CDDM N=4000 segments: $C1 $C2; read $RCD"

# the two N = 1,000 reads (existing networks)
RL=$(cpu EntN4kRead_ff1000l singleton "python -u $R read $READS --cell ff1000l")
RM=$(cpu EntN4kRead_maze1000 singleton "python -u $R maze $READS --n 1000 --arm $MZARM --suite $CTRL")
echo "reads: ff1000l $RL, maze1000 $RM"

check() {  # check <tag> <dependency>: independent recount and verdict after the given reads
  O=$(cpu "EntN4kOracle$1" "$2" "python -u $ORACLE $READS && python -u $ORACLE maze $READS/maze1000.json $MZ1 $MZARM $CTRL 1000")
  V=$(cpu "EntN4kVerdict$1" "$2" "python -u $R verdict $READS --recorded $RECORDED --fig $READS/entropy_n4000")
  echo "oracle $O, verdict $V ($1, after $2)"
}
check Early "afterany:$RL:$RM"
check Final "afterany:$RL:$RM:$RFF:$RCD"
