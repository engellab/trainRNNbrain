## 2026-11-29 08:51 — Entropy set point at N = 4,000: chain submitted

Follows the rules `2026-11-29_0843_rules-entropy-setpoint-n4000.md` (82da0a0, pushed before any job). Branch
`wp/entropy-n4000`.

**Code.** c7b0b98 adds the submit script `slurm/entropy_n4000_submit_della.sh`, the guard's three parameters in
`slurm/entropy_sizes_job.slurm`, and the reader's cells `ff4000` and `ff1000l` and Maze N = 1,000. While the Maze mode was
being adapted, a defect appeared that the N = 500 read could not show: the term's value per network was looked up by seed
over every cell of the arm folder, and the `entropy-prune-combo` folder holds four cells with seeds 1-3, so another cell's
value would have overwritten it. The lookup is now restricted to chains that start in `ent0.1`. 18afd12 corrects one
path that the submit script checks. The training launchers are unchanged.

**Checks before submission.**
- `tests/test_no_function_imports.py` passes.
- The guard's filter on synthetic accounting lines counts `EntN4k` training jobs only (10 h elapsed plus 23 h reserved
  gives 33.0) and finds its own record.
- The submit script, run on Della with `sbatch`, `mkdir` and `cp` replaced by printing stubs, submits 8 chained 3BFF
  segments with targets 50,000 to 200,000 and parent roots `NBitFlipFlop_entropy_setpoint`, `_c50000`, ..., `_c175000`;
  2 chained CDDM segments; each N = 4,000 read after its cell's last segment; and the checks and verdicts after the reads,
  with cap 600 and pattern `^EntN4k(FF|CD)` in every job's environment.
- Clones `~/trainRNNbrain_entn4k` and `~/trainRNNbrain_entn4k_ana` at 18afd12, clean. The Mac's
  `Maze_suite/N=1000_act=relu{,_cont}/s1-3` (config, progress, participation) copied to `~/entn4k_maze_ctrl`; the
  independent check to `~/entn4k_scripts/oracle_n4000.py` (source: `firstmate/data/entropy-n4000/scripts/`).

**Submission** (29 Nov, 08:51 PST): `ssh della 'bash -s 18afd12' < slurm/entropy_n4000_submit_della.sh`

| Step | Della jobs |
|---|---|
| 3BFF N = 4,000, segments to 25,000 ... 200,000 | 18605773, 18605774, 18605775, 18605776, 18605777, 18605778, 18605779, 18605780 |
| CDDM N = 4,000, segments to 50,000 and 100,000 | 18605782, 18605783 |
| Reads: ff4000, cddm4000, ff1000l, Maze N = 1,000 | 18605781, 18605784, 18605785, 18605786 |
| Independent check and verdict after the two N = 1,000 reads | 18605787, 18605788 |
| Independent check and verdict after every read | 18605789, 18605790 |

Reads, figures and the copied 25 Nov reads: `/scratch/gpfs/TENGEL/pt1290/trainRNNbrain/data/entropy_n4000_reads/`.
Logs: `~/trainRNNbrain_logs/EntN4k*`.
