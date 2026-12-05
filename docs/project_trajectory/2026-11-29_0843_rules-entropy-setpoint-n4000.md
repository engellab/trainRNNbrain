## 2026-11-29 08:43 — Rules: the entropy set point at N = 4,000 on 3BFF and CDDM, and the two open N = 1,000 reads

Written and committed before any run or read of this test. Branch `wp/entropy-n4000`. Asked for by firstmate (29 Nov),
on Pavel's standing instruction that N = 4,000 runs are allowed when they remove a caveat.

**Why.** The size test of the entropy set point (rules `2026-11-25_1241_rules-entropy-setpoint-sizes.md`, test B added by
`2026-11-25_1259_rules-entropy-sizes-rate-penalty-test.md`, result `2026-11-27_2239_entropy-setpoint-sizes-result.md`)
passed at N = 500 and 2,000 and cut N = 4,000 on 3BFF (3-bit flip-flop) and CDDM (context-dependent decision making) for
budget. The paper's other techniques were tested up to N = 4,000 on both tasks, so the paper can only say that the
entropy set point was not tested there. The same result lists two gaps in test B at N = 1,000: the 3BFF networks trained
to 175,000 iterations by `entropy-prune-combo` were never read at their floor crossing, and the Maze networks were read
only at update 2,000.

**Everything not stated here is as in the two rules entries above**: the term (λ_ent = 0.1, target 0.75 bits, the
0.75-bit target not re-derived for N = 4,000), the active-unit rule, the floor crossing (1.05× binds; 1.10× and 1.20×
reported), held-out R² (36 seeded noise draws, CPU), the verdicts S (size test) and M (M09 criterion at the size), test B,
question 2 (the fall after 75,000 iterations), the counted-networks rule, and the checks (gate, completeness, Check 2,
Check 3, manipulation check). Each network draws its own random seed (`seed="random"`), and each continuation draws a new
one, as in the earlier networks.

### 1. New networks: N = 4,000, λ_ent = 0.1, three per task

| Task | Budget | Segments, Adam state restored at each join | Time limit per segment |
|---|---|---|---|
| 3BFF | 200,000 iterations | 8 × 25,000 | 23 h |
| CDDM | 100,000 iterations | 2 × 50,000 | 23 h |

The budgets are those of the N = 4,000 controls and of prune-and-duplicate at N = 4,000. First segments:
`slurm/entropy_setpoint_della.slurm` and `slurm/entropy_setpoint_cddm_della.slurm`, array tasks 4-6 (`ent0.1`), `N=4000`,
`ITERS_OVERRIDE`. Continuations: `slurm/SilentReLU_ff_topup200k_della.slurm` with `KEEP=1` (weight snapshots kept every
1,000 iterations). These are the launchers of the N = 500 and 2,000 networks, unchanged. Every segment runs on an
80 GB A100 (`--constraint=nomig&gpu80`; a 40 GB card runs out of memory at N = 4,000), off the AMD nodes
`della-i14g[1-20]`.

**Why 25,000-iteration segments.** The brief keeps every job within Della's gpu-short limit (23 h). At the pilot's
2.21 s per iteration (below), 25,000 iterations take 15.4 h, so the 23 h limit covers a node up to 3.3 s per iteration;
the slowest N = 4,000 speed recorded on Della is 2.6. The earlier rule that a limit is twice the predicted time cannot be
met within 23 h without 18,000-iteration segments (11 joins); 8 segments was chosen instead. A CDDM segment of 50,000
iterations takes 15.4 h at 1.106 s per iteration and is covered up to 1.66 s.

A segment stopped by its time limit or a node failure ends the chain for its three networks (the next segment depends
on the whole array). It is then continued by hand from its `resume/` state, and the entry says so.

### 2. Controls: the paper's N = 4,000 controls, not retrained

| Task, N | Control cell | Active units at the floor crossing | Active units at 75,000 | R² at 75,000 (mean) |
|---|---|---|---|---|
| 3BFF, 4,000 | `NBitFlipFlop_paper_grid_c200000/EqType=h_N=4000_arm=control`, three | 517, 598, 540 | 503, 588, 542 | 0.9512 |
| CDDM, 4,000 | `CDDM_paper_grid/EqType=h_N=4000_arm=control`, three | 776, 769, 756 | 623, 639, 636 | 0.8307 |

Sources: `data/remedy_reads_31oct/remedies_catalogue.json` (3BFF) and `data/round18/g6_reads.json` (CDDM).

**Config check, done before this entry (29 Nov, on Della).** The flattened saved config of each N = 4,000 control (last
segment) was compared with the saved config of the N = 2,000 `ent0.1` network of its task, and with the N = 2,000 control.
Besides `model.N`, seeds, tags and paths, the N = 4,000 controls differ from the entropy networks in exactly the keys
the N = 2,000 controls differ in: the term's keys (`lambda_ent`, `ent_args`, `lambda_cor`, `cor_args`), `init_draws`
(absent, which reproduces `shared`), `sigma_w` (absent, 0), `optimizer` (absent, adam), `momentum` (absent, 0), the
`prune_args` keys (inert with `prune_reinit: false`), the snapshot keys, and on 3BFF the segment keys (`iter_offset`,
`max_iter`). The three controls of each cell have identical configs. The learning rate is not a saved key; the code
computes it from N in both groups. So the settings match as they did at N = 2,000, and the controls are reused.

The differences in training history are those the 25 Nov rules list for every size: the 3BFF controls were trained as
40,000 + 35,000 + 125,000 iterations (joins at 40,000 and 75,000), with an unseeded trial generator, at the code of
23-29 Sep and 12-15 Oct 2026; the CDDM controls as one run of 100,000 iterations without kept snapshots, so their R² at
75,000 is estimated from the loss and the final weights (M09's rule). The new 3BFF networks have joins every 25,000
iterations; each join draws a new seed and restarts the gradient-spike guard's window, in both groups.

### 3. Verdicts at N = 4,000, fixed now

- **S passes** if every entropy network has more active units than every control at the floor crossing (1.05×) and at
  the probe nearest 75,000: above **598 and 588** on 3BFF, above **776 and 639** on CDDM. A network without a floor
  crossing enters no crossing read and is counted; if no network of a cell has a crossing, the cell fails S.
- **M passes** if, at 75,000 iterations, the count condition holds and the mean held-out R² is at least the controls'
  mean minus 0.01: **0.9412** on 3BFF, **0.8207** on CDDM (recomputed from the control reads).
- **Test B at N = 4,000**, at the floor crossing. *Stable*: a floor crossing, fewer than 5% of updates skipped (the
  `gradient spikes` lines summed over segments), and no non-finite value in any segment's saved loss (strict reading,
  binds; the folder-name reading is reported). Pass conditions at this size: at least 2 of 3 stable, fold change at the
  crossing at least 1.5, mean R² at the crossing within 0.02 of the controls'. **Fail** if fewer than 2 of 3 are stable,
  or R² is more than 0.02 below, or (3BFF only) the fold change is below noisy synapses' **1.60** (Supplementary Table 4).
  No noisy-synapse value exists for CDDM at N = 4,000.
- **Question 2** as before: A(t) at 50,000 to 200,000 (3BFF) and 50,000 to 100,000 (CDDM); units lost per 100,000
  iterations from 150,000 on 3BFF; the count condition of A(t) at every read point; M at the end of the budget.

**What counts as a failure.** One entropy network at or below the largest control at either read point fails S for its
cell. A mean R² more than 0.01 below the controls' at 75,000 fails M. Either one at N = 4,000 falsifies the statement
"the term increases the number of active units (S), or meets the criterion (M), at every size tested on this task". A
failing cell is named in the result's first paragraph. A cell with fewer than three finished networks is incomplete and
passes neither S nor M; its reads are reported.

### 4. The two existing N = 1,000 reads (analysis only)

**3BFF, N = 1,000, 175,000 iterations.** The `entropy-prune-combo` E cell: the three N = 1,000 `ent0.1` networks
(`NBitFlipFlop_entropy_setpoint/EqType=h_N=1000_arm=ent0.1`, 75,000 iterations) continued with their Adam state to
175,000 (`NBitFlipFlop_entropy_prune_c/EqType=h_N=1000_arm=ent0.1`). Controls: the paper's four N = 1,000 controls
(`NBitFlipFlop_ff_revive_c200000/EqType=h_k=3_N=1000_pen=none_arm=none`), 200,000 iterations, active units at the crossing
277, 296, 297 and 240. Read by the same reader as one cell (`ff1000l`), with S, M and test B as at the other sizes; the
noisy-synapse fold at N = 1,000 is **2.03**.
- *Already seen*: the counts at 74,900 (381, 380, 453) and at 174,900 (302, 340, 410), R² at both points, skipped
  updates per segment, and one floor crossing among the three within 75,000 iterations. So S at 75,000 and M at 75,000
  are known to hold before this read. *Not seen*: the floor crossings over 175,000 iterations, which decide test B and S
  at the crossing.
- *Difference from the controls*: 175,000 against 200,000 iterations, so the floor is fitted on a shorter record, and M
  at the end compares iteration 175,000 of the entropy networks with 200,000 of the controls (reported, not binding).
- *Prediction*: test B **fails** at N = 1,000 by its fold condition. The counts at 174,900 average 351, 1.26 times the
  controls' mean at their crossings (278); a fold of 2.03 would need about 560 active units at the crossing.

**Maze, N = 1,000, update 4,000.** No training is needed. `entropy-prune-combo` already continued the three Maze N = 1,000
`ent0.1` networks (`trained_RNNs_rl_maze_entsp_N1000/Maze_interventions/ent0.1`, seeds 1-3) from update 2,000 to 4,000
with their Adam state (`trained_RNNs_rl_maze_epc/Maze_interventions/ent0.1_cont`; each saved config has
`init_adam: true`, `iter_offset: 2000`, `freeze_after_end: true`). Read under the Maze rules of the size test: S at the
learned point and at update 4,000; M at update 4,000 (success tolerance 0.05, no network below 0.9); test B with the
learned point (noisy synapses' fold 0.98). Controls: gap A's N = 1,000 controls (`Maze_suite/N=1000_act=relu` joined with
`_cont`, seeds 1-3, the Mac tree), recorded R1 451, 517, 428 at the learned point and R2 360, 404, 317 at update 4,000,
success 1.000 each (`data/claim_gaps/claim_gaps_maze.json`). The matched controls continued to 4,000 by
`entropy-prune-combo` (346, 353, 378 at update 4,000) are reported beside them, without a verdict.
- *Already seen*: counts at update 4,000 (519, 634, 584), mean success 0.99, and the learned updates (1,610, 1,470, 1,000).
  So S at update 4,000 is known to hold. *Not seen*: the counts at the learned point, and success per network at 4,000.
- *Difference*: the gap-A controls restarted Adam and the warm-up at update 2,000; the entropy networks kept their Adam
  state. This is the difference stated for N = 500 and 2,000.

### 5. Budget: 600 GPU-hours, enforced by the jobs

**No new pilot.** The pilot of 25 Nov (`2026-11-25_1329_...`) measured 2.21 s per iteration (3BFF) and 1.106 (CDDM) at
N = 4,000. The training code has not changed since: `git diff c27403c` on the trainer, model, task and run script adds an
`amsgrad` branch to the optimiser choice and nothing on the Adam path.

Cost of a cell = 3 × (iterations × s + 0.25 h per job): 3BFF 374 GPU-hours, CDDM 94; 1.05 × 468 = 491, below 600, so
both cells run in full. The analysis jobs use CPUs only.

**Guard.** Each training job starts behind `slurm/entropy_sizes_job.slurm`, now given the cap, the job-name pattern and
the start date by the submit script (defaults keep the 25 Nov behaviour). At its start the job sums the elapsed hours of
every ended `EntN4k` training job and the full time limits of the running ones, its own included, and exits before
training if the sum exceeds 600. A refused job fails and its continuations are cancelled. CDDM's two segments finish
within the first days, while 3BFF runs about a week, so a refusal can only cut 3BFF short: CDDM finishes and 3BFF stops
at its last finished segment, as the brief orders. At 2.9 s per iteration the guard still admits the last 3BFF segment.

### 6. One submission, read, recount and verdict included

`slurm/entropy_n4000_submit_della.sh`, run once from the Mac, submits the whole chain from a clean clone
`~/trainRNNbrain_entn4k` pinned to the commit named in the submission entry: the 8 + 2 training segments; a CPU read of
each N = 4,000 cell after its last segment (`afterany`); the reads of `ff1000l` and Maze N = 1,000, which start at once;
and, after every read, the independent recount and the verdict. Reads go to
`/scratch/gpfs/TENGEL/pt1290/trainRNNbrain/data/entropy_n4000_reads/`, beside copies of the 25 Nov cell reads (3BFF and
CDDM N = 500 and 2,000, CDDM N = 1,000, Maze N = 500), so the verdict and the figures cover every size.

**Reader changes** (`entropy_sizes_read.py`, committed before any read): cells `ff4000` and `ff1000l`; the Maze mode takes
N, so Maze N = 1,000 is read and judged with its own recorded controls and prune-and-duplicate's (gap A: 699, 683, 648
and 750, 800, 765); the figures add N = 4,000 and the new cells. The 75,000-iteration `ff1000` cell stays defined for the
25 Nov result and is not copied into the new reads.

**Check 2** is the 25 Nov script, copied to `firstmate/data/entropy-n4000/scripts/oracle_n4000.py` with its Maze part
taking N and a two-tree arm (numpy only; no `common.py`, `heldout_r2.py` or reader code). Exact equality of every count
and A(t), and the numpy noise-free R² within 10⁻⁵ of torch on one network per cell.

### 7. Predictions, before any run

- **3BFF N = 4,000**: S and M pass. At N = 2,000 the lowest entropy network had 661 active units at the crossing against
  415 in the highest control, and ΔR² at 75,000 was +0.0008. Test B is the uncertain part: prune-and-duplicate reached a
  floor crossing in only 1 of 3 networks at N = 4,000, and test B needs 2. I expect at least 2 of 3 crossings and a fold
  above 1.60, with low confidence (about 60%).
- **CDDM N = 4,000**: S passes with a smaller margin than on 3BFF (fold at the crossing 1.37 at N = 500 and 1.22 at
  N = 2,000), M passes, and test B is inconclusive (fold below 1.5, no fail condition defined at this size).
- **3BFF N = 1,000 (175,000 iterations)**: test B fails by the fold condition (above).
- **Maze N = 1,000**: S, M and test B's pass conditions hold.
- **Question 2 at N = 4,000**: the number of active units keeps falling after 75,000 in every network, controls included.
