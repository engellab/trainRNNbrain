## 2026-11-29 10:25 — Entropy set point, the two open N = 1,000 reads: test B fails on 3BFF at N = 1,000; Maze N = 1,000 passes

Read under the rules `2026-11-29_0843_rules-entropy-setpoint-n4000.md` (section 4), before any N = 4,000 network has
finished. Branch `wp/entropy-n4000`. The N = 4,000 result will follow in its own entry.

**3BFF (3-bit flip-flop), N = 1,000, at 175,000 iterations: test B fails.** The three entropy networks reach their floor
crossing (1.05 times the fitted floor) at 54,154, 60,756 and 54,718 iterations. At that point they have 469, 563 and 445
active units, against 240 to 297 in the four controls. That is 1.77 times the controls' mean, below the 2.03 that noisy
synapses reach at N = 1,000. Test B's fail condition is a fold change below noisy synapses' at any N of 1,000 or more, so
the term fails test B on 3BFF. The other conditions of test B hold: all three networks are stable (1 of 3 skipped 998
of 175,000 updates, 0.6%; no non-finite loss), and R² at the crossing is 0.0004 below the controls'. At looser margins
the fold change is 1.95 (1.10 times the floor, still a fail) and 2.04 (1.20 times the floor, pass conditions hold). The
1.05 margin binds.

The size test and the M09 criterion both pass at N = 1,000:
- **S passes.** Every entropy network has more active units than every control, at the crossing (lowest entropy
  network 445, highest control 297) and at 75,000 iterations (380 against 288).
- **M passes.** At 75,000 iterations the fold change is 1.55, and the mean held-out R² is 0.0002 below the controls'
  (M allows 0.01). At the end of training M also holds (fold 1.95, ΔR² +0.0002). That comparison sets the entropy
  networks at 175,000 iterations against the controls at 200,000.
- **The fall continues past 75,000 iterations.** A(t), the median number of active units over the preceding 2,000
  iterations, falls from 75,000 to 175,000 in all three entropy networks and in all four controls. Every entropy network
  stays above every control at every read point from 50,000 to 175,000. Two entropy networks rise again between 150,000
  and 175,000 (296 to 347 units; 335 to 415).

**Against the prediction.** The rules predicted the fail, from a fold change of about 1.26 at 174,900 iterations. The fail
happened, but the fold at the crossing is larger, 1.77, because the crossings come at 54,000 to 61,000 iterations, when
the networks still have more active units. Over 175,000 iterations the fitted floor puts all three crossings before
75,000. On the 75,000-iteration record, only one of the three networks had a crossing.

**Maze, N = 1,000, update 4,000: S, M and test B's pass conditions hold.**

| Seed | Learned at update | Active units at the learned point | Active units at update 4,000 | Success at 4,000 |
|---|---|---|---|---|
| entropy s1 | 1,610 | 646 | 519 | 0.977 |
| entropy s2 | 1,470 | 740 | 634 | 0.992 |
| entropy s3 | 1,000 | 792 | 584 | 1.000 |
| control s1 (gap A) | 1,050 | 451 | 360 | 1.000 |
| control s2 | 760 | 517 | 404 | 1.000 |
| control s3 | 1,750 | 428 | 317 | 1.000 |

- Fold change 1.56 at the learned point and 1.61 at update 4,000. Mean success is 0.010 below the controls' (M allows 0.05),
  and no network ends below 0.9. No network skipped a minibatch step or restored a rollout.
- Test B at N = 1,000: 3 of 3 stable, fold 1.56 (at least 1.5, and above noisy synapses' 0.98), success within 0.05.
- Matched controls (Adam state kept at update 2,000; description only): 421, 459 and 398 active units at the learned
  point, 346, 353 and 378 at update 4,000, success 1.00. Against them the margins are larger than against the gap-A
  controls.

With N = 500 (entry `2026-11-27_2239`) and N = 2,000 (`2026-11-22_1808`), the Maze size test now has its learned-point
and update-4,000 reads at every size, and test B's pass conditions hold at all three sizes.

**Checks.**
- *Gate*: the reader reproduces the controls' recorded values: 3BFF counts exact and R² identical; Maze counts and
  success exact.
- *Check 2*, the independent recount (`oracle_n4000.py`, Della job 18610622). It agrees with the reader on every count,
  every A(t) and the Maze learned points, in both cells and in the five copied 25 Nov cells. Output: `all checks pass`,
  twice.
- *Reader defect found and fixed before the read was used* (4956cc9). The first read (job 18605785) gave network
  4168822465 500 skipped updates, against the 500 + 498 recorded by `entropy-prune-combo`. The reader found a network's
  Slurm log by its seed, and the combo's cells continued the same parents with the same derived seed, so four logs
  carry seed 4168822466. The size reader now also requires the log's experiment tag. The rerun (job 18610621) gives 998.
  The defect could not change a verdict: 998 is still far below 5% of the updates. Other readers keep the seed-only
  match.

**Runs and files.** Della jobs 18605786 (Maze read), 18610621 (3BFF read), 18610622 (independent check), 18610623
(verdict), on clone `~/trainRNNbrain_entn4k_ana` at 4956cc9. Output in
`/scratch/gpfs/TENGEL/pt1290/trainRNNbrain/data/entropy_n4000_reads/` (`ff1000l.json`, `maze1000.json`) and the logs
`~/trainRNNbrain_logs/EntN4k*Early2*`.
