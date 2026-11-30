## 2026-11-29 09:02 — Rules: does the difference-of-Gaussians target keep the Sorscher networks mostly active?

Written and pushed before any training run of this test. Branch `wp/dog-output-test`. Asked by Pavel through
firstmate (29 Nov).

**Terms.**
- *Sorscher network*: the path-integration ReLU RNN (recurrent neural network) of Sorscher et al. (NeurIPS 2019;
  Neuron 111:121, 2023), code `ganguli-lab/grid-pattern-formation`. It receives the 2-D displacement at each of
  20 steps and outputs a code over place cells (output units, each tied to a centre in a 2.2 m box).
- *Place code*: the target output. *DoG* (difference of Gaussians): a centre Gaussian minus a wider surround Gaussian,
  shifted to be non-negative and normalised to sum to 1, as in the code. *Plain target*: the centre Gaussian only
  (a softmax over place cells of −d²/2σ², σ = 0.12 m).
- *Active unit* (the paper's rule M04): participation p = std(r) + 90th percentile of |r|, pooled over all steps
  and trials of a noise-free batch; a unit is active if p ≥ 0.05 × the 95th percentile of p over the network's
  units. *Factor*: the 0.05.
- *Decoding error*: mean distance between the true position and the mean of the centres of the three place cells
  with the largest output, in cm.
- *Removal*: setting a unit's outgoing recurrent weights and its read-out weights to zero.

### Why

The scout report `verify-published-net` (25 Nov) counted active units in public Sorscher-family networks of 4,096
units: the published network has 79% active, 14 other networks trained with the DoG target have 64-87%, and one
network from the same code with the plain target has 18%. The paper's own networks have 13-19% active at
N = 4,000 (N, the number of recurrent units). On the 3-bit hyper flip-flop, whose 7 outputs are products of the
bit states, about 490 of 1,000 units are active, compared with about 263 on the 3-bit flip-flop (3BFF).
**Hypothesis:** a more complex output target keeps more units active, and the DoG target is what keeps the Sorscher
networks near 79% active. This test trains the Sorscher code itself, with the target changed and nothing else.

### Code

- `trainRNNbrain/experiments_and_analysis/sorscher_net.py`: a port of the PyTorch code at 401dd6b (model, place
  cells, trajectories) and the M04 count, written as the scout's section 10. Differences from the original, all
  stated in its docstring: the recurrent loop is written out (so condition D can add noise inside the ReLU; it
  equals `torch.nn.RNN` to 1e-6, `python sorscher_net.py`); trajectories are drawn from a generator seeded per
  network (the original reseeds numpy with 0, so all its runs see the same trajectories); `log_softmax` replaces
  `log(softmax)`. Initialisation, optimiser (Adam on all weights, learning rate 1e-4), loss (cross-entropy plus
  1e-4 × the sum of squared recurrent weights), batch (200 trajectories × 20 steps) and box are the code's.
- `sorscher_dog_train.py`, `sorscher_dog_read.py` (stages `read` and `verdict`), `sorscher_published_check.py`;
  config `configs/sorscher_dog.yaml` (every fixed value); launchers `slurm/sorscher_dog_train.slurm`,
  `slurm/sorscher_dog_submit_della.sh`.

**Check of the count, done before any run (pass condition set first, in the check script's docstring):** on the
published weights, 20 batches of 200 trials, mean active fraction within 78.9 ± 1.0% and mean decoding error
4.4-5.0 cm. Result: **78.9% active (78.2-79.1 across batches), error 4.68 cm (4.45-4.92). Passes.** The scout had
78.9% and 4.66 cm.

**Smoke runs, local, not data.** At N = 256 for 3,000 steps every condition runs; the plain-target network's error
falls to 27 cm while the DoG network is still at chance (96 cm), as the DoG networks of the scout's report sit on a
plateau for 20,000-30,000 steps. A DoG network at N = 1,024 (seed 99, not one of the seeds below) runs for 40,000
steps on the Mac to see that the port learns at all; only its loss and error are looked at.

### Conditions: N = 4,096, three seeds each (1, 2, 3), 200,000 steps

| Condition | Target | Place cells | Training noise |
|---|---|---|---|
| A | DoG | 512 | none (the code's default; should reproduce 64-87% active) |
| B | plain Gaussian | 512 | none |
| C64, C128 | DoG | 64, 128 | none |
| D | DoG | 512 | Gaussian, σ = 0.05, added to every unit's net input at every training step |

The code's default length is 100 epochs × 1,000 steps = 100,000 steps; the runs continue to 200,000 so that late
changes in the number of active units can be seen. No learning-rate schedule exists in the code.

**Read points:** steps 0, 1,000, 2,000, 5,000, 10,000, then every 10,000 to 200,000. At each, on one fixed
noise-free batch (1,000 trajectories × 20 steps, seed 20261129, the same trajectories for every condition): the
number of active units at factors 0.025, 0.05 and 0.10, the number of silent units (zero rate on every step and
trial), the cross-entropy and the decoding error. At 100,000 and 200,000 steps, the removal check on a different
batch (seed 20261130, 1,000 trajectories): decoding error intact, with every inactive unit removed, and with as many
random units removed (20 draws).

**Della:** one submission, `ssh della 'bash -s <PIN>' < slurm/sorscher_dog_submit_della.sh`. One array of five GPU
jobs (one per condition, its three networks running at once on one A100, 23 h limit, gpu-short), then a CPU read job
after the array ends however it ends, then a CPU verdict job. GPU-hours are bounded by 5 × 23 = 115, under the
150 cap. Output `/scratch/gpfs/TENGEL/pt1290/trainRNNbrain/data/sorscher_dog/` (`reads.json`, `verdict.json`).

### Rules (all at factor 0.05 and at 100,000 steps unless stated)

1. **Working network:** decoding error ≤ the larger of 10 cm and 2 × the error of the same decoder applied to the
   true target (the second term matters only for 64 and 128 place cells, whose centres are far apart). Networks that
   do not work are reported and left out of every comparison. A condition with fewer than 2 working networks is
   "not testable".
2. **Reproduction:** the mean active fraction of condition A lies in 60-90%. If not, the hypothesis is "not
   testable in this port".
3. **Comparison of a condition X with A** (`compare` in the read script): *lower* if the mean of A minus the mean of
   X is at least 20 percentage points and every X network is below every A network; *higher*, the mirror; *same* if
   the means differ by less than 10 points; otherwise *unclear*.
4. **Hypothesis (B against A):** *supported* if B is lower; *refuted* if B is the same or higher; *ambiguous* if
   unclear. Reported also at factors 0.025 and 0.10 and at 200,000 steps.
5. **Output dimension (C64 and C128 against A):** *lower* means the number of place cells matters at a fixed target
   shape; *same* means 64 to 512 place cells leave the active fraction unchanged.
6. **Noise (D against A):** *same* means the training noise does not separate the Sorscher networks from the paper's;
   *lower* makes the noise a candidate.
7. **Late change, per condition:** for each working network, the change of the active fraction from 50,000 to 100,000
   steps and from 100,000 to 200,000. *Falling*: every network falls by at least 2 points. *Rising*: every network rises
   by at least 2. *Flat*: every change is under 1 point in size. Otherwise *mixed*. The same batch is used at every
   read point, so these changes carry no batch-to-batch noise.
8. **Removal** (the scout's thresholds): the inactive units are dispensable if the error with them removed is at most
   1.10 × the intact error, and not dispensable above 2 ×.

**My guess before any run:** A 70-85%; B 15-35%; C64 and C128 50-80%; D 65-85%; A flat after 100,000 steps.
