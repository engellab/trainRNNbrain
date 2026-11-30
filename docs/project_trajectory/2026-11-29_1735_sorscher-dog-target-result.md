## 2026-11-29 17:35 — Result: the difference-of-Gaussians target keeps the Sorscher networks mostly active

Result of the test pre-registered in `2026-11-29_0902_rules-sorscher-dog-target.md` (terms, code, conditions and
rules are defined there). Branch `wp/dog-output-test`. Della chain: training array 18610592 (5 conditions × 3 seeds,
one A100 per condition, 6.1-6.8 h each, 33 GPU-hours in all), read 18610593 (48 min, CPU), verdict 18610594. All
jobs completed. Output on Della: `/scratch/gpfs/TENGEL/pt1290/trainRNNbrain/data/sorscher_dog/` (`reads.json`,
`verdict.json`, weights at every read point); a copy of the two JSON files is in
`~/firstmate/data/dog-output-test/final/` on the Mac.

**Verdict (rule 4): supported.** Networks of 4,096 units trained with the plain Gaussian target (condition B) have
far fewer active units than networks trained with the DoG target (condition A), with the same 512 place cells and
everything else unchanged. The comparison is "lower" at all three factors (0.025, 0.05, 0.10) and at both 100,000
and 200,000 training steps.

### Numbers (factor 0.05; one value per seed 1, 2, 3)

| Condition | Decoding error at 100k (cm) | % active at 100k | % active at 200k | Silent units at 100k / 200k |
|---|---|---|---|---|
| A: DoG, 512 place cells | 4.6, 4.6, 4.7 | 74.8, 70.2, 69.6 | 72.1, 67.7, 67.4 | 742-999 / 754-1,026 |
| B: plain, 512 | 4.4, 4.4, 4.4 | 18.6, 19.0, 20.2 | 13.9, 13.7, 14.4 | 1,302-1,521 / 2,016-2,281 |
| C64: DoG, 64 | 45.3, 46.4, 45.5 | 88.6, 88.4, 88.4 | 79.6, 78.7, 77.8 | 134-168 / 228-263 |
| C128: DoG, 128 | 25.1, 25.2, 25.4 | 77.6, 81.8, 87.3 | 76.5, 80.1, 84.5 | 347-757 / 396-796 |
| D: A + noise σ = 0.05 | 102, 98, 101 (chance) | 96.2, 97.6, 96.3 | 93.4, 94.9, 94.4 | 0 / 0 |

"Silent" means zero rate on every step of every one of the 1,000 evaluation trajectories. The decoder applied to the
true target has an error of 4.3 cm with 512 place cells, 27 cm with 128 and 62 cm with 64, so the C64 and C128
networks count as working under rule 1 (error at most twice that value). D networks never learned: their error
stayed at chance (about 100 cm) for all 200,000 steps.

- **Rule 2, reproduction:** A has a mean of 71.5% active at 100,000 steps, inside the 60-90% window and inside the
  64-87% range of the public DoG networks counted by the scout. B has 19% at 100,000 steps; the scout's one public
  plain-target network has 18%.
- **Rule 4, B against A:** the means differ by 52 percentage points at 100,000 steps (71.5% against 19.3%) and by
  55 points at 200,000 (69.1% against 14.0%), and every B network is below every A network. At factor 0.025 B has
  20-22% active against 72-78% for A; at 0.10, 16-18% against 66-70%.
- **Rule 5, number of place cells at a fixed DoG shape:** at factor 0.05, C64 against A is "unclear" at 100,000
  steps (C64 has 17 points more active units, short of the 20-point "higher" margin) and "same" at 200,000 (9.6
  points more). C128 against A is "unclear" at 0.05 and "same" at 0.025 and 0.10. Reducing the
  place cells from 512 to 128 or 64 does not reduce the fraction of active units; if anything the fraction is
  higher. The one exception is C64 at factor 0.10 and 200,000 steps, where C64 is "lower" (40% against 65%): late
  in training many C64 units fall between 5% and 10% of the 95th-percentile participation.
- **Rule 6, training noise:** "not testable", because no D network learned. In trained A networks the median
  non-zero rate is about 0.03 (seed 1, 100,000 steps), smaller than the noise standard deviation of 0.05 added to
  every unit's net input at every step. The paper's σ = 0.05 is set for trainRNNbrain's networks, whose rates are on
  a different scale, so this test cannot say whether noise contributes to the difference between the two code bases.
  A fair version would scale σ to the rate scale of the Sorscher networks; it was not run.
- **Rule 7, late change:** A is flat from 50,000 to 100,000 steps (changes of −0.1 to +0.5 points) and falling from
  100,000 to 200,000 (−2.2 to −2.7 points, just past the 2-point threshold). B is falling in both intervals: −7 to
  −9 points, then −5 to −6 points, and its silent units grow from about 1,400 to about 2,150 between 100,000 and
  200,000 steps. C64 is falling (−6, then −9 to −11 points). C128 is mixed (−0.8 to −2.7 points). The number of
  active units in B was still decreasing at 200,000 steps, twice the code's default length; in A it was decreasing
  by about 1 point per 40,000 steps.
- **Rule 8, removal** (on a separate batch of 1,000 trajectories; random draws remove as many units as are
  inactive):

| Condition | Inactive units removed | Error intact → inactive removed (cm), 100k | Ratio 100k | Ratio 200k | Same number removed at random, 200k (cm) |
|---|---|---|---|---|---|
| A | 1,032-1,247 | 4.6 → 4.9-5.0 | 1.07-1.08 | 1.07-1.10 | 84-89 |
| B | 3,268-3,336 | 4.4 → 16.8-21.1 | 3.8-4.8 | 2.6-3.4 | 135-136 |
| C64 | 467-475 | 44-45 → 44-46 | 1.00-1.02 | 1.00-1.07 | 78 |
| C128 | 521-918 | 23-24 → 24 | 1.01-1.02 | 1.00-1.03 | 66-79 |

  In A, C64 and C128 the inactive units are dispensable (ratio at most 1.10; A seed 1 at 200,000 steps is 1.102, at
  the threshold). In B they are not dispensable: removing B's roughly 3,300 inactive units (81% of the network)
  raises the error from 4.4 cm to 17-21 cm at 100,000 steps. Removing as many random units raises it to about
  135 cm, so the inactive B units matter far less than random ones, but they are not negligible. About 1,300-1,500
  of them are silent at 100,000 steps; the other 1,800-2,000 have non-zero participation below the 5% threshold and,
  taken together, still contribute to the output. The M04 count therefore separates A from B more sharply than the
  removal test does. The rule-4 verdict is stated on the M04 count, as pre-registered.

**My guess before the run** (rules entry): A 70-85% (it was 70-75%), B 15-35% (19-20%), C64 and C128 50-80%
(78-88%, higher than guessed), D 65-85% (D did not learn), A flat after 100,000 steps (it fell by about 2.5 points).

### What the result says about the hypothesis

In the Sorscher code, changing only the place-code target from DoG to a plain Gaussian reduces the fraction of active
units at N = 4,096 from about 70% to about 19% at the code's default length. The plain-target value is close to the
13-19% of the paper's own networks at N = 4,000. The output dimension does not explain the difference: DoG targets
over 64 or 128 place cells give 78-88% active. The target's shape does. The comparison is consistent with the
hyper-flip-flop observation (more complex outputs, more active units) but does not show that complexity is the
cause: the DoG and plain targets also differ in width and in having a surround, and this test does not separate
those properties.

### Figure

![active fraction and decoding error through training](../../img/internal_figures/sorscher_dog.png)

`img/internal_figures/sorscher_dog.{pdf,png}`. (a) % of the 4,096 units active (M04, factor 0.05) against training
step; thin lines are networks, thick lines the condition means; dotted line at the code's default length. (b) Decoding
error against step. (c) % active at 100,000 steps (filled) and 200,000 steps (open). (d) Removal at 200,000 steps:
error intact, with the inactive units removed and with as many random units removed (mean of 20 draws).

Redraw on the Mac: `python trainRNNbrain/experiments_and_analysis/sorscher_dog_fig.py <reads.json>
img/internal_figures/sorscher_dog`.

### Before the chain

The read and verdict scripts were run on the Mac on the 50,000- and 100,000-step weights of two seeds of A, B and
C64, copied while the array was still training, to check that the chained read job would not fail. Those interim
numbers equal the final ones above at those steps.
