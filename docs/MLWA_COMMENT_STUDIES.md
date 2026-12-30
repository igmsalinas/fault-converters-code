# Two studies added before the MLWA submission

This file was committed before any result was seen. Deviations go in the last section, with
the reason; the design is not changed to improve a result.

## Study 1. How much of the gain comes from the shape of the synthetic fault?

**Question.** The heuristic and averaged-model negatives differ in size as well as in shape.
How much of the gain remains when size, distribution over frequency and smoothness are equal?

**Arms** (ten paired seeds, 200042-200051, all thirty networks retrained):

| Arm | Negative |
|---|---|
| Physical | Nominal-load ratio of the averaged model (unchanged) |
| Heuristic | The eleven operations of the archived comparison (unchanged) |
| Matched | Smooth random magnitude and phase, applied before standardization |

**Matching.** For each anchor the matched arm makes the same physical draw (mode and
severity), measures the energy of its change at the encoder input in five contiguous bands
(edges 0.4, 0.7, 2 and 8 kHz), discards it and builds `exp(s(f) (a(f) + j b(f)))`. `a` and `b` are
independent zero-mean Gaussian curves of log frequency; the smooth envelope `s` is solved so
that the energy is equal in every band. Matching is therefore draw by draw, which implies the
same distributions. The correlation length (0.25 decades) is the value of the grid 0.15-0.50
whose smoothness is closest to that of the physical ratios. No detection result was used.
`matched_negative_design_check.json` must exist and pass (norm and band shares within 1%)
before training starts.

**Shared within a seed.** Initial weights, healthy sweeps and their order, benign variants
(separate random stream), optimizer, maximum of 150 epochs, stopping rule (patience of 25 on
the validation loss, each arm with its own fixed validation negatives), 5-NN score and 97.5th
percentile threshold on the same 100 healthy sweeps. The archived comparison did not isolate
the random stream of the heuristic arm; it stays in the paper as it is.

**Measures.** F1, false alarms per 100 healthy sweeps, and recall of isolated ESR faults of the
inductor and the capacitor. Conditions: clean; and 0.15 dB / 0.75 deg with 30 realizations common to
all networks, with the clean threshold (frozen) and with noisy healthy calibration.
Secondary: the other modes, AP at 5% prevalence, and the independent units.

**Test.** Exact two-sided sign-flip test over ten pairs. Seeds share the test sweeps, so this
measures consistency between trainings, not variability between converters.

**Primary contrast:** clean F1 on the benchmark, physical minus matched (`D`).

| Outcome | Reading | Change in the paper |
|---|---|---|
| `D` >= 0.05, p <= 0.05 | The physical shape adds a material gain beyond size, bands and smoothness | State the part of the total gain that remains |
| 0.02 <= `D` < 0.05, p <= 0.05 | Small but consistent contribution | Most of the gain is attributed to size and smoothness |
| \|`D`\| < 0.02, or p > 0.05 | No demonstrated advantage of the shape | Lower Section 6.1, abstract, highlights and conclusion |
| `D` <= -0.02, p <= 0.05 | The matched control is better | Say so and drop the claim for the physical shape |

The ESR recalls are read separately, with 10 percentage points as a material difference, and
are reported even if they disagree with F1. If the arms differ by more than 3 false alarms per
100, AP is used to separate ranking from threshold. If clean and noisy conclusions differ, both
are given. The share of the gain due to shape, (physical - matched) / (physical - heuristic),
is only quoted if the total gain is at least 0.05.

**Limits known in advance.** The matched control inherits its band energies and sizes from the
averaged model, so an equal result would not mean that the model is useless: it would mean
that its size and band information suffice. The control changes sign, magnitude-phase relation
and in-band shape together and cannot separate them. Some matched curves resemble a physical
one by chance (share with cosine above 0.9 in the design check), which makes the contrast
slightly conservative.

## Study 2. How reliable is the alarm, and how does it change with the load?

### 2a. Reserved calibration

**Design.** The 400 healthy benchmark sweeps outside the test set are split at random into 200
for training, 100 for stopping and 100 only for the threshold; 5 splits by 10 seeds, 50
networks. Standardization is refitted on the 200 training sweeps. For the same network two
thresholds are compared: *reserved* (calibration sweeps) and *reused* (stopping sweeps, the
practice in the paper). The same splits are applied to uniform and frequency-weighted fitting,
Ledoit-Wolf, rank-by-variance PCA and nearest neighbors.

**Evaluation.** The 100 healthy test sweeps and the 100 healthy independent units, below and
above 4 ohm, with a finer split (2-3, 3-4, 4-6, 6-8 ohm) for description only. The independent
units are not used to fit, stop, calibrate or choose anything.

**Measures.** Spread of the threshold (coefficient of variation and shares of split and seed);
false alarms (mean, 5th-95th percentile over the 50 networks) overall and by load; expected
share of correct alarms at 5% prevalence by load. The interval of the low-minus-high-load
difference resamples sweeps, because the 50 networks see the same units.

| Outcome | Reading |
|---|---|
| Reserved lowers mean false alarms by >= 2 points on either set | Reusing the stopping sweeps was optimistic; reserved sweeps recommended for that reason |
| Difference below 2 points | Reuse is not the main source of error; the sample size of the calibration or the change of units is |
| 95th percentile of false alarms above 5% on the benchmark (twice the nominal target) | 100 sweeps do not guarantee the target rate, even when reserved |
| Excess below 4 ohm with an interval above zero on both sets | Effect of load, general within this simulator |
| Excess only on the independent units | Real for those units; a general effect is not shown |
| Interval includes zero on both | The low-load excess in the paper is not confirmed; weaken the text |

With 100 exchangeable healthy scores the expected false-alarm rate of this rule is 3.4%, with
a 95% range of 0.9-7.6% (order statistics, any continuous detector). This is the reference for
the observed spread, to which the evaluation on 100 sweeps adds binomial noise.

### 2b. Repeated noise

**Design.** Thirty realizations per level of the noise grid (0.05-0.60 dB), the same for every
method, applied to the ten archived networks and to the comparators. Protocols as in the
paper: frozen, and recalibrated with noisy healthy sweeps. The independent units are scored at
0.15 dB / 0.75 deg only.

**Measures.** Mean and SD over realizations (networks averaged within each realization) of F1,
false alarms, recall by mode and AP.

| Outcome | Reading |
|---|---|
| Network flags fewer healthy sweeps than uniform fitting in all 30 realizations, frozen | The conclusion of the paper does not depend on the realization |
| It fails in some realizations | Give the frequency and qualify the conclusion |
| A single-realization value in the paper lies outside the range of the 30 | Say so and use the mean of the 30 |

The means over 30 realizations replace the single-realization values in the text and in the
noise table; the archived file is kept.

## Numerical environment

All new networks are trained and scored on one CPU (Apple M5, TensorFlow 2.21, float32). The
archived networks reload here with the archived weight hash and the comparators reproduce their
archived thresholds, but the embeddings differ from the archived ones (mean 0.006, maximum
0.04 on unit vectors). A float64 re-implementation agrees with this CPU to 3e-5, and emulating
the reduced-precision matrix products that TensorFlow enables on recent GPUs (TF32) reproduces
most of the archived difference. The archived scores thus carry that rounding: mean clean F1 is 0.941 there
and 0.943 here, the same to two decimals. Within each study all figures come from one machine.

## Files

`src/data/matched_perturbation.py`, `scripts/mlwa_comment_studies.py`,
`scripts/run_matched_negative_control.py`, `scripts/run_reserved_calibration.py`. Results go to
`papers/results/mlwa_study_dataset02/` under new names (`matched_negative_*`,
`reserved_calibration*`, `repeated_noise*`); networks and scores to
`experiments/mlwa_comment_studies/` (not versioned). Finished networks are skipped on restart.

## Deviations

No change to the design. Before the first commit of this file, a short end-to-end run (one training epoch, two splits) was
made to check the code; its output for the Ledoit-Wolf comparator on two splits was displayed.
Nothing in the design was changed after it.

Added after the results, with the same noise bank and saved scores and no new network
(`scripts/summarize_repeated_noise_additions.py`): rank-8 PCA refitted on the noisy training
sweeps, recall on the guard-band faults of the new units, and SD over seeds. They only fill
columns and bands of existing tables and figures.

## Outcomes

- Study 1: |`D`| < 0.02 and p > 0.05, "no demonstrated advantage of the shape".
- Study 2a: reserving the calibration sweeps does not lower false alarms by 2 points on either
  set (they are slightly higher); the 95th percentile exceeds 5% on the benchmark; the excess
  below 4 ohm appears on the independent units only.
- Study 2b: every network flags fewer healthy sweeps than uniform fitting in all 30
  realizations of every level. Of 252 archived single-realization values, 18 lie outside the
  range of the 30, all close to its limits (most in the comparators); none changes a conclusion.
  The paper uses the means of the 30.
