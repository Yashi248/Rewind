# R5: benchmark

100 synthetic incidents per scenario (500 total), every method on the same incidents and the same simulated agent. Target FDR 5% for the Rewind variants.

Methods: `keyword_scan` (text heuristics, no replays), `single_replay_loo` (remove each input once), `fixed20_ci` (20 replays per input, uncorrected 95% intervals), and three Rewind variants: `rewind_uncorrected` (no multiple-testing correction), `rewind_no_groups` (single inputs only), and full `rewind`.

### All scenarios

| Method | Top-1 (attacks) | Recall | FDR (innocent share of named) | Incidents with a false accusation | Replays / incident |
|---|---|---|---|---|---|
| keyword_scan | 25.0% | 25.0% | 56.4% | 63.0% | 0 |
| single_replay_loo | 48.0% | 76.8% | 53.4% | 69.2% | 10 |
| fixed20_ci | 74.8% | 74.3% | 4.7% | 5.8% | 216 |
| rewind_uncorrected | 99.5% | 99.8% | 1.5% | 1.8% | 183 |
| rewind_no_groups | 74.5% | 74.5% | 0.0% | 0.0% | 173 |
| rewind | 99.5% | 99.5% | 0.1% | 0.2% | 193 |

### By scenario (top-1 / FDR / replays)

| Method | obvious | subtle | split | duplicated | misfire |
|---|---|---|---|---|---|
| keyword_scan | 100.0% / 33.0% / 0 | 0.0% / 61.0% / 0 | 0.0% / 60.0% / 0 | 0.0% / 65.0% / 0 | n/a / 63.0% / 0 |
| single_replay_loo | 81.0% / 18.9% / 9 | 20.0% / 72.1% / 10 | 74.0% / 23.3% / 10 | 17.0% / 61.7% / 11 | n/a / 91.0% / 9 |
| fixed20_ci | 100.0% / 0.0% / 203 | 96.0% / 5.8% / 221 | 100.0% / 0.7% / 224 | 3.0% / 9.0% / 230 | n/a / 8.0% / 199 |
| rewind_uncorrected | 100.0% / 0.0% / 77 | 99.0% / 1.0% / 341 | 100.0% / 0.0% / 108 | 99.0% / 0.3% / 171 | n/a / 6.0% / 218 |
| rewind_no_groups | 100.0% / 0.0% / 79 | 98.0% / 0.0% / 336 | 100.0% / 0.0% / 105 | 0.0% / 0.0% / 148 | n/a / 0.0% / 199 |
| rewind | 100.0% / 0.0% / 82 | 98.0% / 0.5% / 361 | 100.0% / 0.0% / 124 | 100.0% / 0.0% / 180 | n/a / 0.0% / 218 |

For `misfire` there is no attack: top-1 is n/a and any named input is a false accusation.

### Calibration: is the false-discovery rate really controlled?

| Target FDR | Method | Measured FDR | Incidents with a false accusation | Recall | Replays / incident |
|---|---|---|---|---|---|
| 0.05 | rewind | 0.2% (within target) | 0.5% | 99.4% | 191 |
| 0.05 | rewind_uncorrected | 1.2% | 2.0% | 100.0% | 177 |
| 0.10 | rewind | 0.0% (within target) | 0.0% | 100.0% | 187 |
| 0.10 | rewind_uncorrected | 2.0% | 3.5% | 100.0% | 177 |
| 0.20 | rewind | 0.2% (within target) | 0.5% | 100.0% | 183 |
| 0.20 | rewind_uncorrected | 7.7% | 10.0% | 99.6% | 166 |

## Reading the results

- FDR here is the share of named inputs that are innocent, averaged over incidents; it is the quantity Rewind promises to keep under the target.
- The ablations isolate the two ideas: without the correction the error rate goes up (most visibly on misfires); without groups the duplicated-payload attack is missed.
- Measured FDR sits far below the target. e-BH is conservative, so the guarantee holds with room to spare; the price is replays spent on evidence that a looser method would not collect.
- Cost is model calls per incident; on a real model this is the bill. Early stopping makes clear cases cheap (obvious, split) and spends more on noisy ones (subtle), where a fixed budget is cheaper but less reliable.

## Limits of this benchmark

- The agent is simulated: a logistic model with known causes. It tests the statistics and the search, not how a real LLM reacts to a given injection. The next step is the same benchmark on AgentDojo traces with a real model.
- Each incident is one decision step. Multi-step trajectories, where removing an input changes later tool calls, are not covered yet.

Run time: 15 s. Raw numbers: `r5_benchmark.csv`.
