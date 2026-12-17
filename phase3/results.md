# Phase 3 measured results

## Development selection

Chosen 0.5B prompt **examples**. Counts are exact. The gate uses the four standalone prompts only.

| System | Two /20 | Single /4 |
| --- | --- | --- |
| legacy | 0 | 4 |
| clean | 0 | 4 |
| plan | 0 | 0 |
| examples | 2 | 0 |
| planner-207 | 12 | 4 |
| early-207 | 12 | 4 |
| matched-207 | 16 | 4 |
| planner-901 | 16 | 4 |
| early-901 | 20 | 4 |
| matched-901 | 15 | 3 |

| Seed | Parameters | Mean train CE | Dev CE 24 | Dev CE 48 | Dev CE 72 | Seconds | Peak MiB |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 207 | 540672 | 0.0384 | 0.02288 | 0.03136 | 0.05958 | 48.82 | 1509.26 |
| 901 | 540672 | 0.03721 | 0.0436 | 0.00503 | 0.00733 | 53.94 | 1510.55 |

## Final exact calls and execution

Known, revisited and novel make up the 48 primary requests. Executed counts exact ordered bound calls with matching evidence. Single and stress are separate. All denominators include malformed responses.

| Model | Known /16 | Revisited /16 | Novel /16 | Single /8 | Stress /8 | Primary /48 | Executed /48 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| legacy | 0 | 0 | 0 | 4 | 0 | 0 | 0 |
| clean | 0 | 0 | 0 | 4 | 0 | 0 | 0 |
| plan | 0 | 0 | 0 | 4 | 0 | 0 | 0 |
| examples | 4 | 5 | 0 | 2 | 1 | 9 | 9 |
| previous | 0 | 0 | 0 | 4 | 0 | 0 | 0 |
| large | 10 | 12 | 8 | 8 | 0 | 30 | 30 |
| planner-207 | 8 | 5 | 10 | 6 | 0 | 23 | 23 |
| planner-901 | 16 | 2 | 16 | 7 | 1 | 34 | 34 |
| early-207 | 12 | 3 | 14 | 5 | 0 | 29 | 29 |
| matched-207 | 8 | 9 | 3 | 0 | 3 | 20 | 20 |
| early-901 | 16 | 2 | 16 | 7 | 0 | 34 | 34 |
| matched-901 | 8 | 14 | 4 | 0 | 4 | 26 | 26 |

## Two-step errors

Schema accepts a well-formed single call. Arity requires two objects. Step scores compare the corresponding object by position. References require the exact dependency edge and destination field on the 20 dependent plans.

| Model | Schema | Arity | Step 1 | Step 2 | Tool order | Args | Refs /20 | Dependent /20 | Independent /28 | Capped |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| legacy | 25 | 0 | 14 | 0 | 0 | 0 | 0 | 0 | 0 | 1 |
| clean | 29 | 0 | 13 | 0 | 0 | 0 | 0 | 0 | 0 | 1 |
| plan | 9 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 2 |
| examples | 28 | 9 | 31 | 17 | 9 | 9 | 5 | 5 | 4 | 0 |
| previous | 33 | 0 | 21 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| large | 34 | 34 | 34 | 30 | 30 | 30 | 10 | 10 | 20 | 0 |
| planner-207 | 32 | 35 | 30 | 29 | 30 | 23 | 12 | 8 | 15 | 0 |
| planner-901 | 41 | 47 | 39 | 35 | 41 | 34 | 13 | 13 | 21 | 0 |
| early-207 | 40 | 39 | 40 | 30 | 35 | 29 | 8 | 8 | 21 | 0 |
| matched-207 | 24 | 41 | 35 | 29 | 40 | 20 | 15 | 12 | 8 | 1 |
| early-901 | 40 | 48 | 40 | 35 | 40 | 34 | 14 | 14 | 20 | 0 |
| matched-901 | 30 | 46 | 40 | 32 | 46 | 26 | 16 | 12 | 14 | 0 |

## Paired difference from examples

Percentage points and 95% percentile intervals from 10,000 paired cluster bootstrap draws. Pair clusters group by ordered tool names (9). The frame sensitivity column uses 12 wording families. Two-sided exact sign randomisation uses pair clusters. No multiplicity adjustment.

| Model | Gains | Losses | Delta | Pair CI | Frame CI | p |
| --- | --- | --- | --- | --- | --- | --- |
| legacy | 0 | 9 | -18.75 | -42.3 to +0.0 | -41.7 to +0.0 | 0.5 |
| clean | 0 | 9 | -18.75 | -42.3 to +0.0 | -41.7 to +0.0 | 0.5 |
| plan | 0 | 9 | -18.75 | -42.3 to +0.0 | -41.7 to +0.0 | 0.5 |
| examples | 0 | 0 | 0.0 | +0.0 to +0.0 | +0.0 to +0.0 | 1.0 |
| previous | 0 | 9 | -18.75 | -42.3 to +0.0 | -41.7 to +0.0 | 0.5 |
| large | 25 | 4 | 43.75 | +8.3 to +76.7 | +6.2 to +75.0 | 0.125 |
| planner-207 | 15 | 1 | 29.17 | +6.2 to +56.2 | +6.2 to +56.2 | 0.09375 |
| planner-901 | 29 | 4 | 52.08 | +9.6 to +100.0 | +16.7 to +83.3 | 0.0625 |
| early-207 | 25 | 5 | 41.67 | -1.7 to +81.8 | +4.2 to +75.0 | 0.10938 |
| matched-207 | 11 | 0 | 22.92 | +4.5 to +45.0 | +4.2 to +45.8 | 0.125 |
| early-901 | 28 | 3 | 52.08 | +12.5 to +100.0 | +18.8 to +83.3 | 0.03125 |
| matched-901 | 17 | 0 | 35.42 | +10.0 to +61.5 | +12.5 to +62.5 | 0.125 |

## Observed generation costs

Computed over all 64 prompts. Median batch of eight, generated tokens divided by total timed seconds and peak allocated CUDA memory. Excludes model loading, tokenisation and execution. Output lengths and contention vary.

| Model | Batch ms | Tokens/s | MiB |
| --- | --- | --- | --- |
| legacy | 4040.2 | 60.17 | 1170.2 |
| clean | 3847.2 | 66.1 | 1175.4 |
| plan | 4342.9 | 82.49 | 1039.8 |
| examples | 3493.0 | 90.92 | 1249.7 |
| previous | 3869.1 | 54.91 | 1032.3 |
| large | 4880.5 | 63.6 | 3519.2 |
| planner-207 | 4800.9 | 71.59 | 1041.8 |
| planner-901 | 4504.3 | 75.77 | 1041.8 |
| early-207 | 4116.7 | 83.02 | 1040.6 |
| matched-207 | 5550.1 | 67.4 | 1251.3 |
| early-901 | 3608.9 | 94.66 | 1040.6 |
| matched-901 | 4255.3 | 80.9 | 1251.3 |

## Sensitivity to repeated component calls

Post hoc exclusion of any two-step case sharing even one full component with Phase 3 training (0), development (1) or any earlier lab split (18). This changes the mix of tasks. The original denominator stays primary.

| System | Exact without shared components |
| --- | --- |
| legacy | 0/29 |
| clean | 0/29 |
| plan | 0/29 |
| examples | 4/29 |
| previous | 0/29 |
| large | 17/29 |
| planner-207 | 14/29 |
| planner-901 | 24/29 |
| early-207 | 18/29 |
| matched-207 | 13/29 |
| early-901 | 25/29 |
| matched-901 | 14/29 |

## Exact counts by wording family

| Family | legacy | clean | plan | examples | previous | large | planner-207 | planner-901 | early-207 | matched-207 | early-901 | matched-901 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| replenish | 0 | 0 | 0 | 0 | 0 | 4 | 4 | 4 | 4 | 0 | 4 | 0 |
| invoice | 0 | 0 | 0 | 0 | 0 | 2 | 0 | 4 | 4 | 0 | 4 | 0 |
| delay | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 4 | 0 | 4 | 4 | 4 |
| pickup | 0 | 0 | 0 | 4 | 0 | 4 | 4 | 4 | 4 | 4 | 4 | 4 |
| stock-window | 0 | 0 | 0 | 1 | 0 | 4 | 0 | 0 | 0 | 4 | 0 | 4 |
| price-window | 0 | 0 | 0 | 4 | 0 | 0 | 4 | 1 | 0 | 4 | 2 | 4 |
| pair | 0 | 0 | 0 | 0 | 0 | 4 | 1 | 1 | 0 | 0 | 0 | 2 |
| same-item | 0 | 0 | 0 | 0 | 0 | 4 | 0 | 0 | 3 | 1 | 0 | 4 |
| two-dates | 0 | 0 | 0 | 0 | 0 | 4 | 0 | 4 | 3 | 0 | 4 | 0 |
| bill | 0 | 0 | 0 | 0 | 0 | 0 | 4 | 4 | 4 | 3 | 4 | 4 |
| schedule | 0 | 0 | 0 | 0 | 0 | 4 | 4 | 4 | 4 | 0 | 4 | 0 |
| audit | 0 | 0 | 0 | 0 | 0 | 0 | 2 | 4 | 3 | 0 | 4 | 0 |

![Observed training and development losses](evidence/loss.png)

![Exact plans by group and paired intervals](evidence/comparison.png)

## Retired Phase 2 diagnostic

These eight old requests are excluded from final estimates. Margin is the median logit for calls minus tool after a supplied opening brace and quotation mark. Free decoding and forced calls-array opening use the Phase 2 scorer and share an 80-token total budget. Tool means the complete ordered sequence of tool names.

| System | Margin | Free tool | Free exact | Prefix tool | Prefix exact | Aligned tool | Aligned exact |
| --- | --- | --- | --- | --- | --- | --- | --- |
| legacy | -5.625 | 0 | 0 | 0 | 0 | 0 | 0 |
| clean | -5.562 | 0 | 0 | 0 | 0 | 0 | 0 |
| previous | -3.312 | 0 | 0 | 0 | 0 | 0 | 0 |
| examples | 3.312 | 4 | 4 | 0 | 0 | 4 | 4 |
| large | 5.375 | 3 | 3 | 0 | 0 | 2 | 2 |
| planner-207 | 15.156 | 6 | 4 | 6 | 4 | 6 | 4 |
| planner-901 | 15.531 | 4 | 4 | 4 | 4 | 4 | 4 |
