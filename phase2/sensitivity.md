# Sensitivity checks

The primary comparison keeps all cases. This secondary analysis drops a case if any accepted nonempty call also appeared in original training, revised training or development. The shared decision classes none and clarify are retained. Intervals resample whole families. The best observed small-model prompt in each panel is retrospective and cannot be interpreted as an independently selected baseline.

## synthetic

Excluded IDs for the sensitivity column include either-0, quote-1, quote-2. The retrospective reference is few.

| System | All | Without repeated targets | Paired change vs few (pp) | 95% CI (pp) |
| --- | --- | --- | --- | --- |
| few | 36/64 | 33/61 | 0.0 | [0.0, 0.0] |
| guided | 16/64 | 14/61 | -31.2 | [-62.5, 0.0] |
| large | 40/64 | 37/61 | 6.2 | [-12.5, 25.0] |
| lora-matched | 34/64 | 31/61 | -3.1 | [-28.1, 21.9] |
| lora | 32/64 | 29/61 | -6.2 | [-31.2, 18.8] |
| original | 19/64 | 17/61 | -26.6 | [-54.7, 3.1] |
| qlora-matched | 32/64 | 30/61 | -6.2 | [-31.2, 18.8] |
| qlora | 0/64 | 0/61 | -56.2 | [-81.2, -31.2] |
| sft-long-matched | 34/64 | 31/61 | -3.1 | [-28.1, 21.9] |
| sft-long | 28/64 | 27/61 | -12.5 | [-43.8, 18.8] |
| sft-repeat | 31/64 | 30/61 | -7.8 | [-39.1, 25.0] |

## bfcl

Excluded IDs for the sensitivity column include no cases. The retrospective reference is guided.

| System | All | Without repeated targets | Paired change vs guided (pp) | 95% CI (pp) |
| --- | --- | --- | --- | --- |
| few | 10/24 | 10/24 | -29.2 | [-42.3, -13.6] |
| guided | 17/24 | 17/24 | 0.0 | [0.0, 0.0] |
| large | 15/24 | 15/24 | -8.3 | [-16.1, 0.0] |
| lora-matched | 16/24 | 16/24 | -4.2 | [-15.4, 11.1] |
| lora | 15/24 | 15/24 | -8.3 | [-24.0, 11.1] |
| original | 16/24 | 16/24 | -4.2 | [-15.0, 0.0] |
| qlora-matched | 5/24 | 5/24 | -50.0 | [-64.3, -27.8] |
| qlora | 6/24 | 6/24 | -45.8 | [-65.2, -21.1] |
| sft-long-matched | 10/24 | 10/24 | -29.2 | [-44.4, -13.0] |
| sft-long | 17/24 | 17/24 | 0.0 | [0.0, 0.0] |
| sft-repeat | 16/24 | 16/24 | -4.2 | [-11.5, 0.0] |

## alternatives

Excluded IDs for the sensitivity column include choice-lookup-3. The retrospective reference is few.

| System | All | Without repeated targets | Paired change vs few (pp) | 95% CI (pp) |
| --- | --- | --- | --- | --- |
| few | 8/8 | 7/7 | 0.0 | [0.0, 0.0] |
| guided | 4/8 | 4/7 | -50.0 | [-100.0, 0.0] |
| large | 8/8 | 7/7 | 0.0 | [0.0, 0.0] |
| lora-matched | 8/8 | 7/7 | 0.0 | [0.0, 0.0] |
| lora | 8/8 | 7/7 | 0.0 | [0.0, 0.0] |
| original | 5/8 | 4/7 | -37.5 | [-50.0, -25.0] |
| qlora-matched | 8/8 | 7/7 | 0.0 | [0.0, 0.0] |
| qlora | 0/8 | 0/7 | -100.0 | [-100.0, -100.0] |
| sft-long-matched | 8/8 | 7/7 | 0.0 | [0.0, 0.0] |
| sft-long | 4/8 | 4/7 | -50.0 | [-100.0, 0.0] |
| sft-repeat | 4/8 | 4/7 | -50.0 | [-100.0, 0.0] |

## agent

Excluded IDs for the sensitivity column include agent-catalog-2. The retrospective reference is few.

| System | All | Without repeated targets | Paired change vs few (pp) | 95% CI (pp) |
| --- | --- | --- | --- | --- |
| few | 11/16 | 10/15 | 0.0 | [0.0, 0.0] |
| guided | 9/16 | 8/15 | -12.5 | [-37.5, 0.0] |
| lora | 16/16 | 15/15 | 31.2 | [0.0, 75.0] |
| original | 2/16 | 2/15 | -56.2 | [-100.0, -12.5] |
| qlora | 16/16 | 15/15 | 31.2 | [0.0, 75.0] |
| sft-long | 14/16 | 13/15 | 18.8 | [-18.8, 75.0] |
