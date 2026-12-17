# Development and SFT study

| System | Exact /24 | Valid % | Tool % | Args % |
| --- | --- | --- | --- | --- |
| few | 15 | 75.0 | 62.5 | 60.0 |
| guided | 9 | 50.0 | 37.5 | 40.0 |
| lora | 14 | 70.8 | 58.3 | 80.0 |
| original | 12 | 62.5 | 50.0 | 60.0 |
| qlora | 0 | 0.0 | 12.5 | 46.7 |

| Trial | Seed | Trainable | Train CE | Validation CE | Seconds | Peak MiB | Exact /24 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| sft-alpha | 207 | 540672 | 0.3006 | 0.1692 | 15.2 | 1374.9 | 9 |
| sft-corrupt | 207 | 540672 | 0.3825 | 0.1289 | 33.4 | 1374.9 | 7 |
| sft-long | 207 | 540672 | 0.1228 | 0.0508 | 19.6 | 1376.9 | 15 |
| sft-modules | 207 | 1081344 | 0.1427 | 0.1358 | 20.6 | 1381.1 | 15 |
| sft-narrow | 207 | 540672 | 0.1900 | 0.1195 | 16.4 | 1356.2 | 15 |
| sft-rank | 207 | 270336 | 0.2063 | 0.1320 | 24.3 | 1371.8 | 15 |
| sft-rate | 207 | 540672 | 0.3359 | 0.2177 | 14.2 | 1374.9 | 9 |
| sft-reference | 207 | 540672 | 0.2112 | 0.1107 | 39.0 | 1381.5 | 15 |
| sft-repeat | 901 | 540672 | 0.1296 | 0.0678 | 20.1 | 1376.9 | 16 |

![Training and validation losses](evidence/study.png)

Train CE is the trainer mean. The chart shows logged intervals and epoch-end evaluations. Wall times include validation and checkpoint writes with variable GPU contention. Generation is measured separately. See [raw trial records](evidence/study/) and [frozen choice](evidence/choice.json).
