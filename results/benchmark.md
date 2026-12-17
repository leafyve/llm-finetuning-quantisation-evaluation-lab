# Validation inference benchmark

Four requests, one per tool, repeated three times after one warm-up batch. Exact counts out of 12 include repeats and describe this workload only.

| Model | Prompt | Batch | Input tok/row | Output tok | Median batch ms | Tok/s | Rows/s | Peak MiB | Load s | Exact / 12 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| BF16 base | base | 1 | 114.2 | 231 | 591.8 | 31.67 | 1.65 | 957.0 | 0.58 | 3 |
| BF16 base | base | 4 | 114.2 | 231 | 716.6 | 109.07 | 5.67 | 974.0 | 0.48 | 3 |
| BF16 base | few | 4 | 278.2 | 255 | 869.8 | 96.62 | 4.55 | 1004.8 | 0.53 | 9 |
| BF16 base | short | 4 | 59.2 | 324 | 1503.6 | 72.07 | 2.67 | 963.7 | 0.55 | 6 |
| FP16 base | base | 4 | 114.2 | 231 | 706.0 | 109.68 | 5.7 | 978.1 | 0.5 | 3 |
| FP32 base | base | 4 | 114.2 | 231 | 729.8 | 104.05 | 5.41 | 1941.1 | 0.61 | 3 |
| Int8 base | base | 4 | 114.2 | 243 | 3401.7 | 23.86 | 1.18 | 644.0 | 1.94 | 3 |
| BF16 LoRA | base | 4 | 114.2 | 246 | 1189.7 | 67.24 | 3.28 | 976.6 | 0.74 | 12 |
| Merged LoRA | base | 4 | 114.2 | 246 | 941.4 | 88.38 | 4.31 | 974.0 | 0.62 | 12 |
| NF4 base | base | 4 | 114.2 | 438 | 3025.7 | 48.37 | 1.33 | 471.2 | 0.98 | 3 |
| NF4 QLoRA | base | 4 | 114.2 | 246 | 2160.1 | 38.06 | 1.86 | 473.2 | 1.02 | 12 |

LoRA merging changed 0 of 12 decoded strings relative to the attached adapter. Merging includes a BF16 weight update, so exact equivalence is not guaranteed.

Batch timing excludes loading, tokenisation, transfers to the GPU and decoding to text. Totals include stop tokens. Peak MiB measures allocated CUDA tensors during warmed generation. Input length and output length both affect throughput. Compare prompts and batch sizes separately.
