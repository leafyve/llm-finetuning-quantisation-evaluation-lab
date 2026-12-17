# What changed after adaptation?

## Prompting accounts for most of the improvement

Before training, the [validation run](../results/baseline.md) produced 19/64 exact calls with the basic prompt and 51/64 with four examples. All 13 remaining failures were document comparisons. On the [test split](../results/comparison.md), the same four-shot system handled every comparison and missed two arithmetic requests instead. Changing sentence families moved the apparent bottleneck. Validation and test timings were also collected under different GPU loads.

The basic prompt failed 38 test cases. In 31 it missed the tool, in four it chose the tool but broke the schema and in three it produced valid arguments with the wrong values. For instance, a catalogue query elicited the SKU as the tool name. Four-shot prompting fixed 36 calls and lost none. The two remaining errors were

| Case | Observed failure | Why it matters |
| --- | --- | --- |
| math-9-7 | Copied 40 as 4 in a division request | A valid structure can still give the wrong result |
| math-8-0 | Returned add as the tool and placed operands outside args | An operation name is not a callable tool in this schema |

Both adapters corrected those two calls and preserved the other 62. The gain over four-shot is 3.125 percentage points. This is just two discordant pairs, one in each of two arithmetic frames. A different prompt, seed or set of families could change the ranking. Compare the [four-shot](../results/test/few.json), [LoRA](../results/test/lora.json) and [QLoRA](../results/test/qlora.json) records by ID.

## Training cost and potential overfitting

Both runs used 72 optimiser steps, with checkpoints at 24, 48 and 72. Validation cross-entropy fell each epoch, from 0.03501 to 0.00493 for LoRA and 0.01188 to 0.00453 for QLoRA. The improvement from epoch two to epoch three was much smaller than the first drop. The last logged training intervals were 0.0004 and 0.0003 respectively. The persistent gap and repeated templates make memorisation of the grammar plausible, even though validation loss never turned upward. Teacher-forced loss is not free-generation accuracy.

The first LoRA attempt used full-sequence vocabulary projections and ran into shared-memory pressure while other workloads were active. It was stopped before its first checkpoint. Its logs remain separate under `runs/initial-full-logits`. The completed runs keep the full input context and project only the suffix needed for next-token loss. [A CPU test](../tests/test_loss.py) checks the loss and gradients against the full calculation on a small Qwen model.

The completed runs took 250.05 and 140.55 seconds including validation and checkpoint writes. Their peak training allocations were 1,136.8 and 642.7 MiB. The timing difference is confounded by concurrent GPU work. These are single runs with no energy or monetary cost measurement. At batch size eight, median LoRA and four-shot generation times were within four milliseconds. There is no reliable latency payback estimate for training. An adapter may still justify its maintenance if a smaller prompt or strict format is important and the improvement holds on independent requests.

## Inference trade-offs

The [test suite](../results/comparison.md) measures quality across 64 paired requests. The [validation microbenchmark](../results/benchmark.md) isolates settings on the same four requests repeated three times. The latter has four distinct inputs, so the repeat count cannot be used to enlarge the accuracy sample.

- **Quantisation.** On test, NF4 QLoRA used 495.4 MiB versus 1,001.6 MiB with BF16 LoRA, about 50.5% less peak allocation. Both emitted 1,306 tokens. QLoRA delivered 61.21 tokens/s versus 138.77 for LoRA. Unadapted int8 and NF4 also used less memory than the BF16 original, but both were slower and lost exact calls. NF4 reached the output limit seven times. The int8 kernel reported casting BF16 inputs to FP16 during quantisation.
- **Reduced precision.** At batch four the original model used 1,941.1 MiB in FP32, 978.1 MiB in FP16 and 974.0 MiB in BF16. Throughput ranged from 104.05 to 109.68 tokens/s. This small sample provides stronger evidence for a memory reduction than a speed difference. The FP32 run upcasts the same source weights.
- **Batching.** With the basic BF16 prompt, batch four processed 5.67 requests/s versus 1.65 at batch one. Median wait per batch increased from 592 to 717 ms. Bulk throughput and single-request latency answer different questions.
- **Context.** Removing type and value guidance shortened the prompt from about 114 to 59 tokens. Generated output grew from 231 to 324 total tokens and three completions reached the cap. The shorter prompt took longer. This changes prompt content as well as length, so it does not isolate the cost of attention.
- **Merging.** Merging LoRA into a fresh BF16 model preserved all 12 decoded strings and measured 88.38 versus 67.24 tokens/s with the adapter attached. There were only three timed batches per setting. The merged weights were used in memory and the original base stayed unchanged.

All times cover warmed generation with CUDA synchronisation. Token counts include the first stop token and exclude padding. Throughput uses total generated tokens divided by summed batch time. Peak allocated memory excludes the CUDA context, cached but unused blocks, other processes and temporary model-loading peaks. The measured peak is not a minimum VRAM specification. Cold loading, text processing, application overhead and downstream tool latency require separate accounting.

## Limits and next experiment

There are eight test wording families, one seed and no human-authored evaluation sample independent of the generator. The task always has exactly one supported answer and no permission decisions. It excludes ambiguous intent, noisy identifiers, language switching, unsupported requests, orchestration and execution. A perfect score here is compatible with poor performance on those cases.

For a follow-up, collect independent requests before adapting again. Include a reject option, near-miss tool names and out-of-range values. Freeze new families before tuning, repeat across seeds, randomise benchmark order and run on an idle GPU. Treat the existing test cases as historical evidence once their failures have been inspected.
