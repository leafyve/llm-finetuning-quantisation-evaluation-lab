# Phase 3 · Generating and executing ordered tool calls

**The primary 0.5B LoRA adapter solved 23/48 fresh two-step requests. The development-selected prompt solved 9/48.** A second training seed solved 34/48. The larger 1.5B model solved 30/48 with the same examples as the prompt baseline. The companion engine reproduced the expected ordered calls and evidence for each of these successes.

[Findings and diagnosis](findings.md) · [All measurements](results.md) · [Data card](data-card.md) · [Frozen protocol](protocol.md) · [Reproduction](reproduce.md) · [Previous lab](../README.md)

![Two-step exact calls by workflow group and paired changes from prompting](evidence/comparison.png)

## What changed

The original single-call instruction conflicted with the requirement to produce an ordered list. Removing the conflict alone yielded 0/48. The new [prompts and training examples](data.py) teach when to return a list, how to keep arguments separate, and how to identify an earlier numerical result. The lab trained two independent LoRA adapters on the frozen Qwen2.5-0.5B-Instruct base. Both have their own checkpoints, event logs and exports. The original source and experiments remain in place.

One example from the saved [primary predictions](evidence/final/planner-207.json) asks for P10 stock and the total if 41 more units arrived.

~~~json
{"calls":[{"tool":"search","args":{"sku":"P10","field":"stock"}},{"tool":"math","args":{"op":"add","a":"$1","b":41}}]}
~~~

The [execution trace](evidence/execution/planner-207.json) shows that the first call returned 9. The executor bound that to the second call and obtained 50. It validates all steps first, restricts dispatch to four read-only tools and checks resolved types and ranges again. The model never sees the expected plan or the fixture's answer. This is open-loop plan generation followed by deterministic execution. The model cannot replan after observing a tool result.

## Which configuration to use

- For the two previously failing patterns, the 1.5B prompt is a useful starting point if memory permits. It solved 12/16 there and 8/8 single-action controls. It used about 3,519 MiB of peak allocated GPU memory during final generation.
- The smaller adapters used about 1,042 MiB with the plain plan prompt. Seed and prompt sensitivity make a blanket recommendation premature. The supplementary seed 901 run with examples solved 14/16 on the previously failing patterns but 0/8 single actions. The primary adapter with the plain plan prompt solved 5/16 and 6/8 respectively.
- Keep the validator and independent execution checks. An automatically generated plan is a proposal. Three-step generalisation remains weak, and none of these measurements establishes safety for side effects or quality on production requests.

## Reading the records

The [development decision](evidence/choice.json) selected the baseline before final scoring. The [supplement](supplement.md) adds controls chosen after development errors were observed. They use the same untouched final requests. The [historical diagnostic](evidence/diagnosis.json) and [prefix intervention](evidence/probe/) use retired inputs and are excluded from all fresh estimates.

The [training histories](evidence/planner-207.json) and [second seed](evidence/planner-901.json) include settings, interval losses, validation generations and hashes. [Predictions](evidence/final/), [execution traces](evidence/execution/) and [paired statistics](evidence/statistics.json) support the results. New model exports and events stay under `runs/phase3/reference/`. Previous weights and ZIP files are separate.

![Training intervals and epoch-end validation losses for both new adapters](evidence/loss.png)
