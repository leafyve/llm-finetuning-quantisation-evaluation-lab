# Synthetic data card

The lab generates 320 English requests locally with Python's seeded pseudorandom generator. The four tool names and argument layouts mirror a subset of the companion Agentic AI project's read-only contracts. No companion benchmark rows, model completions, external datasets or customer records are used. The answers are the parameters used to render each request. They are calls, never execution results.

| Tool | Ground truth | Example request |
| --- | --- | --- |
| search | sku is P plus two digits, field is price, stock or hub | Look up the stock for P07. |
| math | op is add, subtract, multiply or divide, a and b are positive integers up to 999 | Compute 20 / 4. |
| date | start is a valid ISO calendar date, days is an integer from 1 to 365 | Add 8 days to 2026-01-06. |
| compare | left and right are different uppercase ASCII letters | Contrast files A and B. |

Examples illustrate the grammar. The generator samples a narrower range than the validator. In particular a is 10–99, b is 2–39, offsets are 1–90 and start dates are sampled from 1,800 consecutive days beginning in 2024. Comparison and arithmetic preserve order even for symmetric operations. Gold for the second illustration is `{"tool":"math","args":{"op":"divide","a":20,"b":4}}`. These schemas deliberately support fewer values than a general agent. Tool names and fields must match exactly. No function is executed.

## Split design

Ten authored sentence frames per tool produce eight cases each. Within each tool the first six frames train, two validate and the last two test. The 192/64/64 rows have 48/16/16 instances of each tool. Shuffling happens within splits. SKUs, starts, first operands and ordered letter pairs are sampled without replacement per tool. Other individual slots can repeat. Every math operation appears twice per frame. Four-shot prompting takes the first training row for each tool in the fixed tool order.

The generator normalises whitespace, checks IDs, tool consistency, argument types and allowed values, removes matching duplicates within a split and rejects conflicts. Cross-split audits reject identical queries, targets or masked frames. All cross-split request pairs and masked frame pairs are checked for Jaccard similarity of lowercase alphanumeric word sets at or above 0.80. This is a lexical screen, not a semantic guarantee. Repeated patterns within a split are intentional. See [the audit](../results/dataset.json) for class counts, maximum similarities, token lengths and file fingerprints.

Training uses the pinned tokenizer's native chat template. The generation prefix is compared token by token with the complete conversation. Prompt tokens and padding receive label -100. The assistant JSON and template terminator are supervised. Overlength sequences fail preparation instead of silently cutting an answer. The test partition receives only construction and integrity checks until the final evaluation.

## Sources and limits

The [generator](../lab/data.py) is the source of the synthetic corpus. No third-party dataset terms apply. The author has not specified a separate redistribution licence for the new corpus or code. Model weights and tokenizer come from [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/tree/7ae557604adf67be50417f59c2c2f167def9a775) under the [Apache 2.0 licence](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/blob/7ae557604adf67be50417f59c2c2f167def9a775/LICENSE). Preflight retains the upstream licence beside the local weights. The repository excludes model weights.

There are only eight independent test wording families, all hand-authored by the same generator designer. There is no human annotation study, out-of-scope intent, abstention, typo robustness, multilingual data, multi-call plan or execution check. No claim is made about contamination in the original model's pretraining corpus. New evaluations should collect independent utterances and freeze a new test set before tuning further.
