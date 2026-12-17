# Phase 3 data card

These are original, explicitly synthetic, English-language requests annotated from typed slots. No separate licence is assigned to the synthetic collection. It uses the original search, math, date and compare signatures and the existing companion engine's local fixtures. Public BFCL data were used solely for the overlap audit. [Phase 2 provenance](../phase2/data-card.md) covers the pinned Apache-2.0 subset. No benchmark answers or prior test cases enter training or demonstrations.

## Split construction

The [fitting code](data.py) and [held-out generator](heldout.py) author separate frames. The [manifest](evidence/design.json) fingerprints each group, all four baseline prompt renderings and the [protocol](protocol.md). The benchmark was frozen before fitting or scoring new models. All results are now observed. Future model selection requires a fresh set.

| Partition | Rows | Frames | Purpose |
| --- | ---: | ---: | --- |
| [Training](evidence/train.json) | 192 | 24 | 160 two-step plans, including 96 dependent pairs, plus 32 individual calls |
| [Development](evidence/dev.json) | 24 | 6 | Twenty ordered pairs and four single requests for the training gate and prompt selection |
| [Final](evidence/final.json) | 64 | 16 | Forty-eight two-step plans, eight single actions and eight three-step stress cases |

The training pairs are search → math (48), math → date (32), date → search (32), math → math (16), search → compare (16) and compare → math (16). Half of the 192 training rows use a numeric reference. The Phase 3 eight-shot prompt draws seven pairs and one single action from training. The old eight-shot control retains the exact Phase 2 demonstrations. Fresh prompts receive plain request text only. They never receive a row ID, target length, family, reference call or expected answer.

## Final strata

| Group | Ordered tool pairs or controls | Interpretation |
| --- | --- | --- |
| Known, 16 | search → math twice, math → date, date → search | Four new frames for tool pairs represented in training |
| Revisited, 16 | search → date and search → search, two frames each | Fresh requests for patterns intentionally targeted after the Phase 2 failure. Neither pair occurs in Phase 3 training or development |
| Novel, 16 | date → date, math → search, date → math, compare → date | Complete ordered pairs absent from all audited earlier cases and current fitting data |
| Single, 8 | date or subtraction | Detect overproduction of multiple calls |
| Stress, 8 | search → math → date and search → search → math | Extrapolation beyond the trained length, including chained references |

Every final frame has four slot realisations. Among the primary 48 there are 20 dependent and 28 independent plans. **All four novel pairs are independent.** High accuracy on that subset does not establish transfer to novel dataflow. The two repeated-tool groups test distinctions between tool identity, arity and argument binding. The numerical and date ranges differ across partitions. The final product IDs and documents come from a small executable catalogue. The same input values recur across final families. These are correlated examples and should not be treated as 48 independent workflows.

## Leakage and annotation checks

Case IDs, normalised queries, complete gold objects, family separation and label validity are checked at generation. The overlap check uses lowercase alphanumeric token sets with a 0.80 Jaccard threshold. There is no exact, near-duplicate or complete-target overlap across the three new splits or against the 320 original rows, Phase 2 training, development, synthetic, public, supplemental and agent cases. Peak training/final similarity was 0.348. Peak earlier/final similarity was 0.273. Lexical similarity cannot exclude semantic paraphrases. The known and revisited strata deliberately overlap semantically.

A [secondary check](sensitivity.py) removes a primary row if any constituent call is shared with earlier sources. Zero primary rows have such a match in Phase 3 training. One overlaps development and 18 overlap older sources. The remaining 29 systematically underrepresent catalogue lookups. Results on all 48 stay primary.

A single action is a typed tool and argument object. Multiple actions are a calls array in order. A string such as `$1` is a one-based reference to an earlier numeric result, valid only in numeric argument slots. The scorer rejects extra keys, duplicate keys, wrong types, out-of-range literals, unsupported operations, forward references and invalid producers. The runtime also checks actual bound values and stops on failed observations. Single calls can be structurally valid while failing a two-action request. Arity and field-level scores are diagnostic. The primary endpoint requires exact structure, tool order, arguments and references.

The oracle uses the same companion toolbox as each model in a separate invocation. Its successful execution checks feasibility and supplies expected bound calls and evidence. Slot construction and successful execution cannot establish independent human agreement on every natural-language label. No free-form answer generation, retries, tool discovery, planning feedback, production data or write operations are evaluated.
