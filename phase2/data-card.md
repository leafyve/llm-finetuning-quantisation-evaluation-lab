# Data, leakage and limits

## Audit of the retired benchmark

Before editing the repository, I ran the original 27 tests and local artifact checks, re-scored the six prediction files against the regenerated test rows and fingerprinted 185 local files. The original dataset, adapters, six checkpoints, historical reports and portable ZIP are retained. The [original comparison](../results/comparison.md) remains historical evidence only.

| Original split | Rows | Frames | Per tool | Within-split duplicate targets | Label discrepancies |
| --- | ---: | ---: | ---: | ---: | ---: |
| Training | 192 | 24 | 48 | 0 | 0 |
| Validation | 64 | 8 | 16 | 0 | 0 |
| Test | 64 | 8 | 16 | 0 | 0 |

[Audit code](audit.py) reconstructs named slots from the original wording, checks operation signs and words, validates types and checks label order. The inverse parser uses the same authored frames, so this checks internal consistency, not external human agreement. Repeated spaces and case are normalised for duplicate detection. No exact request, complete target or frame crossed a split. No cross-split pair reached the 0.80 Jaccard threshold on alphanumeric word sets, including masked frame checks. Maximum train/test similarity was 0.25 for raw requests and 0.30 for masked frames. This lexical test cannot exclude paraphrases.

All four tools and **all nine semantic structures** appeared in every split. Those are three lookup fields, four arithmetic operations, a positive date offset and an ordered comparison. Train and test shared no SKU, first operand or start date, but shared seven distinct second operands, nine day offsets, eleven left letters and twelve right letters. [Full value distributions](evidence/audit.json) include counts, ranges and each split pair. Balanced tools still conceal different frequencies per semantic operation. For example each arithmetic operation appears four times in test versus sixteen date requests.

The chat prefix exposes a signature and user-provided slot values. The assistant answer is masked out of inference inputs and loss excludes the prompt. Four-shot demonstrations came from training. No direct label leakage was detected. A model can nevertheless learn the tiny grammar and copy slots without handling ambiguity, unavailable tools or new workflows. The original 64/64 supports transfer to new templates in that grammar only.

## New partitions

| Partition | Rows | Families | Use |
| --- | ---: | ---: | --- |
| Revised training | 96 | 24 | Eight groups of 12. Positive calls, clarification, abstention and one two-step workflow |
| Development | 24 | 8 | Prompt selection, SFT selection and precision diagnostics |
| Synthetic final | 64 | 16 | Four realisations per frame |
| Public final | 24 | 8 subject groups | Unseen function definitions with distractors |
| Two acceptable tools | 8 | 2 | Either of two different functions is correct |
| Agent | 16 | 4 | Execute one call in the companion runtime |

The [synthetic generator](cases.py) and [rendered rows](evidence/cases/) are authored locally. Each gold response is derived from explicit slots and a decision rule. No third-party examples are used to generate or train these cases. No separate licence has been assigned to the new synthetic data. The training file's generic category field defaults to familiar. Its actual action distribution is 12 each of search, math, date, compare, clarify and ordered pairs, plus 24 none. Development has 12 familiar calls and three each for missing information, chat, unavailable actions and composition. No training, development or historical request is used as a final request. Training labels are the only demonstrations. The new prompt uses eight of these rows.

The [design manifest](evidence/design.json) locks request content, prompt hashes, group assignments, class counts and lexical checks. The [supplement](evidence/alternatives.json) was added separately before final inference because the original four interchangeable-answer requests accepted two fields of the same tool. It accepts two different tools. It is scored separately and the original 64 are unchanged. Neither panel was used to decide which adapter to evaluate.

### Distribution shift

- Sixteen familiar-schema requests use fresh phrasings. These are the closest to the original distribution, although some numeric values are outside its sampling ranges. Four cases reverse subtraction phrasing and four introduce a retracted SKU. Four accept either of two fields. Arithmetic values in the 700s and 2041 dates are outside historical training.
- Twelve require clarification for ambiguous identifiers, impossible dates or missing divisors. Four literal repetition requests require no tool and four database updates are unavailable. These are distinct decisions, with no empty-argument credit in the positive-call argument metric.
- Eight require previously withheld extract or SQL aggregate schemas supplied in the prompt. Eight require ordered two-call plans. Search-to-date dataflow and ordered double lookup are withheld completely, while revised training contains stock-to-add and development contains price-to-multiply. The string `$1` refers to the first output. The lab scores the plan and dependency, without executing that plan.
- The [sensitivity analysis](sensitivity.md) removes any case with a repeated nonempty target. Three synthetic and one supplemental request shared an acceptable call with historical training. One agent request shared a stock lookup with revised training. None shared query text. The 15-case agent subset excludes all such overlaps. Repeated none and clarify decisions are class labels.

### Public benchmark provenance

The [UC Berkeley Gorilla BFCL dataset](https://huggingface.co/datasets/gorilla-llm/Berkeley-Function-Calling-Leaderboard/tree/61fc0608cfd831fcfbbaa676ebdfef0ed963eeda) declares Apache 2.0. [Download code](assets.py) pins the V3 multiple-function file and its possible-answer file by revision and SHA-256. Only the 24 IDs listed in the manifest are evaluated. They are a purposive slice of early multiple-function questions with scalar fields, from eight subject groups. This small selection excludes nested structures, arrays and full multi-turn execution. Subject grouping is approximate and uneven. Public annotations are accepted as given, including alternative spellings and optional values. Some questions could plausibly require additional actions. The reference remains the supplied single call.

[Scoring](score.py) preserves function names and properties, expands alternative ground-truth values, treats an empty-string sentinel as omission, checks required and optional fields, and accepts numeric integers for float parameters. The lab uses its own JSON response protocol and scoring. These are **not official BFCL leaderboard scores**. Public inputs and answers are downloaded into an ignored cache and never enter SFT, selection, examples or the portable archive. Generated model responses and per-ID scores are retained. Possible pretraining exposure is unknown.
