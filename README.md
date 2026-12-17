# LLM Fine-Tuning & Quantisation Lab

[![Offline verification](https://github.com/leafyve/llm-finetuning-quantisation-evaluation-lab/actions/workflows/ci.yml/badge.svg)](https://github.com/leafyve/llm-finetuning-quantisation-evaluation-lab/actions/workflows/ci.yml)

Can a small language model learn to issue ordered function calls and pass the output of one tool to the next? This lab compares prompting, supervised fine-tuning and quantised inference using Qwen2.5-0.5B-Instruct and an executable tool environment.

**The primary LoRA adapter solved 23 of 48 fresh two-step requests, up from 9 with the improved few-shot prompt.** A second training seed solved 34. The seed difference makes a single score a poor estimate of repeat performance.

| [Phase 3 system](phase3/results.md) | Exact two-step plans | Executed correctly | Three-step stress |
|---|---:|---:|---:|
| Development-selected eight-shot prompt | 9/48 | 9/48 | 1/8 |
| LoRA · seed 207, primary | **23/48** | **23/48** | 0/8 |
| LoRA · seed 901, repeat | 34/48 | 34/48 | 1/8 |

[Training curves](phase3/evidence/loss.png) · [Frozen design](phase3/evidence/design.json) · [Execution traces](phase3/evidence/execution) · [Error analysis](phase3/findings.md)

## How the study works

```mermaid
flowchart LR
    D[Typed task generator] --> A[Leakage audit and split lock]
    A --> B[Prompt baselines]
    A --> S[Supervised fine-tuning]
    S --> L[LoRA or QLoRA]
    L --> I[Inference and GPU profiling]
    B --> I
    I --> J[JSON and argument checks]
    J --> E[Bind references and execute tools]
    E --> R[Paired scoring and failure analysis]
```

The Python implementation uses PyTorch, Hugging Face Transformers and Datasets, TRL, PEFT, Accelerate and bitsandbytes. The [trainer](lab/train.py) isolates completion loss. The [execution bridge](phase3/execute.py) checks ordered calls against actual tool results. A valid JSON object can still omit a step, supply the wrong argument type or reference the wrong result.

### Three experiments, three scopes

1. **[Original four-tool study](results/comparison.md).** LoRA and QLoRA both reached 100% exact calls on 64 narrowly generated requests. The [leakage audit](phase2/data-card.md) found that training covered every semantic structure despite distinct wording. That test is retired.
2. **[Generalisation](phase2/comparison.md).** [Nine additional SFT runs](phase2/study.md) varied training choices and included a repeat seed and corrupted labels. Eleven configurations produced 1,056 predictions across 64 synthetic requests, 24 adapted BFCL cases and eight alternatives. The few-shot baseline solved 36/64 synthetic requests. Revised LoRA solved 28/64 with simple instructions and 34/64 with matched examples. All configurations missed the eight withheld two-step plans. The adapted BFCL slice uses local scoring and has no official leaderboard standing.
3. **[Multi-step learning](phase3/protocol.md).** The new [192 training requests](phase3/evidence/train.json) mix paired and single calls. The separately authored [final panel](phase3/data-card.md) includes 48 held-out two-step requests, eight singles and eight three-step probes. Ordered schema, typed arguments, references and execution evidence are checked independently. Shared templates and tool pairs make outcomes correlated. The [paired uncertainty analysis](phase3/results.md) groups calls by ordered tool pair and checks sensitivity to wording families.

![Phase 3 comparison of tool-calling systems](phase3/evidence/comparison.png)

### Training precision and inference costs

**QLoRA** trains low-rank adapters over a frozen quantised base. **Quantised inference** changes the precision of the weights used for generation and can be measured without an adapter. Across [168 timed batches](phase2/evidence/speed) in seven configurations, the following matched measurements use the unadapted model.

| [Inference format](phase2/speed.md) | Peak allocated GPU memory | Generated tokens/s |
|---|---:|---:|
| BF16 | 985.54 MiB | 136.76 |
| NF4 | 481.40 MiB | 45.52 |

NF4 reduced peak allocation and throughput on this laptop GPU. Allocated memory excludes unused reserved memory. Batch shape, kernels, hardware and load affect the comparison.

## Failure analysis and next steps

[Seed 207](phase3/findings.md) sometimes produced only the last call with a literal value in place of a dependency. Its development loss rose after the first epoch. An [earlier checkpoint](phase3/supplement.md) scored better in a retrospective comparison. The primary result remains the preselected final checkpoint. Both seeds struggled with three steps. The new ordered tool pairs involved independent operations, leaving transfer to unseen dependencies unresolved. A follow-up should add held-out dataflow patterns, more training seeds and a stopping rule locked before evaluation.

## Quick start

Use Python 3.12 in an activated virtual environment at the repository root. CPU tests construct a tiny random model, exercise scoring and check saved evidence. No GPU, credentials, downloaded weights or other checkout is required.

```sh
python -m pip install torch==2.8.0+cpu --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-ci.txt
python -m pip check
python -m pytest -q
python -m ruff check .
python -m ruff format --check .
```

Run `python -m pytest -q tests/test_phase3.py` to focus on ordered calls and dependency binding. CI runs all 68 offline tests. Live training, external downloads, companion inference and checkpoint checks require separate setup.

### Reproduce the evidence

To re-score the final study in a disposable checkout, fetch the pinned BFCL files for the overlap audit and regenerate the derived tables and figures. These steps require no training.

```sh
python -m phase2.assets
python -m phase3.freeze
python -m phase3.report
```

For model runs use a separate CUDA environment and follow the [original setup](docs/reproduce.md), [Phase 2 instructions](phase2/reproduce.md) and [Phase 3 runbook](phase3/reproduce.md). These cover weight retrieval, adapter training, local checkpoint verification and isolated run names. Model binaries, checkpoints, TensorBoard events and raw external data stay local. For live tool execution, set `AGENT_ROOT` and `AGENT_PYTHON` in your shell as needed. See the [example](.env.example) and [bridge contract](phase2/agent-interface.md).

## Repository guide and rights

| Path | Contents |
|---|---|
| [lab](lab) · [configs](configs) · [results](results) | Base model, original training, manifests, test outputs and GPU benchmarks |
| [phase2](phase2) | Dataset audits, generalisation trials, profiling and agent routing |
| [phase3](phase3) | Plan generation, SFT, executable evaluation and statistical analysis |
| [tests](tests) · [docs](docs) | Offline checks, methods and reproduction guides |

The [synthetic data](docs/dataset.md) and original code have no separate licence grant. The [Qwen2.5-0.5B model](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) and [Berkeley BFCL dataset](https://huggingface.co/datasets/gorilla-llm/Berkeley-Function-Calling-Leaderboard) declare Apache 2.0. See the [data card](phase2/data-card.md) for revisions, selection and scoring.

## Related projects

The [agent engine](https://github.com/leafyve/agentic-ai-evaluation-engine) runs the specialised selectors and checks tool evidence. The [RAG project](https://github.com/leafyve/advanced-rag-evaluation) evaluates retrieval and citation verification for evidence-based answers.
