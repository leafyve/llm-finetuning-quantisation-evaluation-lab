# Reproducing the plan study

Start at the lab root in PowerShell with the [original pinned Python setup](../docs/reproduce.md#1-install-pinned-packages). The [measured environment](evidence/environment.json) includes the GPU, driver, dependency versions, kernel checks and the Apache-2.0 base model revision. The original models, tokenisers and libraries were already present locally. No external model service or paid compute is required.

## Report verification without model weights

Use a clean shell without lab or phase environment overrides. Install dependencies first. The archived public benchmark itself is excluded. Its two pinned files are required to reproduce historical overlap checks. The assets command verifies local copies if already present.

~~~powershell
$py = ".\.venv\Scripts\python.exe"
& $py -m pip check
& $py -m phase2.assets
& $py -m phase3.freeze
& $py -m phase3.report
& $py -m pytest -q
~~~

Freeze verifies the registered protocol, prompts, case files, split identities and overlap checks. The report re-scores predictions, checks engine identities and trace alignment, reconstructs bindings, checks selection and writes derived tables, intervals and plots. No live engines or GPUs are needed to inspect the saved comparison. [Raw diagnosis](evidence/diagnosis.json) records the original Phase 2 file hashes. Repeating that tokenisation check requires the local tokenizer.

## Isolated GPU replay

Use the same pinned 0.5B base and 1.5B comparison model as [Phase 2](../phase2/reproduce.md). The earlier selected adapter is needed for the previous-model comparison and the retired-case diagnostic only. It is the two-epoch Phase 2 run named sft-long. The reference machine already has it. In a new checkout, follow the Phase 2 replay through training first. Keep its PHASE2_RUN variable in the same shell so the loader reads that run's adapter and hash. Without the original weights a replay can differ numerically.

For a new Phase 3 run choose a fresh PHASE3_RUN name. The word reference is reserved for the supplied evidence. The following commands isolate preflight output as well as weights and measurements.

~~~powershell
$py = ".\.venv\Scripts\python.exe"
$env:PHASE3_RUN = "replay-" + (Get-Date -Format yyyyMMdd-HHmmss)
$env:LAB_RESULTS = "runs/phase3/$env:PHASE3_RUN/preflight"
nvidia-smi
& $py -m lab.preflight --fetch
& $py -m phase2.assets --large
& $py -m phase3.diagnose
& $py -m phase3.freeze
& $py -m phase3.run dev
& $py -m phase3.train
& $py -m phase3.extra lock
& $py -m phase3.run final
& $py -m phase3.extra
~~~

Check exit codes between stages. The two adapter runs start from the frozen base. Only training and development rows enter fitting. The registered gate skips training if a standalone prompt already meets both targets. The recorded run failed that gate. The supplemental commands, weight verification and historical probe require the fitted adapters and should be omitted on a replay that skips training. The final stage also requires the 1.5B files and Phase 2 adapter. Model generation resumes from complete outputs. An interrupted fit needs a new run name. Do not change configurations against this final set.

### Replay tooling and diagnostics

The [read-only replay](execute.py) needs the sibling agentic-ai-evaluation-engine repository with its separate Python environment, as described in the [companion setup](../phase2/reproduce.md#measure-the-agent-and-inference-costs). AGENT_ROOT and AGENT_PYTHON override the defaults. Engine tools and fixtures are fingerprinted in each trace. The response generator runs independently. Only parsed proposals are passed to the tool worker. No plan is repaired or retried. A separate process runs the oracle. The diagnostic command uses the retired Phase 2 inputs and explicitly supplies two different prefixes in addition to free decoding.

~~~powershell
& $py -m phase3.execute
& $py -m phase3.probe
& $py -m phase3.report
& $py -m phase3.verify_local
~~~

The reports for an isolated replay are saved under `runs/phase3/<PHASE3_RUN>/`. Reopen a clean shell for the reference run. The local verifier checks event losses, trainable counts, all six new checkpoints, exports and the supplemental checkpoint identities. Where available it also checks the 496 original source, data, model, log, report and archive files captured in the local before manifest.

### Inspect a proposed plan

The CLI emits the raw generation and a structural check only. The example requests a dependency. The model may produce an incorrect plan. This CLI does not execute the proposal.

~~~powershell
& $py -m phase3.predict "Check P20 stock and add 27 to that quantity." --model planner-207
& $py -m phase3.predict "Check P20 stock and add 27 to that quantity." --model base --prompt examples
~~~

Use `planner-901` for the second seed. To inspect TensorBoard events for the reference training run use `.\.venv\Scripts\tensorboard --logdir runs/phase3/reference --host 127.0.0.1`. Treat local latency, GPU allocation and repeatability as hardware dependent.

## What is portable

The Phase 3 archive includes earlier source, evidence and documentation along with the new phase3 directory, tests and synthetic partitions. It excludes Git history, virtual environments, both base models, adapter weights, checkpoints, raw TensorBoard events, the generated original JSONL data, public benchmark downloads, local logs, the companion repository and previous ZIP files. Those remain local. Both seed histories, generation texts, scores and tool traces are included. The Phase 3 entry point is [README.md](README.md) in this folder.
