# Reproduce Phase 2 on Windows

Use PowerShell at the extracted repository root. Start with [installation](../docs/reproduce.md#1-install-pinned-packages) in Python 3.12 and the [measured package set](../requirements.lock). The recorded machine had a 6 GiB RTX 4050 Laptop GPU, 32 GB RAM and CUDA 12.6 PyTorch. The complete replay requires NVIDIA CUDA, BF16, working bitsandbytes kernels, nvidia-smi, curl and free space for both models, packages and checkpoints.

## Verify the portable evidence

Use a clean shell with no LAB or PHASE2 overrides. This path needs no model weights, GPU inference, training or companion checkout.

~~~powershell
$py = ".\.venv\Scripts\python.exe"
& $py -m pip check
& $py -m pytest -q
& $py -m phase2.assets
& $py -m phase2.freeze
& $py -m phase2.report
~~~

The assets command fetches two pinned public BFCL files using curl and checks SHA-256. For offline use put the verified files in `runs/phase2` under `BFCL_v3_multiple.json` and `possible_answer_BFCL_v3_multiple.json`. The [manifest](evidence/design.json) and [supplement](evidence/alternatives.json) are checked against regenerated data. The report command re-scores the saved responses, verifies the comparisons and rebuilds the tables, statistics and chart in place. The raw model generations remain unchanged. The [original report command](../docs/reproduce.md#2-preserve-the-reference-run) works separately.

## Replay inference and training

Use a separate copy of the project and a unique run name. For a new machine, follow [steps 2–5 of the original guide](../docs/reproduce.md#2-preserve-the-reference-run) with the original config. Keep the LAB environment variables in that shell. This prepares the 320 rows, validates the environment, runs the historical validation baseline and creates the two original adapters. Skip the old final test. For the original machine with those artifacts already present, use a fresh shell without LAB overrides and run the two adapter checks below.

~~~powershell
$py = ".\.venv\Scripts\python.exe"
& $py -m lab.evaluate load --adapter lora
& $py -m lab.evaluate load --adapter qlora
$env:PHASE2_RUN = "replay-" + (Get-Date -Format yyyyMMdd-HHmmss)
& $py -m phase2.assets --large
& $py -m phase2.audit
& $py -m phase2.freeze
& $py -m phase2.run dev
& $py -m phase2.train
& $py -m phase2.run final
~~~

Check each command succeeds before proceeding. The audit reads the original splits and writes to the replay path. The frozen design is shared. Development evaluates the basic, guided and eight-example prompts plus existing adapters. Training applies the [development gate](protocol.md) and saves checkpoints, adapter exports, TensorBoard and the selected configuration. The final command reloads the selected adapters, runs the matched prompts and performs the larger-model comparison. Treat all final outcomes as a replication. Do not select a new model on these cases.

The [original manifest](../configs/model.sha256.json) and [download code](assets.py) pin both Apache-2.0 Qwen instruction models. The base is [0.5B](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/tree/7ae557604adf67be50417f59c2c2f167def9a775) in `model/`. The additional [1.5B](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct/tree/989aa7980e4cf806f80c7fef2b1adb7bc71aa306) goes in `runs/phase2/1.5B/` and uses the same tokenizer. The two weight files total about 4.1 GB. The large model is only needed for full final generation. The [data card](data-card.md) identifies the public dataset revision and scoring differences.

## Measure the agent and inference costs

The live agent experiment also requires the separate companion repository. The default is the sibling folder `../agentic-ai-evaluation-engine` with its own Python 3.12 virtual environment. If needed, follow the companion setup using its `requirements-phase2.lock` and editable installation. Set `AGENT_ROOT` and `AGENT_PYTHON` to override the checkout and interpreter. Compare the companion package and fixture hashes with the [recorded engine](evidence/agent/original.json). This local provider needs no Ollama server or hosted API.

~~~powershell
& $py -m phase2.agent
& $py -m phase2.inference
& $py -m phase2.diagnose
& $py -m phase2.report
& $py -m phase2.verify_local
~~~

Run one GPU workload at a time. The profiler is separate from timed runs. The agent command, both stages of `phase2.run` and the inference command support `--resume` for the same interrupted run. Replay files go under `runs/phase2/replays/<PHASE2_RUN>/`, with JSON and the chart under `evidence/`. Full report regeneration for a new run requires all comparison, timing and agent records. The original evidence remains available in a clean shell. For TensorBoard use

~~~powershell
.\.venv\Scripts\tensorboard --logdir "runs/phase2/replays/$env:PHASE2_RUN" --host 127.0.0.1
~~~

To inspect the original local machine, open a new shell and run `python -m lab.verify_run` and `python -m phase2.verify_local` using the lab environment. The latter checks adapter tensors, export hashes, checkpoints, TensorBoard losses and the local preservation manifest when present. GPU clocks, competing processes, kernels and numerical differences can change timings or even greedy decisions. Treat saved results as observations on this setup.

## Archive boundaries

The updated source archive contains the lab, both sets of reports, portable predictions, configurations, training histories, generated synthetic Phase 2 cases, engine traces and benchmark samples. Excluded are the virtual environments, Git history, the entire runs directory including adapters, optimiser states, event files, checkpoints, both base models, original generated JSONL splits, downloaded BFCL files and the companion project. Original splits regenerate from seed 207. Recreate adapters by training locally. The original portable ZIP and all local training artifacts remain separate.
