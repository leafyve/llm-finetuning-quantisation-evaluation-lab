# Reproduce on a single NVIDIA GPU

Run commands in PowerShell at the repository root. The measured profile is Windows 11, Python 3.12.10, CUDA 12.6 PyTorch and an RTX 4050 Laptop GPU. Plan on several GB of space for the environment, package cache, 988 MB weights and checkpoints. Close competing GPU jobs if you control them. BF16 CUDA and working bitsandbytes kernels are required for the complete suite. No cloud account, API key, hosted inference or paid resources are needed.

## 1. Install pinned packages

For a fresh checkout, start here. If the local virtual environment already exists, start with the pip check.

~~~powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python -m pip install --upgrade pip
.\.venv\Scripts\python -m pip install torch==2.8.0+cu126 --index-url https://download.pytorch.org/whl/cu126
.\.venv\Scripts\python -m pip install -r requirements.lock
.\.venv\Scripts\python -m pip check
~~~

The [lock file](../requirements.lock) records the complete measured Windows package set. The shorter [requirements.in](../requirements.in) lists directly selected packages. The GPU build of torch is pinned explicitly. See [PyTorch builds](https://pytorch.org/get-started/previous-versions/) and [bitsandbytes support](https://huggingface.co/docs/bitsandbytes/installation). The unit tests can run without a GPU once the packages are installed.

## 2. Preserve the reference run

With no environment overrides, the analysis command below reads the supplied reference results and rewrites only derived reports. The adapter demonstration in step 6 also works with the existing local runs folder. Fresh checkouts need to train the adapters first.

~~~powershell
.\.venv\Scripts\python -m pytest -q
.\.venv\Scripts\python -m lab.report
~~~

Before running a new experiment, set unique output locations in the same shell. Keep these variables set until you finish. Existing validation and test predictions are protected against accidental replacement.

~~~powershell
$experiment = Get-Date -Format yyyyMMdd-HHmmss
$env:LAB_RUNS = "runs/$experiment"
$env:LAB_RESULTS = "$env:LAB_RUNS/results"
$env:LAB_DATA = "$env:LAB_RUNS/data"
~~~

Edit a copy of [experiment.json](../configs/experiment.json) and set `$env:LAB_CONFIG` to its path to change hyperparameters. The default seed controls both dataset and training randomness. Changing it creates a new experiment. The model identity and revision are pinned independently of tunable settings.

## 3. Verify model, hardware and dependencies, then prepare the data

~~~powershell
nvidia-smi
.\.venv\Scripts\python -m lab.preflight --fetch
.\.venv\Scripts\python -m lab.data
~~~

Preflight downloads only missing files from the public pinned revision and checks hashes for all eight files. Omit `--fetch` for an offline check. It runs pip check, imports the training stack, tests finite int8 and NF4 matrix outputs and saves hardware, model configuration and versions. The model loader uses local files and Transformers' native Qwen implementation. Preparation generates UTF-8 JSONL, validates annotations, tests split separation, checks training and validation token lengths and writes the split hashes.

## 4. Evaluate the original model before training

~~~powershell
.\.venv\Scripts\python -m lab.evaluate baseline
.\.venv\Scripts\python -m lab.report baseline
~~~

Both validation prompts must complete before training. See [the protocol](protocol.md). To compare configurations during development, use fresh validation runs and keep final test evaluation separate.

## 5. Train both adapters

~~~powershell
.\.venv\Scripts\python -m lab.train lora
.\.venv\Scripts\python -m lab.train qlora
.\.venv\Scripts\python -m lab.report curves
~~~

Each training command saves a final adapter, TensorBoard event stream and up to three epoch checkpoints, including optimiser and scheduler state. Hugging Face Datasets holds pre-tokenised cases. TRL configures supervised training, the completion mask and PEFT preparation. Transformers Trainer computes the causal loss over the supervised suffix. Accelerate handles device placement and mixed precision within Trainer. Local logs also survive as JSON history in the results directory.

Optional TensorBoard inspection in a second terminal, using the same run directory, can be started with the following command. For the original local runs, replace `$env:LAB_RUNS` with `runs`.

~~~powershell
.\.venv\Scripts\tensorboard --logdir $env:LAB_RUNS --host 127.0.0.1
~~~

## 6. Reload an adapter or merge it in memory

~~~powershell
.\.venv\Scripts\python -m lab.evaluate load --adapter lora
.\.venv\Scripts\python -m lab.evaluate load --adapter qlora
.\.venv\Scripts\python -m lab.evaluate load --adapter merged
~~~

These are local smoke checks on a fixed arithmetic request. The command prints raw generation and elapsed seconds without executing the call. Merging uses a fresh BF16 base and the BF16 LoRA adapter. The NF4 adapter reloads on its matching quantised base.

## 7. Run the final comparison and validation benchmark

~~~powershell
.\.venv\Scripts\python -m lab.evaluate final
.\.venv\Scripts\python -m lab.benchmark
.\.venv\Scripts\python -m lab.report
.\.venv\Scripts\python -m lab.verify_run
~~~

The final command in the evaluation module checks both adapter fingerprints and training settings before opening test rows. Six systems generate calls in the same order. Benchmarking uses separate validation requests. The report command regenerates reference cases, checks scores and rates against raw predictions and batch durations, and writes tables and a PNG. Do not use the test set to tune another model.

The optional local verification command requires the weights and run directories. It checks the eight model files, all split hashes, adapter tensor counts, TensorBoard loss events, saved checkpoint histories and the final export against the last checkpoint. It does not generate any new predictions.

To return to the reference folders, open a new terminal or clear the lab variables in the current shell.

~~~powershell
Remove-Item Env:LAB_RUNS,Env:LAB_RESULTS,Env:LAB_DATA,Env:LAB_CONFIG -ErrorAction SilentlyContinue
~~~

## What can vary

Weights, tokenizer, chat format, split construction, hyperparameters, generation settings and package versions are recorded. A fixed seed does not guarantee bitwise replay across drivers or hardware. CUDA kernel choice, quantisation round-off, power management, other applications and file cache state can affect timing or greedy token choices. Local runs and weights are ignored by Git. The source and portable JSON evidence are sufficient to recompute the reports without model files.
