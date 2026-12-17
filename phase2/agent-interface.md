# Specialised router for the companion engine

[agent.py](agent.py) loads one model at a time. [bridge.py](bridge.py) implements the companion provider's asynchronous generate method inside the existing Agentic AI Orchestration & Evaluation Engine environment. Separate interpreters keep the lab's ML dependencies independent of the engine's LangGraph, Pydantic and SQLite dependencies. The bridge imports the actual companion package from its repository root. The code does not modify that checkout. Each [trace file](evidence/agent/) records the source and fixture SHA-256 values used.

## Contract

The parent sends a JSON string containing the task over local stdin. The bridge opens an in-memory SQLite checkpointer, runs a fresh LangGraph session and emits a JSON object with request and token cap. The parent sends action, prompt token count and generated token count. For example, a valid action is

~~~json
{"tool":"search","args":{"sku":"P10","field":"hub"}}
~~~

The router accepts exactly one search, math, date or compare call from the old schema. Tool names, argument keys and types are checked before dispatch. Invalid generations return a null action and fail closed. The engine wraps a valid action in its Act schema and performs its own permission checks, validation and execution. A deterministic final provider response copies returned evidence values and citations. The last bridge message contains the engine result. No gold call, expected value or scoring metadata is passed to the model.

Use the single-action architecture with one call, no retries, memory or planning, 80 output tokens, a 60-second attempt budget and a 90-second turn budget. Inputs are the 16 [separate tasks](evidence/cases/agent.json). This deliberately tests one-hop routing. The extended benchmark's no-tool decisions and workflow plans are not sent to this restricted executor. The engine uses the same fixture catalog and files for every variant.

## Measurement

- Original, LoRA and QLoRA get the literal historical prompt. Guided and few-shot prompts also describe the expanded protocol. The revised adapter gets its basic training prompt. Every router has the same four executable signatures and validation gate. The most direct adapter-only comparison here is against original.
- The engine timer covers graph work, local transport, tokenisation, decoding, execution and finalisation. It excludes initial model loading and graph startup. Peak CUDA allocation covers the inference process. Invalid routes can end early. Historical contention during agent collection was not controlled as tightly as for the later microbenchmark.
- Completion requires success, the exact expected multiset of values, matching cited fixture evidence and no engine error. The [result table](agent-results.md) distinguishes tool, arguments, whole-call and end-to-end scores. [Sensitivity results](sensitivity.md#agent) remove the single overlapping target. The graph supplies execution and grounding, so the scores cannot establish general reasoning or autonomous planning skill.

For a deployment experiment, independently assess how the caller should handle missing information, retries and unsupported tools. A dedicated abstention contract would be needed before using this bridge outside these controlled tasks.
