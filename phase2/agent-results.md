# Agent routing

The 16 requests come from four wording families. One shares a target with revised training. See [the 15-case check](sensitivity.md#agent). Completion checks actual evidence values and a cited, grounded successful answer. Timing covers a full single-action LangGraph turn including the router bridge. Read the [turn traces](evidence/agent/).

| System | Tool | Args | Exact | Completed | Median ms | Peak MiB |
| --- | --- | --- | --- | --- | --- | --- |
| few | 12 | 11 | 11 | 11 | 1032.3 | 1008.1 |
| guided | 12 | 9 | 9 | 9 | 1178.7 | 965.3 |
| lora | 16 | 16 | 16 | 16 | 1991.8 | 959.2 |
| original | 4 | 6 | 2 | 2 | 1118.0 | 957.1 |
| qlora | 16 | 16 | 16 | 16 | 1912.2 | 459.6 |
| sft-long | 15 | 14 | 14 | 14 | 1155.3 | 963.4 |
