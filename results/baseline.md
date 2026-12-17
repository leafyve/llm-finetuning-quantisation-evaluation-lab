# Pre-training validation baseline

Same 64 ordered requests for each system. Every percentage uses all requests except the conditional argument column. Capped counts outputs without a stop token.

| Model | Exact | Valid | Tool | Args | Args given tool | Capped |
| --- | --- | --- | --- | --- | --- | --- |
| BF16 base | 29.69% | 31.25% | 31.25% | 35.94% | 95.00% | 1 |
| BF16 four-shot | 79.69% | 81.25% | 82.81% | 79.69% | 96.23% | 2 |

## Generation costs

| Model | Batch | Input tok/row | Output tok | Median batch ms | Tok/s | Rows/s | Peak MiB | Load s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| BF16 base | 8 | 113.9 | 1332 | 4314.5 | 34.93 | 1.68 | 997.5 | 2.5 |
| BF16 four-shot | 8 | 277.9 | 1436 | 5931.1 | 24.55 | 1.09 | 1060.7 | 3.13 |

Median latency is for a whole batch. Output tokens and rates exclude padding. Peak is allocated CUDA memory, including resident model weights. Load time is separate.

## Exact calls by tool

| Model | search | math | date | compare |
| --- | --- | --- | --- | --- |
| BF16 base | 0/16 | 3/16 | 16/16 | 0/16 |
| BF16 four-shot | 16/16 | 16/16 | 16/16 | 3/16 |

## Paired exact-call changes

| Candidate | Reference | Gained | Lost | Tied |
| --- | --- | --- | --- | --- |
| BF16 four-shot | BF16 base | 32 | 0 | 32 |

## Error analysis

Errors are grouped by the first failed criterion. A wrong tool can itself make an output invalid. Each group includes its first observed failure.

### BF16 base

Wrong or missing tool (44)

~~~json
{
  "id": "math-6-0",
  "query": "Apply operation add to the pair (50, 33).",
  "gold": {
    "tool": "math",
    "args": {
      "op": "add",
      "a": 50,
      "b": 33
    }
  },
  "output": "{\"tool\":\"add\",\"args\":{\"a\":50,\"b\":33}}"
}
~~~

Wrong argument values (1)

~~~json
{
  "id": "math-7-7",
  "query": "I want the result of 39 / 32.",
  "gold": {
    "tool": "math",
    "args": {
      "op": "divide",
      "a": 39,
      "b": 32
    }
  },
  "output": "{\"tool\":\"math\",\"args\":{\"op\":\"divide\",\"a\":32,\"b\":39}}"
}
~~~

### BF16 four-shot

Wrong or missing tool (11)

~~~json
{
  "id": "compare-7-6",
  "query": "Put M beside K and list discrepancies.",
  "gold": {
    "tool": "compare",
    "args": {
      "left": "M",
      "right": "K"
    }
  },
  "output": "{\"tool\":\"search\",\"args\":{\"sku\":\"M\",\"field\":\"discrepancy\"}}"
}
~~~

Schema violation (2)

~~~json
{
  "id": "compare-7-7",
  "query": "Put I beside A and list discrepancies.",
  "gold": {
    "tool": "compare",
    "args": {
      "left": "I",
      "right": "A"
    }
  },
  "output": "{\"tool\":\"compare\",\"args\":{\"left\":\"I\",\"right\":\"A\",\"discrepancy\":\"I is not equal to A\"}}"
}
~~~
