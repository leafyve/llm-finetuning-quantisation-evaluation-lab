# Held-out comparison

Same 64 ordered requests for each system. Every percentage uses all requests except the conditional argument column. Capped counts outputs without a stop token.

| Model | Exact | Valid | Tool | Args | Args given tool | Capped |
| --- | --- | --- | --- | --- | --- | --- |
| BF16 base | 40.62% | 45.31% | 51.56% | 51.56% | 81.82% | 2 |
| BF16 four-shot | 96.88% | 98.44% | 98.44% | 96.88% | 98.41% | 0 |
| BF16 LoRA | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 0 |
| NF4 QLoRA | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 0 |
| Int8 base | 35.94% | 37.50% | 46.88% | 45.31% | 83.33% | 2 |
| NF4 base | 28.12% | 28.12% | 29.69% | 51.56% | 100.00% | 7 |

## Generation costs

| Model | Batch | Input tok/row | Output tok | Median batch ms | Tok/s | Rows/s | Peak MiB | Load s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| BF16 base | 8 | 116.6 | 1396 | 1311.9 | 119.01 | 5.46 | 1000.5 | 0.65 |
| BF16 four-shot | 8 | 280.6 | 1299 | 1180.3 | 134.36 | 6.62 | 1061.2 | 0.58 |
| BF16 LoRA | 8 | 116.6 | 1306 | 1183.6 | 138.77 | 6.8 | 1001.6 | 2.33 |
| NF4 QLoRA | 8 | 116.6 | 1306 | 2641.0 | 61.21 | 3.0 | 495.4 | 1.03 |
| Int8 base | 8 | 116.6 | 1398 | 5935.5 | 29.89 | 1.37 | 681.7 | 1.06 |
| NF4 base | 8 | 116.6 | 1677 | 3583.8 | 60.27 | 2.3 | 494.0 | 0.88 |

Median latency is for a whole batch. Output tokens and rates exclude padding. Peak is allocated CUDA memory, including resident model weights. Load time is separate.

## Exact calls by tool

| Model | search | math | date | compare |
| --- | --- | --- | --- | --- |
| BF16 base | 0/16 | 7/16 | 15/16 | 4/16 |
| BF16 four-shot | 16/16 | 14/16 | 16/16 | 16/16 |
| BF16 LoRA | 16/16 | 16/16 | 16/16 | 16/16 |
| NF4 QLoRA | 16/16 | 16/16 | 16/16 | 16/16 |
| Int8 base | 1/16 | 4/16 | 14/16 | 4/16 |
| NF4 base | 1/16 | 2/16 | 15/16 | 0/16 |

## Paired exact-call changes

| Candidate | Reference | Gained | Lost | Tied |
| --- | --- | --- | --- | --- |
| BF16 four-shot | BF16 base | 36 | 0 | 28 |
| BF16 LoRA | BF16 base | 38 | 0 | 26 |
| NF4 QLoRA | BF16 base | 38 | 0 | 26 |
| Int8 base | BF16 base | 4 | 7 | 53 |
| NF4 base | BF16 base | 4 | 12 | 48 |
| BF16 LoRA | BF16 four-shot | 2 | 0 | 62 |
| NF4 QLoRA | BF16 four-shot | 2 | 0 | 62 |
| Int8 base | BF16 four-shot | 0 | 39 | 25 |
| NF4 base | BF16 four-shot | 1 | 45 | 18 |

## Error analysis

Errors are grouped by the first failed criterion. A wrong tool can itself make an output invalid. Each group includes its first observed failure.

### BF16 base

Wrong or missing tool (31)

~~~json
{
  "id": "search-9-3",
  "query": "For catalogue entry P59, read out the price column.",
  "gold": {
    "tool": "search",
    "args": {
      "sku": "P59",
      "field": "price"
    }
  },
  "output": "{\"tool\":\"P59\",\"args\":{\"price\":\"integer\"}}"
}
~~~

Schema violation (4)

~~~json
{
  "id": "math-9-4",
  "query": "My calculator reads 59 + 25 = ?",
  "gold": {
    "tool": "math",
    "args": {
      "op": "add",
      "a": 59,
      "b": 25
    }
  },
  "output": "{\"tool\":\"math\",\"args\":{\"op\":\"add\",\"a\":59,\"b\":25},\"field\":\"price\"}"
}
~~~

Wrong argument values (3)

~~~json
{
  "id": "compare-8-4",
  "query": "Where do records B and T disagree?",
  "gold": {
    "tool": "compare",
    "args": {
      "left": "B",
      "right": "T"
    }
  },
  "output": "{\"tool\":\"compare\",\"args\":{\"left\":\"T\",\"right\":\"B\"}}"
}
~~~

### BF16 four-shot

Wrong argument values (1)

~~~json
{
  "id": "math-9-7",
  "query": "My calculator reads 40 / 4 = ?",
  "gold": {
    "tool": "math",
    "args": {
      "op": "divide",
      "a": 40,
      "b": 4
    }
  },
  "output": "{\"tool\":\"math\",\"args\":{\"op\":\"divide\",\"a\":4,\"b\":4}}"
}
~~~

Wrong or missing tool (1)

~~~json
{
  "id": "math-8-0",
  "query": "Work this out: 91 plus 4.",
  "gold": {
    "tool": "math",
    "args": {
      "op": "add",
      "a": 91,
      "b": 4
    }
  },
  "output": "{\"tool\":\"add\",\"a\":91,\"b\":4}"
}
~~~

### BF16 LoRA

All calls matched.

### NF4 QLoRA

All calls matched.

### Int8 base

Wrong or missing tool (34)

~~~json
{
  "id": "search-9-3",
  "query": "For catalogue entry P59, read out the price column.",
  "gold": {
    "tool": "search",
    "args": {
      "sku": "P59",
      "field": "price"
    }
  },
  "output": "{\"tool\":\"P59\",\"args\":{\"price\":\"integer\"}}"
}
~~~

Schema violation (6)

~~~json
{
  "id": "math-9-4",
  "query": "My calculator reads 59 + 25 = ?",
  "gold": {
    "tool": "math",
    "args": {
      "op": "add",
      "a": 59,
      "b": 25
    }
  },
  "output": "{\"tool\":\"math\",\"args\":{\"op\":\"add\",\"a\":59,\"b\":25},\"field\":\"price\"}"
}
~~~

Wrong argument values (1)

~~~json
{
  "id": "math-9-7",
  "query": "My calculator reads 40 / 4 = ?",
  "gold": {
    "tool": "math",
    "args": {
      "op": "divide",
      "a": 40,
      "b": 4
    }
  },
  "output": "{\"tool\":\"math\",\"args\":{\"op\":\"divide\",\"a\":4,\"b\":4}}"
}
~~~

### NF4 base

Wrong or missing tool (45)

~~~json
{
  "id": "search-9-3",
  "query": "For catalogue entry P59, read out the price column.",
  "gold": {
    "tool": "search",
    "args": {
      "sku": "P59",
      "field": "price"
    }
  },
  "output": "{\"tool\":\"catalogue entry\",\"args\":{\"sku\":\"P59\",\"field\":\"price\"}}"
}
~~~

Schema violation (1)

~~~json
{
  "id": "date-9-2",
  "query": "From a reference point of 2025-08-05, jump forward 4 days on the calendar.",
  "gold": {
    "tool": "date",
    "args": {
      "start": "2025-08-05",
      "days": 4
    }
  },
  "output": "{\"tool\":\"date\",\"args\":{\"start\":\"2025-08-05\",\"days\":4},\"valuetype\":\"datetime\"}"
}
~~~
