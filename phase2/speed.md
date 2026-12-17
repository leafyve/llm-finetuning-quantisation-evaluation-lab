# Matched inference work

Time in milliseconds, rates in generated tokens per second, memory in MiB. Accuracy uses a separate natural-stop development pass. Flips compare next-token argmax on identical development prefixes with BF16 using the same adapter. Peers is the maximum sampled count of other compute processes excluding Explorer.

| Base-adapter | Median | P95 | First token | Tok/s | Allocated | Reserved | Exact /24 | Flips | Peers |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| base-lora | 619.03 | 837.05 | 62.12 | 98.25 | 987.6 | 1010.0 | 14 | 0/164 | 0 |
| base-original | 468.18 | 504.11 | 42.08 | 136.76 | 985.54 | 1010.0 | 12 | 0/164 | 0 |
| base-qlora | 825.32 | 960.24 | 64.49 | 76.0 | 987.6 | 1010.0 | 10 | 0/164 | 0 |
| int8-original | 2046.34 | 2565.07 | 163.89 | 30.14 | 661.9 | 1002.0 | 11 | 2/164 | 0 |
| nf4-lora | 1616.15 | 2362.44 | 101.63 | 38.0 | 483.46 | 986.0 | 8 | 9/164 | 1 |
| nf4-original | 1356.95 | 1835.17 | 83.91 | 45.52 | 481.4 | 984.0 | 6 | 16/164 | 0 |
| nf4-qlora | 1068.12 | 1190.57 | 71.24 | 59.08 | 483.46 | 988.0 | 0 | 15/164 | 0 |
