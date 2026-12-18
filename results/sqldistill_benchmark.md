### Benchmark Report: `sqldistill_unanswerable`

| Judge | Kappa (95% CI) | Alpha | Youden J | Flip Rate | Calibrated Pass Rate | Quote Grounded | p50 ms | Tokens (in/out) | Error Rate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| gemini-3.5-flash-lite | 0.604 [0.400, 0.797] | 0.603 | 0.620 | - | 43.3% [13.9%, 69.4%] | 98.3% | 2881.1 | 58243/6396 | 0.0% |
| groq-qwen3.8-27b | 0.533 [0.302, 0.733] | 0.535 | 0.543 | - | 43.3% [10.1%, 75.6%] | 98.3% | 704.9 | 55935/8343 | 0.0% |
| ollama-qwen2.5-3b | 0.529 [0.295, 0.732] | 0.533 | 0.534 | - | 43.3% [9.7%, 77.5%] | 96.7% | 28542.3 | 52123/7972 | 0.0% |
