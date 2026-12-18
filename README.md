# calibrated-judge (`cjudge`)

A statistically calibrated **LLM-as-a-Judge** evaluation and CI regression-gating framework for GenAI pipelines.

## Why Naive LLM-as-a-Judge Fails

Using an uncalibrated LLM judge as a pass/fail metric in CI breaks down in three predictable ways:

1. **Biased raw pass rates:** Judges have asymmetric sensitivity (`TPR`) and specificity (`TNR`). A lenient judge inflates raw pass rates; a strict judge deflates them—causing silent regressions or false alarms.
2. **Unreliable judge instruments:** Local or small self-judges can agree poorly with human labels (`κ < 0.60`), flip winners when pairwise candidate order is swapped (`A/B` vs. `B/A`), or reward verbose outputs over concise, correct ones.
3. **Expensive re-runs & ambiguous CI exits:** Re-scoring unchanged traces wastes quota, and binary pass/fail scripts conflate *application quality regressions* with *broken judge calibration*.

`calibrated-judge` fixes all three by treating the judge as a **noisy measurement instrument** whose error rates are calibrated against human labels before enforcing CI gates.

---

## Architecture

- **Trace Adapters (`calibrated_judge.adapters`):** Normalize raw application JSONL logs into `EvalTrace` records (`OmniRAGAdapter`, `AutoSWEAdapter`, `SQLDistillAdapter`, plus `custom` flat/normalized JSONL).
- **Versioned YAML Rubrics (`rubrics/`):** `RubricSpec` validates `pointwise_binary`, `pointwise_scale` (`1–5` with `pass_threshold`), and `pairwise` rubrics, enforces strict `input_fields`/`output_fields` selection, and computes a canonical `rubric_hash`.
- **Async Judge Engine & Backends (`calibrated_judge.engine`, `calibrated_judge.backends`):**
  - Pure `httpx` REST adapters for `GeminiBackend` (`gemini` / `gemini-flash`), `GroqBackend` (`groq`), `OllamaBackend` (`ollama`), `LlamaServerBackend` (`llama-server`), and `OpenAICompatBackend` with sliding-window RPM/RPD `RateLimiter` and `Retry-After` backoff.
  - Strict structured JSON schema prompts (`PROMPT_VERSION = "v1"`), bounded repair retries, and verbatim `evidence_quote` grounding verification (`check_quote_grounded`).
- **Crash-Resilient SQLite Cache (`VerdictCache`):** WAL-mode SQLite cache keyed by SHA-256 over `(trace_id, rubric_hash, backend_id, model_name, prompt_version, pair_order)` with immediate commit per verdict.
- **Statistical Calibration & Bias Diagnostics (`calibrated_judge.stats`):**
  - **Rogan-Gladen prevalence correction (`calibrate_pass_rate`):** Corrects raw pass rates via $\hat{\theta} = \text{clip}\!\left(\frac{\hat{p}_{\text{raw}} + \text{TNR} - 1}{\text{TPR} + \text{TNR} - 1},\, 0,\, 1\right)$ with delta-method SE, stratified bootstrap 95% CIs, and `UNIDENTIFIABLE_JUDGE` / `LOW_CALIBRATION_POWER` / `UNSTABLE_BOOTSTRAP` guards.
  - **Agreement (`cohens_kappa`, `krippendorffs_alpha`):** Unweighted/quadratic Cohen's $\kappa$ and nominal/ordinal/interval Krippendorff's $\alpha$ with percentile bootstrap CIs.
  - **Bias diagnostics (`analyze_position_bias`, `analyze_pointwise_verbosity`, `analyze_pairwise_verbosity`):** Dual-order `(A, B)` / `(B, A)` position flip-rate and slot-primacy tracking plus Spearman length-correlation and OLS residual excess-verbosity checks.
- **3-Way CI Quality Gate (`calibrated_judge.gates`):**
  - `0` (`EXIT_PASS`): Judge health and calibrated pass-rate thresholds satisfied.
  - `1` (`EXIT_APP_REGRESSION`): Judge is healthy, but calibrated app pass rate dropped below `baseline - max_regression` (or `min_pass_rate`).
  - `2` (`EXIT_JUDGE_HEALTH_FAIL`): Judge failed health checks (`cohens_kappa < min_kappa`, `youden_j < min_youden_j`, `flip_rate > max_flip_rate`, or unstable/unidentifiable calibration); takes precedence over exit code `1`.

---

## Empirical Benchmark: Blind SQLDistill Text-to-SQL Evaluation (`n = 60`)

To validate the framework end-to-end without circular synthetic labels, we evaluated 60 blind `qwen2.5:3b` SQLDistill holdout traces (`sqld_001`–`sqld_060` across 5 SQLite schemas: 30 answerable queries and 30 unanswerable traps) under [`rubrics/sqldistill_unanswerable.yaml`](rubrics/sqldistill_unanswerable.yaml). Ground-truth labels (`26 PASS / 43.3%`, `34 FAIL / 56.7%`) were established via deterministic read-only SQLite execution + gold result comparison followed by human adjudication of edge cases.

### Measured Benchmark Table ([`results/sqldistill_benchmark.md`](results/sqldistill_benchmark.md))

| Judge | Kappa (95% CI) | Alpha | Youden J | Flip Rate | Calibrated Pass Rate | Quote Grounded | p50 ms | Tokens (in/out) | Error Rate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| gemini-3.5-flash-lite | 0.604 [0.400, 0.797] | 0.603 | 0.620 | - | 43.3% [13.9%, 69.4%] | 98.3% | 2881.1 | 58243/6396 | 0.0% |
| groq-qwen3.8-27b | 0.533 [0.302, 0.733] | 0.535 | 0.543 | - | 43.3% [10.1%, 75.6%] | 98.3% | 704.9 | 55935/8343 | 0.0% |
| ollama-qwen2.5-3b | 0.529 [0.295, 0.732] | 0.533 | 0.534 | - | 43.3% [9.7%, 77.5%] | 96.7% | 28542.3 | 52123/7972 | 0.0% |

### Key Empirical Findings

1. **Rogan-Gladen catches a silent regression masked by raw pass rates:**
   - `gemini-3.5-flash-lite` produced a **raw pass rate of `53.3%`** (`+10.0 pp` above the true `43.3%` pass rate; `TPR = 0.885`, `TNR = 0.735`, `FP = 9`, `FN = 3`), and `groq-qwen3.8-27b` produced a **raw pass rate of `50.0%`** (`+6.7 pp`).
   - Against a `0.50` baseline (`max_regression = 0.05`, floor `0.45`), a **naive uncalibrated gate on raw pass rates (`53.3%` or `50.0%`) would have falsely passed**. Rogan-Gladen correction recovered the exact **`43.3%`** true prevalence across all three judges (`[13.9%, 69.4%]` on Gemini; `[10.1%, 75.6%]` on Groq; `[9.7%, 77.5%]` on Ollama).
   - Only `gemini-3.5-flash-lite` passed judge health (`κ = 0.604 >= 0.600`, `J = 0.620 >= 0.300`), cleanly isolating the application regression with `cjudge gate` exit **`1` (`APP_REGRESSION`)**.
2. **Groq `qwen/qwen3.8-27b` vs. local `qwen2.5:3b` (self-judging) triggers the health circuit breaker (`exit_code = 2`):**
   - `groq-qwen3.8-27b` ran **~40x faster** than local Ollama (`704.9 ms` vs. `28,542.3 ms` p50), matched Gemini's `98.3%` quote grounding, and fixed local `qwen2.5:3b`'s blind spot on valid answerable SQL (`6/6` recall on answerable `PASS` queries in `simple_filter` and `multi_join_agg`, compared to `0/6` for `qwen2.5:3b` judging its own traces).
   - However, `qwen/qwen3.8-27b` remained over-lenient on `unanswerable_ambiguous` traps (`FP = 2`) and answerable defects (`FP = 7`) while rejecting `5` valid abstentions (`FN = 5`, `TPR = 0.808`, `TNR = 0.735`, `κ = 0.533`), and local `ollama-qwen2.5-3b` scored `κ = 0.529` (`TPR = 0.769`, `TNR = 0.765`).
   - `cjudge gate` exited **`2` (`JUDGE_HEALTH_FAIL`)** on both Qwen runs (`κ < 0.600`), preventing deployment decisions from under-calibrated judges before inspecting app regression.

### Out-of-Sample Calibration Sweep (n=240)

To verify calibration stability under distribution shift without re-labeling, we generated and scored the remaining **240** out-of-sample `qwen2.5:3b` traces (`sqld_t001`–`sqld_t240`) from `holdout_eval.jsonl` using `gemini-3.5-flash-lite` while keeping the `n=60` calibration split untouched ([`results/sqldistill_cal_gemini_oos.json`](results/sqldistill_cal_gemini_oos.json), [`results/sqldistill_oos_benchmark.md`](results/sqldistill_oos_benchmark.md)).

- **Class & Stratum Shift:** Calibration (`n=60`) is **50% / 50%** answerable/unanswerable (`10 simple_filter`, `10 multi_join_agg`, `10 cte_date_window`, `18 unanswerable_missing_col`, `12 unanswerable_ambiguous`), whereas the target sweep (`n=240`) shifts to **87.5% answerable / 12.5% unanswerable** (`50 simple_filter`, `80 multi_join_agg`, `80 cte_date_window`, `17 unanswerable_missing_col`, `13 unanswerable_ambiguous`).
- **Measured Out-of-Sample Metrics (`gemini-3.5-flash-lite`):**
  - `raw_pass_rate`: **`52.1%`** (`0.521`, `125/240`) → `calibrated_pass_rate`: **`41.3%`** (`0.413`), **95% bootstrap CI**: **`[18.9%, 60.0%]`**, **`delta`**: **`-10.8 pp`** (`delta_se = 0.098`), **`unstable_boot`**: **`0.000`** (`0.0%`).
  - `quote_grounded`: **`99.6%`** (`239/240` target; `99.3%` combined `cal+target`), **p50 latency**: **`5001.4 ms`** (`18241.8 ms` p95), **tokens (in/out)**: **`239,412 / 30,269`** on target (`4671.0 ms` p50, `297,655 / 36,665` across combined `cal+target=300`).
  - `cjudge gate` (`--baseline-pass-rate 0.50`, floor `0.450`): **exit `1` (`APP_REGRESSION`)** — judge health passed (`κ = 0.604`, `J = 0.620`), while calibrated pass rate (`0.413`) dropped below `0.450` (a naive raw gate at `52.1%` would have falsely passed).
- **Post-Hoc SQLite Check & Statistical Note:** Deterministic read-only SQLite execution on the 240 student outputs showed `18/30` unanswerable abstentions and `97/210` certain answerable failures (`55` over-refusals + `42` SQLite errors; `113` valid SQLite executions with `3` strict `exec_match`). Note that Rogan-Gladen assumes **label shift** (constant `TPR = 0.885`, `TNR = 0.735` across splits), whereas the target split also experiences **stratum shift** toward harder `cte_date_window` and `multi_join_agg` queries; additionally, while `n_target=240` shrinks the CI width from `55.5 pp` to `41.1 pp`, the CI width remains anchored by `n_cal=60` uncertainty in `TPR` and `TNR`.

Saved JSON/Markdown reports live in [`results/`](results/).

---

## Quickstart

### Installation

```bash
pip install -e ".[dev]"
```

Set provider keys in your shell or `.env` (for example `GEMINI_API_KEY` or `GROQ_API_KEY`), or run a local `ollama` / `llama-server` endpoint.

### CLI Workflow

```bash
# 1. Interactive human annotation (resumable, UTF-8 JSONL flushed per trace)
cjudge label \
  --traces data/sqldistill/cal_traces.jsonl \
  --rubric rubrics/sqldistill_unanswerable.yaml \
  --adapter sqldistill \
  --output data/sqldistill/human_labels.jsonl

# 2. Score traces with SQLite caching
cjudge run \
  --traces data/sqldistill/cal_traces.jsonl \
  --rubric rubrics/sqldistill_unanswerable.yaml \
  --adapter sqldistill \
  --backend gemini \
  --model gemini-3.5-flash-lite \
  --concurrency 1 \
  --output runs/sqldistill_gemini.jsonl

# 3. Calibrate pass rate & compute kappa / alpha / Youden's J
cjudge calibrate \
  --human-labels data/sqldistill/human_labels.jsonl \
  --cal-verdicts runs/sqldistill_gemini.jsonl \
  --rubric rubrics/sqldistill_unanswerable.yaml \
  --output runs/sqldistill_cal_gemini.json

# 4. Multi-judge comparison table (Markdown + JSON)
cjudge benchmark \
  --human-labels data/sqldistill/human_labels.jsonl \
  --rubric rubrics/sqldistill_unanswerable.yaml \
  --judge-run "gemini-3.5-flash-lite=runs/sqldistill_gemini.jsonl" \
  --judge-run "groq-qwen3.8-27b=runs/sqldistill_groq_qwen27b.jsonl" \
  --judge-run "ollama-qwen2.5-3b=runs/sqldistill_ollama.jsonl" \
  --output-md results/sqldistill_benchmark.md \
  --output-json results/sqldistill_benchmark.json

# 5. Enforce 3-way CI gate (exit 0=PASS, 1=APP_REGRESSION, 2=JUDGE_HEALTH_FAIL)
cjudge gate \
  --report results/sqldistill_cal_gemini.json \
  --baseline-pass-rate 0.50
```

You can also enforce gates directly inside pytest using `assert_calibrated_gate` or `assert_gate_from_file` from `calibrated_judge.gates`.

---

## Development

```bash
python -m ruff check src tests scripts
python -m pytest -v
```
