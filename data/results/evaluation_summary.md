# Evaluation Summary (Aligned with AHCT Final Report Sections 3–6)

## 1. Continuity Check on Report 1's 17 Public Letters & Full 27-Letter Set
- **Report 1 subset (n=17):** Original mean INFLESZ = `54.42` (`BOE-B-2012-11817` = `32.96`); Tier 1 calendar = `0/17`; Tier 2 duration = `8/8 TP, 5/9 FP`; Tier 3 cues = `8/8 TP, 2/9 FP`.
- **Full Public Test Set (n=27, 16 health + 11 BOE):** Original mean INFLESZ = `52.06` (`15` with deadlines, `12` without numeric deadlines).

## 2. Main System Comparison (n=27 Public Letters — Sec. 4.1 & 4.2)

| System | Action Recall | Deadline Recall | No-Deadline Spec. | Wrong/Invented Deadlines | "Not sure" Rate | Mean Words (`<=80`) | Mean INFLESZ (`>=65`) |
| :--- | :--- | :--- | :--- | :---: | :--- | :--- | :--- |
| Concept A (Tier 3 Rule Baseline) | 17/19 = 89.5% (95% Wilson 69%–97%) | 10/15 = 66.7% (95% Wilson 42%–85%) | 7/12 = 58.3% (95% Wilson 32%–81%) | **10** | 0/27 = 0.0% (95% Wilson 0%–12%) | 0.0 (N/A) | 0.0 (N/A) |
| Concept D Templates + Verifier (offline fallback) | 17/19 = 89.5% (95% Wilson 69%–97%) | 1/15 = 6.7% (95% Wilson 1%–30%) | 12/12 = 100.0% (95% Wilson 76%–100%) | **4** | 12/27 = 44.4% (95% Wilson 28%–63%) | 23.5 (27/27 = 100.0% (95% Wilson 88%–100%)) | 84.2 (27/27 = 100.0% (95% Wilson 88%–100%)) |

## Pending Local LLM Benchmark Runs
- Local LLM caches not yet generated for: `salamandra-2b, qwen2.5-3b`.
- To populate Sections 2–6 with real local Ollama evaluations (`Salamandra-2B` vs `Qwen2.5-3B`):
  1. Pull models (`./scripts/setup_ollama_models.ps1` or `bash scripts/setup_ollama_models.sh`).
  2. Run `python scripts/evaluate.py --run-model salamandra-2b --backend ollama`
  3. Run `python scripts/evaluate.py --run-model qwen2.5-3b --model-name qwen2.5:3b --backend ollama --compile-report`
