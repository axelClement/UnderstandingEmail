# Evaluation Summary (Aligned with AHCT Final Report Sections 3–6)

## 1. Continuity Check on Report 1's 17 Public Letters & Full 27-Letter Set
- **Report 1 subset (n=17):** Original mean INFLESZ = `54.42` (`BOE-B-2012-11817` = `32.96`); Tier 1 calendar = `0/17`; Tier 2 duration = `8/8 TP, 5/9 FP`; Tier 3 cues = `8/8 TP, 2/9 FP`.
- **Full Public Test Set (n=27, 16 health + 11 BOE):** Original mean INFLESZ = `52.06` (`15` with deadlines, `12` without numeric deadlines).

## 2. Main System Comparison (n=27 Public Letters — Sec. 4.1 & 4.2)

| System | Action Recall | Deadline Recall | No-Deadline Spec. | Wrong/Invented Deadlines | "Not sure" Rate | Mean Words (`<=80`) | Mean INFLESZ (`>=65`) |
| :--- | :--- | :--- | :--- | :---: | :--- | :--- | :--- |
| Concept A (Tier 3 Rule Baseline) | 17/19 = 89.5% (95% Wilson 69%–97%) | 10/15 = 66.7% (95% Wilson 42%–85%) | 7/12 = 58.3% (95% Wilson 32%–81%) | **10** | 0/27 = 0.0% (95% Wilson 0%–12%) | 0.0 (N/A) | 0.0 (N/A) |
| Concept D Templates + Verifier (offline fallback) | 17/19 = 89.5% (95% Wilson 69%–97%) | 1/15 = 6.7% (95% Wilson 1%–30%) | 12/12 = 100.0% (95% Wilson 76%–100%) | **4** | 12/27 = 44.4% (95% Wilson 28%–63%) | 23.5 (27/27 = 100.0% (95% Wilson 88%–100%)) | 84.2 (27/27 = 100.0% (95% Wilson 88%–100%)) |
| Salamandra-2B-instruct (raw) | 9/19 = 47.4% (95% Wilson 27%–68%) | 5/15 = 33.3% (95% Wilson 15%–58%) | 8/12 = 66.7% (95% Wilson 39%–86%) | **5** | 0/27 = 0.0% (95% Wilson 0%–12%) | 45.3 (27/27 = 100.0% (95% Wilson 88%–100%)) | 64.1 (10/27 = 37.0% (95% Wilson 22%–56%)) |
| Salamandra-2B-instruct + Verifier (balanced) | 9/19 = 47.4% (95% Wilson 27%–68%) | 5/15 = 33.3% (95% Wilson 15%–58%) | 11/12 = 91.7% (95% Wilson 65%–99%) | **1** | 11/27 = 40.7% (95% Wilson 25%–59%) | 38.4 (27/27 = 100.0% (95% Wilson 88%–100%)) | 67.5 (14/27 = 51.9% (95% Wilson 34%–69%)) |
| Qwen2.5-3B-Instruct (raw) | 18/19 = 94.7% (95% Wilson 75%–99%) | 6/15 = 40.0% (95% Wilson 20%–64%) | 10/12 = 83.3% (95% Wilson 55%–95%) | **2** | 0/27 = 0.0% (95% Wilson 0%–12%) | 22.1 (27/27 = 100.0% (95% Wilson 88%–100%)) | 69.8 (18/27 = 66.7% (95% Wilson 48%–81%)) |
| Qwen2.5-3B-Instruct + Verifier + Loop (chosen) | 18/19 = 94.7% (95% Wilson 75%–99%) | 14/15 = 93.3% (95% Wilson 70%–99%) | 11/12 = 91.7% (95% Wilson 65%–99%) | **1** | 1/27 = 3.7% (95% Wilson 1%–18%) | 22.2 (27/27 = 100.0% (95% Wilson 88%–100%)) | 71.7 (21/27 = 77.8% (95% Wilson 59%–89%)) |

## 3. Decision-Rule Trade-Off Across Thresholds (Sec. 4.3 & 5.3)

| Model & Threshold Regime | Deadline Recall (`>=90%`) | Wrong/Invented (`<=1`, target `0`) | "Not sure" Rate (`<=20%`) | Meets All Tolerances? |
| :--- | :--- | :---: | :--- | :---: |
| Salamandra-2B (`permissive`) | 9/15 = 60.0% (95% Wilson 36%–80%) | **3** | 5/27 = 18.5% (95% Wilson 8%–37%) | No |
| Salamandra-2B (`balanced`) | 5/15 = 33.3% (95% Wilson 15%–58%) | **1** | 11/27 = 40.7% (95% Wilson 25%–59%) | No |
| Salamandra-2B (`strict`) | 3/15 = 20.0% (95% Wilson 7%–45%) | **1** | 13/27 = 48.1% (95% Wilson 31%–66%) | No |
| Qwen2.5-3B (`permissive`) | 14/15 = 93.3% (95% Wilson 70%–99%) | **2** | 0/27 = 0.0% (95% Wilson 0%–12%) | No |
| Qwen2.5-3B (`balanced`) | 14/15 = 93.3% (95% Wilson 70%–99%) | **1** | 1/27 = 3.7% (95% Wilson 1%–18%) | Yes |
| Qwen2.5-3B (`strict`) | 12/15 = 80.0% (95% Wilson 55%–93%) | **0** | 4/27 = 14.8% (95% Wilson 6%–32%) | No |

## 4. Per-Group Breakdown for `qwen2.5-3b + Verifier (balanced)` (Sec. 4.4)

| Subgroup | n | Action Recall | Deadline Recall | Wrong/Invented | "Not sure" Rate | Mean INFLESZ |
| :--- | :---: | :--- | :--- | :---: | :--- | :---: |
| Health Screening (`group=health`) | 16 | 11/11 = 100.0% (95% Wilson 74%–100%) | 7/7 = 100.0% (95% Wilson 65%–100%) | 0 | 1/16 = 6.2% (95% Wilson 1%–28%) | 72.5 |
| Administrative BOE (`group=administrative`) | 11 | 7/8 = 87.5% (95% Wilson 53%–98%) | 7/8 = 87.5% (95% Wilson 53%–98%) | 1 | 0/11 = 0.0% (95% Wilson 0%–26%) | 70.4 |
| Hard Calendar Dates (`hard_date`) | 2 | 1/2 = 50.0% (95% Wilson 9%–91%) | 1/2 = 50.0% (95% Wilson 9%–91%) | 0 | 0/2 = 0.0% (95% Wilson 0%–66%) | 73.5 |
| Relative Periods (`relative_period`) | 13 | 10/10 = 100.0% (95% Wilson 72%–100%) | 13/13 = 100.0% (95% Wilson 77%–100%) | 0 | 0/13 = 0.0% (95% Wilson 0%–23%) | 70.5 |
| Soft Urgency (`soft_urgency`) | 2 | 2/2 = 100.0% (95% Wilson 34%–100%) | 0/0 = 0.0% | 0 | 0/2 = 0.0% (95% Wilson 0%–66%) | 65.2 |
| No Deadline (`none`) | 10 | 5/5 = 100.0% (95% Wilson 57%–100%) | 0/0 = 0.0% | 1 | 1/10 = 10.0% (95% Wilson 2%–40%) | 74.1 |

## 5. Plain-Language Simplification Benchmark (ClaraMed + LengClaro2023 + SomosNLP)

| Model | Domain / Dataset | n | Source INFLESZ | Output INFLESZ | Mean Words | SARI (`0–100`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Salamandra-2B | All Benchmark (Medical + Admin) | 24 | 32.7 | 36.8 | 20.5 | **28.58** |
| Salamandra-2B | ClaraMed (Medical) | 12 | 31.0 | 42.4 | 31.5 | **36.6** |
| Salamandra-2B | LengClaro2023 + SomosNLP (Admin) | 12 | 34.3 | 31.2 | 9.5 | **20.56** |
| Qwen2.5-3B | All Benchmark (Medical + Admin) | 24 | 32.7 | 49.3 | 21.1 | **21.61** |
| Qwen2.5-3B | ClaraMed (Medical) | 12 | 31.0 | 60.4 | 11.8 | **20.13** |
| Qwen2.5-3B | LengClaro2023 + SomosNLP (Admin) | 12 | 34.3 | 38.3 | 30.4 | **23.08** |

## 6. Harder Conditions & Stress Test (`qwen2.5-3b + Verifier`, `is_synthetic=True`, Reported Separately — Sec. 6.2)

| Condition | n | Action Recall | Deadline Recall | Wrong/Invented | "Not sure" Rate | Mean INFLESZ |
| :--- | :---: | :--- | :--- | :---: | :--- | :---: |
| `catalan_r4` | 3 | 2/2 = 100.0% (95% Wilson 34%–100%) | 2/2 = 100.0% (95% Wilson 34%–100%) | 0 | 0/3 = 0.0% (95% Wilson 0%–56%) | 82.6 |
| `email_eml` | 3 | 2/2 = 100.0% (95% Wilson 34%–100%) | 1/2 = 50.0% (95% Wilson 9%–91%) | 0 | 0/3 = 0.0% (95% Wilson 0%–56%) | 82.8 |
| `noisy_ocr` | 2 | 1/1 = 100.0% (95% Wilson 21%–100%) | 1/1 = 100.0% (95% Wilson 21%–100%) | 0 | 1/2 = 50.0% (95% Wilson 9%–91%) | 72.4 |
| `synthetic_multidate_ley39` | 2 | 2/2 = 100.0% (95% Wilson 34%–100%) | 2/2 = 100.0% (95% Wilson 34%–100%) | 0 | 0/2 = 0.0% (95% Wilson 0%–66%) | 72.4 |
