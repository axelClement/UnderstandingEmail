# Research & Solution Architecture: Understanding Important Mail & Email

**Course:** Assistive & Health-Care Technology (AHCT) — FIB-UPC, MAI 2026–2027  
**Group:** Red Group (Emre, Sune, Sabin, Axel, Guillaume)  
**Target Population & Setting:** Independently living adults aged 60+ with Mild Cognitive Impairment (MCI) in Spain receiving important healthcare and government letters and emails in Spanish (Must) and Catalan (Should R4).

---

## 1. Course Methodology & Traceability (`AHCT_S1`–`AHCT_S3`)

Following the **Stanford Biodesign** and **Human-Centered AI (HAI)** frameworks taught in the AHCT lectures (`AHCT_S1_part1`, `AHCT_S1_part2`, `AHCT_S2`), our design is strictly **need-pull** rather than technology-push:

1. **Assistive AI vs. Clinical AI (`AHCT_S1_part1`)**:
   - Our system operates in the home daily-life setting to **maintain independence and improve quality of life**, not to diagnose, treat, or clinically monitor cognitive decline.
   - Per Stanford HAI core pillars:
     - **User Empowerment**: Helps the older adult understand *what the message is about*, *what to do*, and *by when* so they rely less on relatives (`E4`: 47 of 55 caregiver forum posts describe relatives taking over mail, often resented by the person).
     - **Acceptance & Stigma**: Minimizes cognitive load via a three-card layout, one sentence per line, high contrast, adjustable large typography, and optional offline read-aloud (`R5`), avoiding infantilizing language.
     - **Reliability & Calibration**: Addresses the four failure modes highlighted in class—patient variability, concept/data drift across heterogeneous letters and `.eml` emails, asymmetric cost of errors (false negative vs. false/invented deadline), and privacy in sensitive contexts.

2. **Biodesign Traceability Chain (`Evidence → Finding → Need → Requirement → Solution`)**:
   - **Evidence (`E1–E7`, Tech Report 1)**:
     - `E1` (Martín-Aragoneses et al., 2020): Complex Spanish sentences impose heavy working-memory load on older adults with MCI.
     - `E2` (Kokje et al., 2022): Discourse comprehension declines in MCI/AD.
     - `E3` (Jekel et al., 2015): High-cognitive-demand IADLs (finances/paperwork) fail early in MCI.
     - `E4` (Caregiver forums, 55 posts): 24/55 cannot manage or lose mail; 47/55 relative takes over; 12/55 missed payments or unclear letters.
     - `E5` (Ley 39/2015 + 16 Andalusian screening model letters + BOE-B-2012-11817): 0 explicit calendar dates in the initial 17 templates; 7 of 8 deadlines are relative; BOE notifications mix action periods (`10 días`) with optional appeal windows (`1 mes` / `2 meses`).
     - `E6–E7` (Jeblick et al., 2024; Campillos-Llanos et al., 2024; Devaraj et al., 2022): Existing simplification models hallucinate or omit key clinical/factual details.
   - **Core Need (`F1–F4`)**: Adults 60+ with MCI living independently need a way to know what an important letter or email is about, what action is required, and by when, without relying on another person and without exposing sensitive data.
   - **Requirements (`R1–R7`)**:
     - `R1 (Must)`: Action & deadline recall $\ge 90\%$; wrong/invented deadlines $\le 1$ across test set (target `0`); `"not sure"` rate $\le 20\%$; no-deadline specificity $\ge 90\%$.
     - `R2 (Must)`: Plain-language explanation $\le 80$ words, INFLESZ readability $\ge 65$ (*"bastante fácil"*), meaning preserved with zero fabricated facts, formatted one sentence per line.
     - `R3 (Must)`: 100% local privacy—no external APIs, no persistent storage of user letters/emails.
     - `R4 (Should)`: Spanish (`es`) and Catalan (`ca`) support.
     - `R5 (Could)`: Offline read-aloud (`< 60s`).
     - `R6 (Not implemented)`: Automatic `.ics` calendar reminders are intentionally excluded in this version because Risk `K7` shows relative legal deadlines (e.g., *"10 días hábiles desde el día siguiente a la notificación"*) cannot be converted into calendar dates without knowing the arrival date and local holiday calendar.
     - `R7 (Won't)`: Never acts on the user's behalf or provides medical/legal advice.

---

## 2. Regulatory, Privacy, & ISO 14971 Risk Analysis (`AHCT_S2`)

1. **EU GDPR (2016/679) & Spain LOPDGDD (2018)**:
   - Under **Art. 4 & Art. 9 (Recital 35)**, medical screening letters and health-related mail constitute **special-category health data**.
   - **Privacy by Design & Default (Art. 5, Art. 25)**:
     - **Data minimisation & storage limitation**: Input texts, `.eml` emails, and `.pdf` uploads are processed strictly in RAM and discarded immediately after displaying the card (no disk writes, no prompt telemetry, no analytics).
     - **No third-party data transfer (`K4`)**: `src/llm_backends.py` enforces a strict loopback host whitelist (`localhost`, `127.0.0.1`, `::1`), raising `PrivacyViolationError` before any non-local HTTP request can occur.
     - **Memorisation mitigation**: The local LLM is **never** fine-tuned on personal user mail; public corpora (`ClaraMed`, `ClearSim`, `LengClaro2023`) contain zero personal patient letters.

2. **EU Medical Device Regulation (MDR 2017/745, Art. 2(1))**:
   - Following the course's MDCG classification flowchart (`AHCT_S2`, slides 30–34), intended purpose determines regulation. Because the tool is strictly positioned as a **plain-language reading aid** for mail/emails and explicitly prohibits medical or legal advice (`R7`), it does **not** diagnose, monitor, predict, or treat disease and is **not a medical device** under the MDR.

3. **EU AI Act (Regulation 2024/1689)**:
   - Because the tool explains letters/emails without deciding eligibility for public benefits or performing healthcare triage, it avoids Annex III **High-Risk** classification (`AHCT_S2`, slide 34).
   - It falls under **Limited Risk (Transparency Obligation)**: the UI displays an explicit banner stating that the simplified text was generated by a local AI model alongside the **verbatim original sentence** (`K6`).

4. **ISO 14971 Risk Control Hierarchy**:
   - **Level 1 — Safe by design**: Post-LLM **Verification Gate** (`src/verifier.py`) checks every extracted deadline number/date and source sentence against the original text; rejects invented calendar dates (`K1`, `K7`) and blocks appeal-window traps (`1 mes`/`2 meses` *recurso*) or programme-exit intervals (`dentro de 2/10 años` when leaving screening).
   - **Level 2 — Protective fallback**: When verification fails or confidence is below threshold, the system outputs an explicit amber **"No estoy seguro / No n'estic segur"** card + verbatim source sentence, or falls back to deterministic **Concept D templates** (`src/templates_fallback.py`) when no local LLM is reachable.
   - **Level 3 — Information for safety**: Permanent AI disclosure badge, original-sentence citation box, and reminder to verify critical actions with the health centre or public office (`K6`).

---

## 3. Research on Candidate Technical Solutions

| Approach | Technology | Strengths | Weaknesses / Risks | Decision |
| :--- | :--- | :--- | :--- | :--- |
| **Concept A (Baseline)** | 3-tier deterministic Regex + Spanish/Catalan action keywords | Zero latency, zero hallucinations on explicit calendar dates, 100% private | Fails when there are 0 calendar dates; triggers false positives on ages (`"50 años"`), `"365 días"`, exit cycles (`"dentro de dos años"`), and multiple BOE appeal periods; cannot simplify prose (`fails R2`) | **Kept as Baseline** |
| **Concept B1 (`Salamandra-2B-instruct`)** | BSC open 2B LLM (`Apache 2.0`), natively trained on ES/CA | Very lightweight (~1.4 GB Q4_K_M), strong Catalan/Spanish lexical fluency | Small 2B instruction capacity struggles with strict JSON, complex Ley 39/2015 nesting, and `<= 80`-word readability constraints | **Evaluated (Tech Report 1 baseline LLM)** |
| **Concept B2 (`Qwen2.5-3B-Instruct`)** | Open 3B multilingual LLM (`Apache 2.0`) | Runs locally on CPU/laptop (~1.9 GB Q4_K_M); vastly stronger structured JSON compliance, legal-clause disambiguation, and Spanish/Catalan instruction adherence | Slightly larger RAM footprint (~3 GB); still requires grounding check against invented dates | **Chosen Primary LLM** |
| **Hybrid B + Verification Gate + Readability Loop** | Local LLM (`Qwen2.5-3B` / `Salamandra-2B`) + deterministic Grounding Verifier + 1-pass Simplification Loop + Concept D fallback | Enforces `0`-tolerance anti-hallucination (`K1/K7`), locks verified action/deadline before simplifying text to `INFLESZ >= 65`, supports tunable uncertainty (`Sec. 5.3`) | Requires local inference server (`Ollama` or `llama-server`) for full LLM mode (mitigated by Concept D fallback) | **Chosen Production Architecture** |
| **Seq2Seq (`mBART` / `phi-2-LC`)** | Fine-tuned sentence-level simplifier | Strong reference SARI on `ClaraMed` (`51` / `61` in Campillos-Llanos et al., 2024) | Sentence-by-sentence only; cannot extract document-level actions/deadlines (`fails R1`) or distinguish appeal periods | **Benchmarked via SARI reference only** |

---

## 4. Available Datasets & Evaluation Design

### 4.1 Simplification & Plain-Language Corpora
1. **`CLARA-MeD/claramed5000`** ([Hugging Face](https://huggingface.co/datasets/CLARA-MeD/claramed5000), `CC BY-NC 4.0`):
   - 5,000 Spanish medical sentence pairs (3,800 aligned + 1,200 manually simplified EudraCT pairs).
   - **Split strategy (`AHCT_S2` slide 39)**: Deterministic 5-fold `80/20` split grouped by source document prefix so sentences from the same document never leak across train and test.
   - **Gap**: Medical patient leaflets/trials rather than personal letters; contains no actions or deadlines.
2. **`gplsi/discriminative_clearsim_es`** ([Hugging Face](https://huggingface.co/datasets/gplsi/discriminative_clearsim_es), `CC BY 4.0` / Apache 2.0 gated access):
   - 13,953 Spanish town-hall texts across 4,651 groups in Original (`TXT`), Facilitated (`FAC`), and AENOR *Lectura Fácil* (`LF`) versions (Espinosa-Zaragoza et al., 2023).
   - **Gap**: Municipal news, not official notifications; official `test.csv`/`extra_test.csv` splits are strictly excluded from prompt examples.
3. **`somosnlp/lenguaje-claro-dataset`** ([Hugging Face](https://huggingface.co/datasets/somosnlp/lenguaje-claro-dataset), Open):
   - Spanish administrative and public-sector texts paired with plain-language (*lenguaje claro*) rewrites. Directly mitigates Risk `K2` (datasets not resembling official communications).
4. **`LengClaro2023`** ([baguera001/LengClaro2023](https://github.com/baguera001/LengClaro2023), Academic GitHub release):
   - Tri-parallel corpus of real Spanish Social Security administrative procedures (`original`, `arText claro`, and `Lenguaje Claro`), ideal for evaluating administrative plain-language SARI & INFLESZ without touching `letter_test_set.json`.

### 4.2 Public Official Letter Test Set & Harder-Conditions Stress Set
1. **`data/letter_test_set.json` (27 Real Public Spanish Letters — Test-Only)**:
   - **16 Health Screening Model Letters**: Extracted reproducibly from *Junta de Andalucía — Actualización del cribado de cáncer colorrectal en Andalucía, Anexo I (2018)*.
   - **11 Real Administrative Notifications (BOE Section 5B)**: `BOE-B-2012-11817` (from Tech Report 1) plus 10 additional real public BOE resolutions (`subsanación`, `propuesta de resolución sancionadora`, `liquidación de deuda en período voluntario`, `archivo de actuaciones`, `trámite de audiencia`, `extravío de título`, `información pública`, etc.), fetched via the official BOE Open Data API (`datosabiertos` / `xml.php`), with all `<table>` blocks and personal names/identifiers stripped (`0` PII).
   - **Strictly Test-Only**: Never used for fine-tuning or few-shot prompting.
2. **`data/stress_test_set.json` (Harder Conditions — Reported Separately per Final Report Sec. 6.2 & Report 1 Sec. 3.1)**:
   - Includes **Catalan (`ca`)** official healthcare & municipal letters (`R4`), **forwarded `.eml` emails** with headers/HTML signatures, **noisy OCR text** (line breaks, missing accents, hyphenation), and **multi-date synthetic Ley 39/2015** notifications (explicitly flagged `is_synthetic=True` so metrics are never mixed with real public documents).

---

## 5. Key Implementation Innovations Aligned with Final Report Sections 3–6

- **INFLESZ Readability Metric (`src/readability.py`)**: Implements Barrio-Cantalejo (2008) / Szigriszt-Pazos syllable counting across both Spanish and Catalan orthography (`206.835 - 62.3 * (syllables / words) - (words / sentences)`), cross-checked against `textstat`.
- **Two-Pass Grounded Simplification (`src/pipeline.py`)**: First extracts structured JSON (`topic`, `action`, `deadline`, `source_sentence`, `plain_explanation`) and locks verified action/deadline facts via `verifier.py`; if the explanation exceeds 80 words or scores `< 65` INFLESZ, triggers one bounded simplification pass without altering the verified deadline.
- **Calibrated Decision Rule (`src/verifier.py`, Final Report Sec. 5.1–5.3)**: Evaluates three threshold regimes (`permissive`, `balanced`, `strict`) trading off false/invented deadlines against `"not sure"` abstentions so the Final Report can present an empirical decision-rule table.
- **Two-Rater Annotation & Agreement Tool (`scripts/annotate_letters.py`)**: Supports independent blind labelling by two team members and computes **exact agreement**, **Cohen's $\kappa$**, and **Wilson 95% confidence intervals** (`Sec. 3.2 & 4.2`).

---

## 6. Measured Local Benchmark Summary (`n=27` Public Letters + `n=10` Stress + `n=24` Simplification)

Evaluated 100% locally on CPU (`llama.cpp` b12930 `Q4_K_M`, `127.0.0.1:8080`) via `scripts/evaluate.py` (full tables, Wilson 95% CIs, and per-item logs in `data/results/evaluation_summary.md` and `data/results/error_analysis.csv`):

- **Chosen Hybrid System (`Qwen2.5-3B-Instruct + Verifier + Loop`, `balanced`) meets all AHCT targets simultaneously**:
  - **Action Recall**: `18/19 = 94.7%` (target `>= 90%`)
  - **Deadline Recall**: `14/15 = 93.3%` (target `>= 90%`; jumps from `40.0%` raw LLM and `66.7%` Concept A via bidirectional Concept A cue recovery)
  - **No-Deadline Specificity**: `11/12 = 91.7%` (target `>= 90%`)
  - **Wrong / Invented Deadlines**: `1` across 27 letters (target `<= 1`; `0` under `strict` threshold at `80.0%` recall)
  - **"Not sure" Abstention Rate**: `1/27 = 3.7%` (target `<= 20%`)
  - **Readability (`R2`)**: Mean `22.2` words (`27/27 <= 80` words) and Mean **INFLESZ `71.7`** (*bastante fácil*, target `>= 65`, up from `52.06` in the original letters)
- **Model & Domain Comparison (`Salamandra-2B-instruct` vs `Qwen2.5-3B-Instruct`)**:
  - On structured 9-field JSON extraction over complex administrative letters, `Salamandra-2B` (`2B` params) achieves `47.4%` action recall and `5` raw wrong/invented deadlines; adding our Verifier Gate cuts its wrong deadlines from `5` to `1` (`91.7%` specificity) while routing `40.7%` to `"Not sure"`.
  - Conversely, on pure Spanish medical sentence simplification (`ClaraMed`, `n=12`), `Salamandra-2B` achieves higher lexical SARI (`36.60` vs `20.13`) because `Qwen2.5-3B` compresses more aggressively (`11.8` mean words, lifting `ClaraMed` INFLESZ from `31.0` to `60.4` vs Salamandra's `42.4`).
  - On the separate harder-conditions stress set (`data/stress_test_set.json`, `is_synthetic=True`), `Qwen2.5-3B + Verifier` achieves `0` wrong/invented deadlines across all four conditions (`catalan_r4` INFLESZ `82.6`, `email_eml` INFLESZ `82.8`, `noisy_ocr` `72.4`, and `synthetic_multidate_ley39` `100%` recall).
