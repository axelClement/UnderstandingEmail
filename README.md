# Understanding Important Mail & Email (`UnderstandingEmail`)

**Assistive & Health-Care Technology (AHCT) — FIB-UPC, MAI 2026–2027**  
**Red Group:** Emre, Sune, Sabin, Axel, Guillaume

An accessible, 100% local reading assistant designed for older adults (60+) with Mild Cognitive Impairment (MCI) living independently in Spain. Given a complex healthcare or government letter or email (`.txt`, `.eml`, `.pdf`, or pasted text), the system outputs a plain-language **three-question card** in **Spanish** (Must) or **Catalan** (Should `R4`), verifies every extracted deadline against the original text to prevent hallucinations, and reads the card aloud offline (`R5`).

---

## Key Features & Safety Controls

- **Three-Question Plain-Language Card (`R1`, `R2`)**:
  1. *¿De qué trata?* — Short plain-language summary (`<= 80` words, one sentence per line, targeting **INFLESZ >= 65** / *bastante fácil*).
  2. *¿Qué debo hacer?* — Clear required action (or explicit confirmation when no action is needed).
  3. *¿Hasta cuándo o en qué plazo?* — Verified deadline or explicit **"No estoy seguro / No n'estic segur"** warning when uncertain.
- **Zero-Hallucination Grounding Gate (`K1`, `K7`)**: Deterministic post-LLM verifier (`src/verifier.py`) rejects ungrounded numbers/dates, blocks computed calendar dates on relative deadlines (`K7`), and catches programme-exit intervals and optional appeal-window traps (`1 mes` / `2 meses`).
- **100% Local Privacy (`R3`, GDPR Art. 9)**: All `.txt`, `.eml`, and `.pdf` uploads are parsed strictly in RAM (never written to disk), and `src/llm_backends.py` raises `PrivacyViolationError` on any non-loopback host (`localhost` / `127.0.0.1` only).
- **EU AI Act & ISO 14971 Controls (`K6`, `R7`)**: Permanent local-AI disclosure banner, non-medical/legal advice notice, and verbatim original-sentence citation box displayed beside every explanation.
- **Accessible Web UI & Offline Read-Aloud (`R5`)**: High-contrast WCAG 2.2 AA Streamlit interface with adjustable font size (`20 px` / `24 px`), Spanish/Catalan switcher (`R4`), and offline browser `speechSynthesis` (`< 60 s`). *(Note: R6 automatic `.ics` calendar export is intentionally omitted per Risk `K7` because relative legal deadlines cannot be converted safely into dates without arrival date and holiday calendars.)*

---

## Quick Installation Guide

> **Offline Mode works immediately** with Concept D plain-language templates + Concept A rules even before installing Ollama. For full local LLM inference (`Qwen2.5-3B-Instruct` and `Salamandra-2B-Instruct`), install [Ollama](https://ollama.com/download).

### 1. Clone & Set Up Python 3.11+ Environment

**Windows (PowerShell):**
```powershell
git clone https://github.com/axelClement/UnderstandingEmail.git
cd UnderstandingEmail

py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install --upgrade pip
pip install -r requirements.txt
```

**macOS / Linux:**
```bash
git clone https://github.com/axelClement/UnderstandingEmail.git
cd UnderstandingEmail

python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

### 2. Pull Local Models via Ollama (Recommended)

After installing [Ollama](https://ollama.com/download) (~3.3 GB total for both quantized models):

**Windows (PowerShell):**
```powershell
.\scripts\setup_ollama_models.ps1
```

**macOS / Linux:**
```bash
bash scripts/setup_ollama_models.sh
```

Or manually:
```bash
ollama pull qwen2.5:3b
ollama create salamandra-2b -f Modelfile.salamandra
```

*(Optional CPU-only standalone alternative without Ollama on Windows: run `.\scripts\setup_local_gguf.ps1` to download `llama-server.exe` (~25 MB) and both Q4_K_M GGUF weights into `models/`, then start `.\models\bin\llama-server.exe -m .\models\qwen2.5-3b-instruct-q4_k_m.gguf --host 127.0.0.1 --port 8080 -c 4096` and select `llama-server (GGUF local)` in the app sidebar or pass `--backend llama-server` to `cli.py` / `scripts/evaluate.py`.)*

---

## How to Test & Run

### Launch the Accessible Web UI
```bash
streamlit run app.py
```
Built-in test samples are ready to select inside the UI (`data/sample_inputs/`): Spanish screening kit letter, programme-exit age trap, BOE `subsanación` notice, forwarded `.eml` municipal tax email, and Catalan municipal notice (`R4`).

### Run from the Command Line (`cli.py`)
```bash
# Auto-detects Ollama or llama-server on localhost, or falls back with --backend offline
python cli.py --file data/sample_inputs/sample_ibi_email.eml
python cli.py --file data/sample_inputs/sample_boe_notice.pdf
python cli.py --file data/sample_inputs/sample_catalan_notice_ca.txt --lang ca
```

### Rebuild Datasets & Download External Simplification Corpora
The repo already includes the 27-letter public test set (`data/letter_test_set.json`), 10 harder-condition stress items (`data/stress_test_set.json`), and the 62-item simplification benchmark (`data/simplification_benchmark.json`). To rebuild from source and cache raw corpora (`ClaraMed`, `SomosNLP lenguaje-claro`, `LengClaro2023`, and gated `ClearSim` if `HF_TOKEN` is set):
```bash
python scripts/build_datasets.py --download-external
```

### Two-Rater Annotation & Agreement (`Final Report Sec. 3.2`)
```bash
# Export blind CSV sheets for two independent raters
python scripts/annotate_letters.py --export-sheets

# Compute exact agreement, Cohen's kappa, and Wilson 95% CI
python scripts/annotate_letters.py --compute-agreement rater_a.csv rater_b.csv
```

### Run the Full Evaluation Suite (`Final Report Sec. 3–6`)
```bash
# 1. Run and cache Salamandra-2B-instruct via local Ollama
python scripts/evaluate.py --run-model salamandra-2b --backend ollama

# 2. Run and cache Qwen2.5-3B-Instruct via local Ollama and compile all tables
python scripts/evaluate.py --run-model qwen2.5-3b --model-name qwen2.5:3b --backend ollama --compile-report
```
This writes `data/results/evaluation_summary.md`, `data/results/evaluation_metrics.json`, and `data/results/error_analysis.csv` (including Section 4.3/5.3 threshold trade-offs, Section 4.4 per-group breakdown, SARI/INFLESZ simplification scores, and Section 6.2 stress tests).

### Run Automated Tests
```bash
pytest tests/ -v
```

---

## Measured Evaluation Results (`n=27` Public Letters)

Continuity check on Report 1's 17 initial letters (`in_report1_17=True`) matches the preliminary report findings:
- Original mean INFLESZ: `54.42` (`BOE-B-2012-11817` = `32.96`)
- Concept A Tier 1 (calendar dates): `0/8 TP, 0/9 FP`
- Concept A Tier 2 (any duration): `8/8 TP, 5/9 FP`
- Concept A Tier 3 (deadline cues): `8/8 TP, 2/9 FP`

Full 27-letter public test set (`16` Andalusian screening letters + `11` BOE notices; full Wilson CIs, threshold trade-offs, SARI simplification scores, and stress tests in [data/results/evaluation_summary.md](data/results/evaluation_summary.md)):

| System | Action Recall | Deadline Recall | No-Deadline Spec. | Wrong/Invented Deadlines | "Not sure" Rate | Mean Words (`<=80`) | Mean INFLESZ (`>=65`) |
| :--- | :--- | :--- | :--- | :---: | :--- | :--- | :--- |
| Concept A (Tier 3 Rule Baseline) | `17/19 = 89.5%` | `10/15 = 66.7%` | `7/12 = 58.3%` | `10` | `0/27 = 0.0%` | N/A | N/A |
| Concept D Templates + Verifier (offline) | `17/19 = 89.5%` | `1/15 = 6.7%` | `12/12 = 100.0%` | `4` | `12/27 = 44.4%` | `23.5` (`27/27`) | `84.2` (`27/27`) |
| `Salamandra-2B-instruct` (raw) | `9/19 = 47.4%` | `5/15 = 33.3%` | `8/12 = 66.7%` | `5` | `0/27 = 0.0%` | `45.3` (`27/27`) | `64.1` (`10/27`) |
| `Salamandra-2B-instruct` + Verifier | `9/19 = 47.4%` | `5/15 = 33.3%` | `11/12 = 91.7%` | `1` | `11/27 = 40.7%` | `38.4` (`27/27`) | `67.5` (`14/27`) |
| `Qwen2.5-3B-Instruct` (raw) | `18/19 = 94.7%` | `6/15 = 40.0%` | `10/12 = 83.3%` | `2` | `0/27 = 0.0%` | `22.1` (`27/27`) | `69.8` (`18/27`) |
| **`Qwen2.5-3B-Instruct` + Verifier + Loop (Chosen)** | **`18/19 = 94.7%`** | **`14/15 = 93.3%`** | **`11/12 = 91.7%`** | **`1`** | **`1/27 = 3.7%`** | **`22.2` (`27/27`)** | **`71.7` (`21/27`)** |

---

## Repository Structure

```text
├── app.py                        # Accessible Streamlit UI (ES/CA, .txt/.eml/.pdf, Read-Aloud R5)
├── cli.py                        # Command-line analyzer
├── Modelfile.salamandra          # Clean ChatML Ollama Modelfile for Salamandra-2B-Instruct
├── requirements.txt              # Lightweight CPU-friendly dependencies
├── docs/
│   └── RESEARCH_AND_SOLUTIONS.md # Literature, AHCT course alignment, dataset & regulatory analysis
├── src/
│   ├── baseline_rules.py         # Concept A 3-tier regex & action baseline
│   ├── llm_backends.py           # Loopback-only Ollama & llama-server clients (R3)
│   ├── parsers.py                # In-memory .txt / .eml / .pdf parsers (Sec. 5.4 scan guard)
│   ├── pipeline.py               # Extraction -> Verifier -> Readability Loop -> OutputCard
│   ├── prompts.py                # Bilingual ES/CA Lectura Fácil & anti-trap prompts
│   ├── readability.py            # INFLESZ (textstat Szigriszt-Pazos) & SARI metrics
│   ├── schemas.py                # Pydantic schemas & PrivacyViolationError / UnreadableInputError
│   ├── templates_fallback.py     # Concept D plain-language templates
│   └── verifier.py               # Grounding Gate, K7 date guard, & 3 tunable thresholds
├── scripts/
│   ├── annotate_letters.py       # Blind two-rater CSV export + Cohen's kappa / Wilson CI
│   ├── build_datasets.py         # Reproducible builder for public letters, stress set, & HF corpora
│   ├── evaluate.py               # Full Final Report Sec. 3-6 benchmark runner
│   ├── setup_local_gguf.ps1      # Standalone Windows CPU GGUF + llama-server downloader
│   ├── setup_ollama_models.ps1   # Windows Ollama model setup helper
│   └── setup_ollama_models.sh    # macOS/Linux Ollama model setup helper
├── data/
│   ├── letter_test_set.json      # 27 public Spanish letters (PII-free, test-only)
│   ├── stress_test_set.json      # 10 stress items (Catalan R4, .eml, OCR, synthetic Ley 39/2015)
│   ├── simplification_benchmark.json # 62 stratified items (ClaraMed, SomosNLP, LengClaro2023)
│   ├── annotations/              # Blank blind CSV sheets for two-rater evaluation
│   ├── results/                  # evaluation_summary.md, evaluation_metrics.json, error_analysis.csv
│   └── sample_inputs/            # Ready-to-test .txt, .eml, and .pdf files
└── tests/
    └── test_pipeline.py          # Automated pytest suite
```

For full technical research, dataset licensing/gaps, and AHCT regulatory analysis (GDPR Art. 9, EU MDR 2017/745, EU AI Act, ISO 14971), see [docs/RESEARCH_AND_SOLUTIONS.md](docs/RESEARCH_AND_SOLUTIONS.md).
