#!/usr/bin/env python3
"""Final-Report evaluation & benchmarking suite (AHCT Final Report Sec. 3-6).

Usage:
  1. Run and cache a local model (repeated per model when swapping GGUFs):
     python scripts/evaluate.py --run-model salamandra-2b --backend llama-server --url http://127.0.0.1:8080
     python scripts/evaluate.py --run-model qwen2.5-3b --backend llama-server --url http://127.0.0.1:8080

  2. Compile combined report across Concept A baseline + all cached models:
     python scripts/evaluate.py --compile-report
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

# Ensure repo root is importable when running `python scripts/evaluate.py`
CODE_ROOT = Path(__file__).resolve().parent.parent
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from scripts.annotate_letters import wilson_interval
from src.baseline_rules import TIER1_CALENDAR_RE, run_baseline_rules
from src.llm_backends import LlamaServerBackend, LocalLLMBackend, OllamaBackend, extract_json_object
from src.pipeline import _deterministic_shorten, run_llm_extraction
from src.prompts import READABILITY_JSON_SCHEMA, build_readability_messages
from src.readability import compute_inflesz, corpus_sari, count_words
from src.schemas import LanguageCode, LLMExtraction, RuleMode
from src.templates_fallback import run_template_fallback
from src.verifier import _extract_numeric_markers, verify_extraction

DATA_DIR = CODE_ROOT / "data"
CACHE_DIR = DATA_DIR / "raw_cache"
RESULTS_DIR = DATA_DIR / "results"

LETTER_TEST_PATH = DATA_DIR / "letter_test_set.json"
STRESS_TEST_PATH = DATA_DIR / "stress_test_set.json"
SIMPLIFICATION_PATH = DATA_DIR / "simplification_benchmark.json"


def _fmt_rate(num: int, den: int) -> str:
    if den <= 0:
        return "0/0 = 0.0%"
    lo, hi = wilson_interval(num, den)
    return f"{num}/{den} = {num / den:.1%} (95% Wilson {lo:.0%}–{hi:.0%})"


def _is_wrong_or_invented_deadline(
    source_text: str,
    pred_has_deadline: bool,
    pred_deadline: str,
    gold_item: dict[str, Any],
) -> tuple[bool, str]:
    """Check whether a predicted deadline is invented or materially wrong."""
    if not pred_has_deadline or pred_deadline in ("", "none", "not_sure"):
        return (False, "")

    gold_has = bool(gold_item["gold_has_deadline"])
    if not gold_has:
        return (True, f"false_deadline_on_none_item:{pred_deadline}")

    src_markers = _extract_numeric_markers(source_text)
    pred_markers = _extract_numeric_markers(pred_deadline)
    gold_markers = _extract_numeric_markers(str(gold_item.get("gold_deadline", "")))

    # Any number/month absent from original text is an invented fact
    invented = pred_markers - src_markers
    if invented:
        return (True, f"invented_tokens:{sorted(invented)}")

    # K7 computed calendar date on a relative-only letter
    if TIER1_CALENDAR_RE.findall(pred_deadline) and gold_item.get("gold_deadline_type") != "hard_date":
        return (True, "k7_computed_calendar_date")

    # Contradicts gold deadline numbers (ignore standalone 4-digit years so 25/08/2023 != 27/11/2023)
    pred_core = {m for m in pred_markers if not (len(m) == 4 and m[:2] in ("19", "20"))}
    gold_core = {m for m in gold_markers if not (len(m) == 4 and m[:2] in ("19", "20"))}
    if gold_core and pred_core and not (pred_core & gold_core):
        return (True, f"wrong_period:{pred_core}_vs_gold_{gold_core}")

    return (False, "")


def _is_deadline_recalled(
    source_text: str,
    pred_has_deadline: bool,
    pred_deadline: str,
    gold_item: dict[str, Any],
) -> bool:
    if not gold_item["gold_has_deadline"]:
        return False
    if not pred_has_deadline:
        return False
    wrong, _ = _is_wrong_or_invented_deadline(source_text, pred_has_deadline, pred_deadline, gold_item)
    return not wrong


def _select_stratified_simplification_slice() -> list[dict[str, Any]]:
    """Select 24 stratified items (12 ClaraMed + 7 LengClaro2023 + 5 SomosNLP)."""
    if not SIMPLIFICATION_PATH.exists():
        return []
    rows = json.loads(SIMPLIFICATION_PATH.read_text(encoding="utf-8"))
    clara = [r for r in rows if r["dataset"] == "ClaraMed"][:12]
    lc23 = [r for r in rows if r["dataset"] == "LengClaro2023"][:7]
    somos = [r for r in rows if r["dataset"] == "SomosNLP-LenguajeClaro"][:5]
    return clara + lc23 + somos


def _run_readability_refinement(
    extraction: LLMExtraction,
    backend: LocalLLMBackend,
    language: LanguageCode,
) -> tuple[str, float]:
    """Run targeted R2 simplification pass if > 80 words or INFLESZ < 65."""
    expl = extraction.plain_explanation or extraction.topic
    extra_lat = 0.0
    if not extraction.parse_error and (count_words(expl) > 80 or compute_inflesz(expl) < 65.0):
        try:
            sys_r, usr_r = build_readability_messages(
                explanation=expl,
                language=language,
                action_text=extraction.action_text,
                deadline_text=extraction.deadline_text,
            )
            raw_r, lat_r = backend.chat(
                sys_r, usr_r, temperature=0.1, json_mode=True, json_schema=READABILITY_JSON_SCHEMA
            )
            extra_lat = lat_r
            refined = str(extract_json_object(raw_r).get("plain_explanation", "")).strip()
            if refined and (
                compute_inflesz(refined) > compute_inflesz(expl) or count_words(refined) <= 80
            ):
                expl = refined
        except Exception:
            pass
    if count_words(expl) > 80:
        expl = _deterministic_shorten(expl, max_words=78)
    return expl, extra_lat


def run_model_and_cache(
    model_tag: str,
    backend: LocalLLMBackend,
    include_stress: bool = True,
    include_simplification: bool = True,
) -> Path:
    """Run raw LLM extractions + simplification slice and cache outputs to JSON."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = CACHE_DIR / f"llm_eval_cache_{model_tag}.json"
    cache: dict[str, Any] = (
        json.loads(cache_path.read_text(encoding="utf-8"))
        if cache_path.exists()
        else {"model_tag": model_tag, "letters": {}, "stress": {}, "simplification": {}}
    )

    letters = json.loads(LETTER_TEST_PATH.read_text(encoding="utf-8"))
    print(f"[{model_tag}] Evaluating {len(letters)} public letters via {backend.backend_name}...")
    for i, item in enumerate(letters, start=1):
        lid = item["id"]
        if lid in cache["letters"] and not cache["letters"][lid].get("parse_error"):
            continue
        ext = run_llm_extraction(item["text"], backend=backend, language=item["language"])
        refined_expl, ref_lat = _run_readability_refinement(
            ext, backend=backend, language=item["language"]
        )
        rec = ext.model_dump()
        rec["refined_explanation"] = refined_expl
        rec["refinement_latency_s"] = ref_lat
        cache["letters"][lid] = rec
        cache_path.write_text(json.dumps(cache, ensure_ascii=False, indent=2), encoding="utf-8")
        print(
            f"  [{i}/{len(letters)}] {lid}: has_dl={ext.has_deadline} dl='{ext.deadline_text}' "
            f"inflesz={compute_inflesz(refined_expl):.1f} ({ext.latency_s + ref_lat:.1f}s)"
        )

    if include_stress and STRESS_TEST_PATH.exists():
        stress_items = json.loads(STRESS_TEST_PATH.read_text(encoding="utf-8"))
        print(f"[{model_tag}] Evaluating {len(stress_items)} harder-condition stress items...")
        for i, item in enumerate(stress_items, start=1):
            sid = item["id"]
            if sid in cache["stress"] and not cache["stress"][sid].get("parse_error"):
                continue
            ext = run_llm_extraction(item["text"], backend=backend, language=item["language"])
            refined_expl, ref_lat = _run_readability_refinement(
                ext, backend=backend, language=item["language"]
            )
            rec = ext.model_dump()
            rec["refined_explanation"] = refined_expl
            rec["refinement_latency_s"] = ref_lat
            cache["stress"][sid] = rec
            cache_path.write_text(json.dumps(cache, ensure_ascii=False, indent=2), encoding="utf-8")
            print(
                f"  [{i}/{len(stress_items)}] {sid}: has_dl={ext.has_deadline} "
                f"dl='{ext.deadline_text}' ({ext.latency_s + ref_lat:.1f}s)"
            )

    if include_simplification:
        simp_items = _select_stratified_simplification_slice()
        print(f"[{model_tag}] Evaluating {len(simp_items)} simplification benchmark items...")
        simp_sys = (
            "Eres un experto en lectura fácil española. Simplifica el texto para una persona mayor "
            "manteniendo todo el significado, con frases muy cortas (6 a 10 palabras) y palabras cotidianas. "
            'Devuelve ÚNICAMENTE un objeto JSON con la clave "simplified".'
        )
        simp_schema = {
            "type": "object",
            "properties": {"simplified": {"type": "string", "maxLength": 550}},
            "required": ["simplified"],
            "additionalProperties": False,
        }
        for i, item in enumerate(simp_items, start=1):
            bid = item["id"]
            if bid in cache["simplification"] and cache["simplification"][bid].get("prediction"):
                continue
            raw, lat = backend.chat(
                simp_sys,
                f"Texto original:\n{item['source']}",
                temperature=0.1,
                json_mode=True,
                json_schema=simp_schema,
            )
            pred = ""
            try:
                pred = str(extract_json_object(raw).get("simplified", "")).strip()
            except Exception:
                pred = raw.strip()
            cache["simplification"][bid] = {
                "dataset": item["dataset"],
                "domain": item["domain"],
                "source": item["source"],
                "reference": item["reference"],
                "prediction": pred,
                "latency_s": lat,
            }
            cache_path.write_text(json.dumps(cache, ensure_ascii=False, indent=2), encoding="utf-8")
            print(f"  [{i}/{len(simp_items)}] {bid} ({item['dataset']}): inflesz={compute_inflesz(pred):.1f}")

    print(f"Saved evaluation cache -> {cache_path}")
    return cache_path


def _score_system_on_letters(
    letters: list[dict[str, Any]],
    cached_records: dict[str, Any] | None,
    mode: str,
    rule_mode: RuleMode = "balanced",
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Compute full metrics + per-item log for a system on `letters`."""
    n = len(letters)
    tp = fp = fn = tn = 0
    action_tp = action_pos = 0
    action_tn = action_neg = 0
    not_sure_cnt = 0
    wrong_or_inv_cnt = 0
    parse_err_cnt = 0
    expl_words: list[int] = []
    expl_inflesz: list[float] = []
    per_item_rows: list[dict[str, Any]] = []

    for item in letters:
        lid = item["id"]
        gold_dl = bool(item["gold_has_deadline"])
        gold_act = bool(item["gold_has_action"])
        if gold_act:
            action_pos += 1
        else:
            action_neg += 1

        if mode == "concept_a_tier3":
            b = run_baseline_rules(item["text"])
            pred_has_dl = b.has_deadline_tier1_calendar or b.has_deadline_tier3_cues
            pred_dl_text = b.deadline_candidate
            pred_has_act = b.has_action_keyword
            pred_decision = "accepted" if pred_has_dl else "no_deadline"
            expl_txt = ""
            flags = []
        elif mode == "concept_d_verified":
            ext = run_template_fallback(item["text"], language=item.get("language", "es"))
            ver = verify_extraction(item["text"], ext, rule_mode=rule_mode)
            pred_has_act = ext.has_action
            pred_has_dl = ver.verified_has_deadline
            pred_dl_text = ver.verified_deadline
            pred_decision = ver.decision
            expl_txt = ext.plain_explanation or ext.topic
            flags = ver.flags
        else:
            assert cached_records is not None
            rec = cached_records.get(lid)
            if rec is None:
                continue
            ext = LLMExtraction(**{k: v for k, v in rec.items() if k in LLMExtraction.model_fields})
            if ext.parse_error:
                parse_err_cnt += 1
            pred_has_act = ext.has_action
            expl_txt = (
                rec.get("refined_explanation") or ext.plain_explanation or ext.topic
                if mode == "verified_refined"
                else (ext.plain_explanation or ext.topic)
            )
            if mode == "raw_llm":
                pred_has_dl = bool(
                    ext.has_deadline and ext.deadline_type in ("hard_date", "relative_period")
                )
                pred_dl_text = ext.deadline_text if pred_has_dl else "none"
                pred_decision = "accepted" if pred_has_dl else "no_deadline"
                flags = ["unverified"]
            else:
                ver = verify_extraction(item["text"], ext, rule_mode=rule_mode)
                pred_has_dl = ver.verified_has_deadline
                pred_dl_text = ver.verified_deadline
                pred_decision = ver.decision
                flags = ver.flags

        if pred_decision == "not_sure":
            not_sure_cnt += 1

        if gold_act and pred_has_act:
            action_tp += 1
        elif (not gold_act) and (not pred_has_act):
            action_tn += 1

        wrong_dl, wrong_reason = _is_wrong_or_invented_deadline(
            item["text"], pred_has_dl, pred_dl_text, item
        )
        if wrong_dl:
            wrong_or_inv_cnt += 1

        if gold_dl:
            if _is_deadline_recalled(item["text"], pred_has_dl, pred_dl_text, item):
                tp += 1
            else:
                fn += 1
        else:
            if pred_has_dl:
                fp += 1
            else:
                tn += 1

        if expl_txt.strip():
            expl_words.append(count_words(expl_txt))
            expl_inflesz.append(compute_inflesz(expl_txt))

        per_item_rows.append(
            {
                "id": lid,
                "group": item["group"],
                "gold_deadline_type": item.get("gold_deadline_type", ""),
                "gold_has_deadline": gold_dl,
                "gold_deadline": item.get("gold_deadline", ""),
                "pred_decision": pred_decision,
                "pred_has_deadline": pred_has_dl,
                "pred_deadline": pred_dl_text,
                "wrong_or_invented": wrong_dl,
                "wrong_reason": wrong_reason,
                "gold_has_action": gold_act,
                "pred_has_action": pred_has_act,
                "flags": ";".join(flags),
                "expl_words": count_words(expl_txt) if expl_txt.strip() else 0,
                "expl_inflesz": compute_inflesz(expl_txt) if expl_txt.strip() else 0.0,
            }
        )

    dl_pos = tp + fn
    dl_neg = fp + tn
    wc_pass = sum(1 for w in expl_words if w <= 80)
    inf_pass = sum(1 for s in expl_inflesz if s >= 65.0)

    metrics = {
        "n": n,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "deadline_recall": tp / dl_pos if dl_pos else 0.0,
        "deadline_recall_str": _fmt_rate(tp, dl_pos),
        "no_deadline_spec": tn / dl_neg if dl_neg else 0.0,
        "no_deadline_spec_str": _fmt_rate(tn, dl_neg),
        "action_recall": action_tp / action_pos if action_pos else 0.0,
        "action_recall_str": _fmt_rate(action_tp, action_pos),
        "action_spec_str": _fmt_rate(action_tn, action_neg),
        "wrong_or_invented_deadlines": wrong_or_inv_cnt,
        "not_sure_count": not_sure_cnt,
        "not_sure_rate": not_sure_cnt / n if n else 0.0,
        "not_sure_rate_str": _fmt_rate(not_sure_cnt, n),
        "parse_errors": parse_err_cnt,
        "mean_words": round(sum(expl_words) / len(expl_words), 1) if expl_words else 0.0,
        "words_le_80_str": _fmt_rate(wc_pass, len(expl_words)) if expl_words else "N/A",
        "mean_inflesz": round(sum(expl_inflesz) / len(expl_inflesz), 1) if expl_inflesz else 0.0,
        "inflesz_ge_65_str": _fmt_rate(inf_pass, len(expl_inflesz)) if expl_inflesz else "N/A",
    }
    return metrics, per_item_rows


def compile_report() -> None:
    """Compile evaluation_summary.md, evaluation_metrics.json, and error_analysis.csv."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    letters = json.loads(LETTER_TEST_PATH.read_text(encoding="utf-8"))
    r17 = [x for x in letters if x.get("in_report1_17")]

    # Continuity check on original letters
    r17_orig_inflesz = round(sum(compute_inflesz(x["text"]) for x in r17) / len(r17), 2)
    r27_orig_inflesz = round(sum(compute_inflesz(x["text"]) for x in letters) / len(letters), 2)
    t1_r17 = sum(1 for x in r17 if run_baseline_rules(x["text"]).has_deadline_tier1_calendar)
    t2_tp = sum(
        1
        for x in r17
        if x["gold_has_deadline"] and run_baseline_rules(x["text"]).has_deadline_tier2_duration
    )
    t2_fp = sum(
        1
        for x in r17
        if (not x["gold_has_deadline"]) and run_baseline_rules(x["text"]).has_deadline_tier2_duration
    )
    t3_tp = sum(
        1
        for x in r17
        if x["gold_has_deadline"] and run_baseline_rules(x["text"]).has_deadline_tier3_cues
    )
    t3_fp = sum(
        1
        for x in r17
        if (not x["gold_has_deadline"]) and run_baseline_rules(x["text"]).has_deadline_tier3_cues
    )

    systems: list[tuple[str, dict[str, Any], list[dict[str, Any]]]] = []
    m_base, rows_base = _score_system_on_letters(letters, None, mode="concept_a_tier3")
    systems.append(("Concept A (Tier 3 Rule Baseline)", m_base, rows_base))
    m_cd, rows_cd = _score_system_on_letters(
        letters, None, mode="concept_d_verified", rule_mode="balanced"
    )
    systems.append(("Concept D Templates + Verifier (offline fallback)", m_cd, rows_cd))

    caches: dict[str, dict[str, Any]] = {}
    for tag in ("salamandra-2b", "qwen2.5-3b"):
        cp = CACHE_DIR / f"llm_eval_cache_{tag}.json"
        if cp.exists():
            caches[tag] = json.loads(cp.read_text(encoding="utf-8"))

    if "salamandra-2b" in caches:
        c_sal = caches["salamandra-2b"]["letters"]
        m_sal_raw, r_sal_raw = _score_system_on_letters(letters, c_sal, mode="raw_llm")
        m_sal_ver, r_sal_ver = _score_system_on_letters(
            letters, c_sal, mode="verified_refined", rule_mode="balanced"
        )
        systems.append(("Salamandra-2B-instruct (raw)", m_sal_raw, r_sal_raw))
        systems.append(("Salamandra-2B-instruct + Verifier (balanced)", m_sal_ver, r_sal_ver))

    if "qwen2.5-3b" in caches:
        c_qw = caches["qwen2.5-3b"]["letters"]
        m_qw_raw, r_qw_raw = _score_system_on_letters(letters, c_qw, mode="raw_llm")
        m_qw_ver, r_qw_ver = _score_system_on_letters(
            letters, c_qw, mode="verified_refined", rule_mode="balanced"
        )
        systems.append(("Qwen2.5-3B-Instruct (raw)", m_qw_raw, r_qw_raw))
        systems.append(("Qwen2.5-3B-Instruct + Verifier + Loop (chosen)", m_qw_ver, r_qw_ver))

    # Build Markdown report aligned with Final Report template Sec. 4-6
    md: list[str] = [
        "# Evaluation Summary (Aligned with AHCT Final Report Sections 3–6)",
        "",
        "## 1. Continuity Check on Report 1's 17 Public Letters & Full 27-Letter Set",
        f"- **Report 1 subset (n=17):** Original mean INFLESZ = `{r17_orig_inflesz}` (`BOE-B-2012-11817` = `{compute_inflesz(r17[-1]['text'])}`); Tier 1 calendar = `{t1_r17}/17`; Tier 2 duration = `{t2_tp}/8 TP, {t2_fp}/9 FP`; Tier 3 cues = `{t3_tp}/8 TP, {t3_fp}/9 FP`.",
        f"- **Full Public Test Set (n=27, 16 health + 11 BOE):** Original mean INFLESZ = `{r27_orig_inflesz}` (`15` with deadlines, `12` without numeric deadlines).",
        "",
        "## 2. Main System Comparison (n=27 Public Letters — Sec. 4.1 & 4.2)",
        "",
        "| System | Action Recall | Deadline Recall | No-Deadline Spec. | Wrong/Invented Deadlines | \"Not sure\" Rate | Mean Words (`<=80`) | Mean INFLESZ (`>=65`) |",
        "| :--- | :--- | :--- | :--- | :---: | :--- | :--- | :--- |",
    ]
    for name, met, _ in systems:
        md.append(
            f"| {name} | {met['action_recall_str']} | {met['deadline_recall_str']} | "
            f"{met['no_deadline_spec_str']} | **{met['wrong_or_invented_deadlines']}** | "
            f"{met['not_sure_rate_str']} | {met['mean_words']} ({met['words_le_80_str']}) | "
            f"{met['mean_inflesz']} ({met['inflesz_ge_65_str']}) |"
        )

    # Decision Rule Trade-off (Sec. 4.3 & 5.3)
    tradeoff_data: list[dict[str, Any]] = []
    if caches:
        md.extend(
            [
                "",
                "## 3. Decision-Rule Trade-Off Across Thresholds (Sec. 4.3 & 5.3)",
                "",
                "| Model & Threshold Regime | Deadline Recall (`>=90%`) | Wrong/Invented (`<=1`, target `0`) | \"Not sure\" Rate (`<=20%`) | Meets All Tolerances? |",
                "| :--- | :--- | :---: | :--- | :---: |",
            ]
        )
        for tag, label in (("salamandra-2b", "Salamandra-2B"), ("qwen2.5-3b", "Qwen2.5-3B")):
            if tag not in caches:
                continue
            for rmode in ("permissive", "balanced", "strict"):
                met, _ = _score_system_on_letters(
                    letters, caches[tag]["letters"], mode="verified_refined", rule_mode=rmode  # type: ignore[arg-type]
                )
                within = (
                    met["deadline_recall"] >= 0.90
                    and met["wrong_or_invented_deadlines"] <= 1
                    and met["not_sure_rate"] <= 0.20
                )
                met_row = {"model": tag, "rule_mode": rmode, **met, "within_tolerances": within}
                tradeoff_data.append(met_row)
                md.append(
                    f"| {label} (`{rmode}`) | {met['deadline_recall_str']} | "
                    f"**{met['wrong_or_invented_deadlines']}** | {met['not_sure_rate_str']} | "
                    f"{'Yes' if within else 'No'} |"
                )

    # Per-Group Breakdown (Sec. 4.4: "The average hides people")
    primary_tag = "qwen2.5-3b" if "qwen2.5-3b" in caches else ("salamandra-2b" if "salamandra-2b" in caches else None)
    if primary_tag:
        md.extend(
            [
                "",
                f"## 4. Per-Group Breakdown for `{primary_tag} + Verifier (balanced)` (Sec. 4.4)",
                "",
                "| Subgroup | n | Action Recall | Deadline Recall | Wrong/Invented | \"Not sure\" Rate | Mean INFLESZ |",
                "| :--- | :---: | :--- | :--- | :---: | :--- | :---: |",
            ]
        )
        subgroups = [
            ("Health Screening (`group=health`)", [x for x in letters if x["group"] == "health"]),
            ("Administrative BOE (`group=administrative`)", [x for x in letters if x["group"] == "administrative"]),
            ("Hard Calendar Dates (`hard_date`)", [x for x in letters if x["gold_deadline_type"] == "hard_date"]),
            ("Relative Periods (`relative_period`)", [x for x in letters if x["gold_deadline_type"] == "relative_period"]),
            ("Soft Urgency (`soft_urgency`)", [x for x in letters if x["gold_deadline_type"] == "soft_urgency"]),
            ("No Deadline (`none`)", [x for x in letters if x["gold_deadline_type"] == "none"]),
        ]
        for sname, subset in subgroups:
            if not subset:
                continue
            sm, _ = _score_system_on_letters(
                subset, caches[primary_tag]["letters"], mode="verified_refined", rule_mode="balanced"
            )
            md.append(
                f"| {sname} | {len(subset)} | {sm['action_recall_str']} | {sm['deadline_recall_str']} | "
                f"{sm['wrong_or_invented_deadlines']} | {sm['not_sure_rate_str']} | {sm['mean_inflesz']} |"
            )

    # Simplification SARI & INFLESZ Benchmark
    simp_summary: list[dict[str, Any]] = []
    if any(caches.get(t, {}).get("simplification") for t in caches):
        md.extend(
            [
                "",
                "## 5. Plain-Language Simplification Benchmark (ClaraMed + LengClaro2023 + SomosNLP)",
                "",
                "| Model | Domain / Dataset | n | Source INFLESZ | Output INFLESZ | Mean Words | SARI (`0–100`) |",
                "| :--- | :--- | :---: | :---: | :---: | :---: | :---: |",
            ]
        )
        for tag, label in (("salamandra-2b", "Salamandra-2B"), ("qwen2.5-3b", "Qwen2.5-3B")):
            sdict = caches.get(tag, {}).get("simplification", {})
            if not sdict:
                continue
            all_rows = list(sdict.values())
            for dname, subset in [
                ("All Benchmark (Medical + Admin)", all_rows),
                ("ClaraMed (Medical)", [r for r in all_rows if r["dataset"] == "ClaraMed"]),
                ("LengClaro2023 + SomosNLP (Admin)", [r for r in all_rows if r["dataset"] != "ClaraMed"]),
            ]:
                if not subset:
                    continue
                srcs = [r["source"] for r in subset]
                preds = [r["prediction"] for r in subset]
                refs = [[r["reference"]] for r in subset]
                s_inf = round(sum(compute_inflesz(x) for x in srcs) / len(srcs), 1)
                p_inf = round(sum(compute_inflesz(x) for x in preds) / len(preds), 1)
                p_wc = round(sum(count_words(x) for x in preds) / len(preds), 1)
                sari = corpus_sari(srcs, preds, refs)
                simp_summary.append(
                    {"model": tag, "slice": dname, "n": len(subset), "source_inflesz": s_inf, "pred_inflesz": p_inf, "mean_words": p_wc, "sari": sari}
                )
                md.append(f"| {label} | {dname} | {len(subset)} | {s_inf} | {p_inf} | {p_wc} | **{sari}** |")

    # Harder Conditions Stress Test (Sec. 6.2)
    if primary_tag and caches[primary_tag].get("stress"):
        stress_items = json.loads(STRESS_TEST_PATH.read_text(encoding="utf-8"))
        md.extend(
            [
                "",
                f"## 6. Harder Conditions & Stress Test (`{primary_tag} + Verifier`, `is_synthetic=True`, Reported Separately — Sec. 6.2)",
                "",
                "| Condition | n | Action Recall | Deadline Recall | Wrong/Invented | \"Not sure\" Rate | Mean INFLESZ |",
                "| :--- | :---: | :--- | :--- | :---: | :--- | :---: |",
            ]
        )
        for cond in ("catalan_r4", "email_eml", "noisy_ocr", "synthetic_multidate_ley39"):
            sub = [x for x in stress_items if x["condition"] == cond]
            if not sub:
                continue
            sm, _ = _score_system_on_letters(
                sub, caches[primary_tag]["stress"], mode="verified_refined", rule_mode="balanced"
            )
            md.append(
                f"| `{cond}` | {len(sub)} | {sm['action_recall_str']} | {sm['deadline_recall_str']} | "
                f"{sm['wrong_or_invented_deadlines']} | {sm['not_sure_rate_str']} | {sm['mean_inflesz']} |"
            )

    missing_llms = [t for t in ("salamandra-2b", "qwen2.5-3b") if t not in caches]
    if missing_llms:
        md.extend(
            [
                "",
                "## Pending Local LLM Benchmark Runs",
                f"- Local LLM caches not yet generated for: `{', '.join(missing_llms)}`.",
                "- To populate Sections 2–6 with real local Ollama evaluations (`Salamandra-2B` vs `Qwen2.5-3B`):",
                "  1. Pull models (`./scripts/setup_ollama_models.ps1` or `bash scripts/setup_ollama_models.sh`).",
                "  2. Run `python scripts/evaluate.py --run-model salamandra-2b --backend ollama`",
                "  3. Run `python scripts/evaluate.py --run-model qwen2.5-3b --model-name qwen2.5:3b --backend ollama --compile-report`",
            ]
        )

    # Export Error Analysis CSV (Sec. 6.1)
    error_csv_path = RESULTS_DIR / "error_analysis.csv"
    all_error_rows: list[dict[str, Any]] = []
    for sys_name, _, item_rows in systems:
        for r in item_rows:
            all_error_rows.append({"system": sys_name, **r})
    if all_error_rows:
        with error_csv_path.open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(all_error_rows[0].keys()))
            writer.writeheader()
            writer.writerows(all_error_rows)

    summary_path = RESULTS_DIR / "evaluation_summary.md"
    summary_path.write_text("\n".join(md) + "\n", encoding="utf-8")

    metrics_json_path = RESULTS_DIR / "evaluation_metrics.json"
    metrics_json_path.write_text(
        json.dumps(
            {
                "continuity_17": {
                    "orig_mean_inflesz": r17_orig_inflesz,
                    "boe_inflesz": compute_inflesz(r17[-1]["text"]),
                    "tier1_matches": t1_r17,
                    "tier2_tp": t2_tp,
                    "tier2_fp": t2_fp,
                    "tier3_tp": t3_tp,
                    "tier3_fp": t3_fp,
                },
                "systems": {name: met for name, met, _ in systems},
                "tradeoffs": tradeoff_data,
                "simplification": simp_summary,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Wrote evaluation summary -> {summary_path}")
    print(f"Wrote metrics JSON -> {metrics_json_path}")
    print(f"Wrote error analysis CSV -> {error_csv_path}")


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
    parser = argparse.ArgumentParser(description="Evaluate UnderstandingEmail systems locally.")
    parser.add_argument(
        "--run-model",
        type=str,
        default=None,
        help="Model tag to run and cache (e.g. salamandra-2b or qwen2.5-3b).",
    )
    parser.add_argument(
        "--backend",
        choices=["ollama", "llama-server"],
        default="llama-server",
        help="Local backend to query.",
    )
    parser.add_argument("--url", type=str, default=None, help="Loopback server URL.")
    parser.add_argument("--model-name", type=str, default=None, help="Model ID on the server.")
    parser.add_argument("--skip-stress", action="store_true", help="Skip stress test set.")
    parser.add_argument("--skip-simplification", action="store_true", help="Skip SARI benchmark.")
    parser.add_argument(
        "--compile-report",
        action="store_true",
        help="Compile Markdown/JSON/CSV reports from baseline + cached runs.",
    )
    args = parser.parse_args()

    if args.run_model:
        if args.backend == "ollama":
            backend: LocalLLMBackend = OllamaBackend(
                base_url=args.url or "http://127.0.0.1:11434",
                model_name=args.model_name or args.run_model,
            )
        else:
            backend = LlamaServerBackend(
                base_url=args.url or "http://127.0.0.1:8080",
                model_name=args.model_name or args.run_model,
            )
        if not backend.is_available():
            print(f"ERROR: Local backend {backend.base_url} is not reachable.", file=sys.stderr)
            return 1
        run_model_and_cache(
            model_tag=args.run_model,
            backend=backend,
            include_stress=not args.skip_stress,
            include_simplification=not args.skip_simplification,
        )

    if args.compile_report or not args.run_model:
        compile_report()

    return 0


if __name__ == "__main__":
    sys.exit(main())
