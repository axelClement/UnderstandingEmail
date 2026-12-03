"""End-to-end assistive reading pipeline (Concept A + Local LLM + Verifier + Readability)."""

from __future__ import annotations

import re

from src.baseline_rules import run_baseline_rules
from src.llm_backends import LocalLLMBackend, extract_json_object
from src.prompts import (
    EXTRACTION_JSON_SCHEMA,
    READABILITY_JSON_SCHEMA,
    build_extraction_messages,
    build_readability_messages,
)
from src.readability import compute_inflesz, count_words, inflesz_label, split_sentences
from src.schemas import (
    LanguageCode,
    LLMExtraction,
    OutputCard,
    RuleMode,
)
from src.templates_fallback import run_template_fallback
from src.verifier import verify_extraction

DISCLOSURE_ES = (
    "Texto simplificado por una IA local en tu equipo. "
    "No sustituye asesoramiento médico ni legal."
)
DISCLOSURE_CA = (
    "Text simplificat per una IA local al teu dispositiu. "
    "No substitueix l'assessorament mèdic ni legal."
)
FOOTER_ES = "Ante cualquier duda, consulte con su centro de salud u oficina correspondiente."
FOOTER_CA = "Davant qualsevol dubte, consulteu el vostre centre de salut o oficina corresponent."


def _format_one_sentence_per_line(text: str) -> list[str]:
    sents = split_sentences(text.replace("\n", " "))
    if not sents:
        return [text.strip()] if text.strip() else []
    return sents


def _deterministic_shorten(text: str, max_words: int = 75) -> str:
    """Keep sentences concise and <= max_words if an LLM rewrite still exceeds R2."""
    sents = _format_one_sentence_per_line(text)
    kept: list[str] = []
    running = 0
    for s in sents:
        wc = count_words(s)
        if kept and running + wc > max_words:
            break
        kept.append(s)
        running += wc
    return "\n".join(kept) if kept else text


def run_llm_extraction(
    text: str,
    backend: LocalLLMBackend,
    language: LanguageCode = "es",
) -> LLMExtraction:
    """Call local LLM once to extract structured fields and a plain explanation."""
    sys_p, usr_p = build_extraction_messages(text, language=language)
    raw, latency = backend.chat(
        sys_p, usr_p, temperature=0.1, json_mode=True, json_schema=EXTRACTION_JSON_SCHEMA
    )
    try:
        data = extract_json_object(raw)
        dl_type = str(data.get("deadline_type", "none")).strip()
        if dl_type not in ("hard_date", "relative_period", "soft_urgency", "none"):
            dl_type = "relative_period" if bool(data.get("has_deadline")) else "none"
        return LLMExtraction(
            topic=str(data.get("topic", "")).strip(),
            plain_explanation=str(data.get("plain_explanation", "")).strip(),
            has_action=bool(data.get("has_action", False)),
            action_text=str(data.get("action_text", "")).strip(),
            has_deadline=bool(data.get("has_deadline", False)),
            deadline_type=dl_type,  # type: ignore[arg-type]
            deadline_text=str(data.get("deadline_text", "none")).strip() or "none",
            source_sentence=str(data.get("source_sentence", "")).strip(),
            confidence_note=str(data.get("confidence", "high")).strip().lower(),
            raw_response=raw,
            latency_s=latency,
            model_name=backend.model_name,
        )
    except Exception as exc:
        return LLMExtraction(
            raw_response=raw,
            latency_s=latency,
            model_name=backend.model_name,
            parse_error=str(exc),
        )


def analyze_message(
    text: str,
    language: LanguageCode = "es",
    backend: LocalLLMBackend | None = None,
    use_verifier: bool = True,
    rule_mode: RuleMode = "balanced",
    enable_readability_loop: bool = True,
) -> OutputCard:
    """Process a letter or email into an accessible, verified OutputCard."""
    baseline = run_baseline_rules(text)
    fallback_used = False

    if backend is None:
        extraction = run_template_fallback(text, language=language)
        backend_used = "offline-templates"
        fallback_used = True
    else:
        extraction = run_llm_extraction(text, backend=backend, language=language)
        backend_used = backend.backend_name
        if extraction.parse_error and use_verifier:
            # Recover gracefully with Concept D templates while preserving the parse flag
            fallback_ext = run_template_fallback(text, language=language)
            fallback_ext.parse_error = extraction.parse_error
            fallback_ext.latency_s = extraction.latency_s
            extraction = fallback_ext
            fallback_used = True

    if use_verifier:
        ver = verify_extraction(text, extraction, rule_mode=rule_mode)
    else:
        # Unverified raw LLM pass (for comparative ablation in Final Report)
        ver_dl_type = extraction.deadline_type
        ver_has_dl = extraction.has_deadline and ver_dl_type in ("hard_date", "relative_period")
        ver = verify_extraction(text, extraction, rule_mode="permissive")
        ver.decision = "accepted" if ver_has_dl else "no_deadline"
        ver.verified_has_deadline = ver_has_dl
        ver.verified_deadline_type = ver_dl_type
        ver.verified_deadline = extraction.deadline_text if extraction.deadline_text else "none"
        ver.flags = ["verifier_disabled"]

    # Optional 1-pass readability refinement (R2: <= 80 words & INFLESZ >= 65)
    # Action and verified deadline remain LOCKED so simplification cannot corrupt facts.
    explanation = extraction.plain_explanation or extraction.topic
    total_latency = extraction.latency_s
    if (
        enable_readability_loop
        and backend is not None
        and not fallback_used
        and (count_words(explanation) > 80 or compute_inflesz(explanation) < 65.0)
    ):
        try:
            sys_r, usr_r = build_readability_messages(
                explanation=explanation,
                language=language,
                action_text=extraction.action_text,
                deadline_text=ver.verified_deadline,
            )
            raw_r, lat_r = backend.chat(
                sys_r, usr_r, temperature=0.1, json_mode=True, json_schema=READABILITY_JSON_SCHEMA
            )
            total_latency = round(total_latency + lat_r, 3)
            refined_obj = extract_json_object(raw_r)
            refined_txt = str(refined_obj.get("plain_explanation", "")).strip()
            if refined_txt and (
                compute_inflesz(refined_txt) > compute_inflesz(explanation)
                or count_words(refined_txt) <= 80
            ):
                explanation = refined_txt
        except Exception:
            pass

    if count_words(explanation) > 80:
        explanation = _deterministic_shorten(explanation, max_words=78)

    lines = _format_one_sentence_per_line(explanation)
    formatted_expl = "\n".join(lines)
    inf_score = compute_inflesz(formatted_expl)
    wc = count_words(formatted_expl)

    is_unsure = ver.decision == "not_sure"
    if is_unsure:
        deadline_display = (
            "No n'estic segur — reviseu la frase original a sota."
            if language == "ca"
            else "No estoy seguro — revise la frase original abajo."
        )
    elif ver.verified_deadline_type == "soft_urgency":
        deadline_display = (
            "Al més aviat possible (sense data fixa)"
            if language == "ca"
            else "Cuanto antes (sin fecha fija)"
        )
    elif not ver.verified_has_deadline or ver.verified_deadline in ("", "none"):
        deadline_display = (
            "Sense termini fixat" if language == "ca" else "Sin plazo fijo"
        )
    else:
        deadline_display = ver.verified_deadline

    # Ensure source sentence falls back cleanly to original sentence if blank
    src_sent = ver.verified_source_sentence.strip()
    if not src_sent:
        sents = split_sentences(text)
        src_sent = sents[0] if sents else ""

    return OutputCard(
        language=language,
        backend_used=backend_used,
        model_name=extraction.model_name or (backend.model_name if backend else "offline"),
        ai_disclosure=DISCLOSURE_CA if language == "ca" else DISCLOSURE_ES,
        topic=extraction.topic or (
            "Informació del missatge" if language == "ca" else "Información del mensaje"
        ),
        plain_explanation=formatted_expl,
        plain_explanation_lines=lines,
        has_action=extraction.has_action,
        action_text=extraction.action_text
        or (
            "Reviseu el missatge original."
            if language == "ca"
            else "Revise el mensaje original."
        ),
        decision=ver.decision,
        deadline_display=deadline_display,
        is_unsure=is_unsure,
        source_sentence=src_sent,
        safety_footer=FOOTER_CA if language == "ca" else FOOTER_ES,
        inflesz_score=inf_score,
        inflesz_label=inflesz_label(inf_score, language=language),
        word_count=wc,
        meets_r2_length=wc <= 80,
        meets_r2_readability=inf_score >= 65.0,
        latency_s=total_latency,
        fallback_used=fallback_used,
        verification_flags=ver.flags,
        baseline_summary=baseline,
    )
