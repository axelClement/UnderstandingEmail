"""Deterministic source-grounding Verifier Gate & Decision Rule (R1, K1, K7, Sec. 5.3)."""

from __future__ import annotations

import re

from src.baseline_rules import (
    TIER1_CALENDAR_RE,
    TIER2_DURATION_RE,
    TIER3_CUES_RE,
    _MONTHS,
    _NUM_OR_WORD,
    _UNIT,
    extract_calendar_dates,
)
from src.readability import split_sentences
from src.schemas import LLMExtraction, RuleMode, VerificationResult

WORD_TO_NUM = {
    "dos": "2",
    "dues": "2",
    "tres": "3",
    "cuatro": "4",
    "quatre": "4",
    "cinco": "5",
    "cinc": "5",
    "seis": "6",
    "sis": "6",
    "siete": "7",
    "set": "7",
    "ocho": "8",
    "vuit": "8",
    "nueve": "9",
    "nou": "9",
    "diez": "10",
    "deu": "10",
    "once": "11",
    "onze": "11",
    "doce": "12",
    "dotze": "12",
    "quince": "15",
    "quinze": "15",
    "veinte": "20",
    "vint": "20",
    "treinta": "30",
    "trenta": "30",
    "sesenta": "60",
    "seixanta": "60",
}

_ONE_DURATION_RE = re.compile(
    r"\b(?:un|uno|una)\s+(?:\(\d+\)\s*)?(?:d[ií]as?|dies|mes(?:es)?|mesos|a[nñ]os?|anys?|semanas?|setmanes?|horas?|hores?)\b",
    flags=re.IGNORECASE,
)

_HYBRID_CUES_RE = re.compile(
    rf"\b(?:plazo\s+(?:de|m[aá]ximo\s+de)|en\s+(?:un|el)\s+plazo\s+de|"
    rf"(?:por\s+un\s+)?per[ií]odo\s+(?:de\s+informaci[oó]n\s+p[uú]blica\s+)?de|"
    rf"dentro\s+de|a\s+los|como\s+m[aá]ximo|antes\s+del?|hasta\s+el\s+d[ií]a|en\s+el\s+t[eé]rmino\s+de|"
    rf"dispone\s+de|termini\s+(?:de|m[aà]xim\s+de)|dins\s+de|abans\s+del?|"
    rf"com\s+a\s+m[aà]xim|disposeu\s+d['e])\s*(?:hasta\s+el\s+d[ií]a\s+)?"
    rf"(?:\d{{1,2}}\s+de\s+(?:{_MONTHS})(?:\s+de\s+\d{{4}})?|{_NUM_OR_WORD}(?:\s*\([^)]+\))?\s+{_UNIT}|\d{{1,2}}[/-]\d{{1,2}}[/-]\d{{2,4}})",
    flags=re.IGNORECASE,
)

_CONCESSION_INFO_RE = re.compile(
    r"\b(?:plazo\s+de\s+la\s+concesi[oó]n|para\s+general\s+conocimiento)\b",
    flags=re.IGNORECASE,
)

MONTH_CANON = {
    "enero": "01",
    "gener": "01",
    "febrero": "02",
    "febrer": "02",
    "marzo": "03",
    "març": "03",
    "abril": "04",
    "mayo": "05",
    "maig": "05",
    "junio": "06",
    "juny": "06",
    "julio": "07",
    "juliol": "07",
    "agosto": "08",
    "agost": "08",
    "septiembre": "09",
    "setiembre": "09",
    "setembre": "09",
    "octubre": "10",
    "noviembre": "11",
    "novembre": "11",
    "diciembre": "12",
    "desembre": "12",
}

_EXIT_PHRASES_RE = re.compile(
    r"\b(?:ha\s+finalizado\s+el\s+control\s+preventivo|finalitza\s+el\s+seguiment|"
    r"no\s+cal\s+repetir\s+la\s+prova)\b",
    flags=re.IGNORECASE,
)

_APPEAL_PHRASES_RE = re.compile(
    r"\b(?:recurso\s+(?:potestativo\s+)?de\s+(?:reposici[oó]n|alzada)|"
    r"recurso\s+contencioso-administrativo|recurs\s+(?:potestatiu\s+)?de\s+reposici[oó])\b",
    flags=re.IGNORECASE,
)

_PRIMARY_DEADLINE_RE = re.compile(
    r"\b(?:subsan\w*|alegacion\w*|audiencia|requerim\w*|aportar|presentar|ingres\w*|pago\s+voluntario|comparecer|actas?\s+previas?)\b",
    flags=re.IGNORECASE,
)


def _norm_tokens(text: str) -> list[str]:
    low = text.lower()
    low = re.sub(r"[^\wáéíóúüñàèìòùç]+", " ", low)
    return [t for t in low.split() if t]


def _extract_numeric_markers(text: str) -> set[str]:
    """Extract normalized digits & month numbers from text for hallucination checking."""
    markers: set[str] = set()
    for d in re.findall(r"\b\d+\b", text):
        markers.add(str(int(d)))
    if _ONE_DURATION_RE.search(text):
        markers.add("1")
    for tok in _norm_tokens(text):
        if tok in WORD_TO_NUM:
            markers.add(WORD_TO_NUM[tok])
        if tok in MONTH_CANON:
            markers.add(f"M{MONTH_CANON[tok]}")
    return markers


def _find_hybrid_recovery_cue(source_text: str) -> tuple[str, str] | None:
    """Find a primary Concept A deadline cue when an LLM omits `has_deadline=True`.

    Skips programme-exit sentences (Letters 13 & 14) and sentences that only
    describe optional administrative appeals (`recurso de reposición` / `contencioso`).
    """
    if _EXIT_PHRASES_RE.search(source_text):
        return None
    for sent in split_sentences(source_text):
        if _APPEAL_PHRASES_RE.search(sent):
            continue
        m = _HYBRID_CUES_RE.search(sent)
        if m:
            return (" ".join(m.group(0).split()), sent)
    return None


def _best_source_sentence(source_text: str, candidate_sentence: str, anchor_text: str = "") -> tuple[str, float]:
    """Locate the verbatim sentence in `source_text` matching `candidate_sentence`."""
    sentences = split_sentences(source_text)
    if not sentences:
        return ("", 0.0)

    cand_norm = " ".join(_norm_tokens(candidate_sentence))
    if cand_norm:
        for s in sentences:
            s_norm = " ".join(_norm_tokens(s))
            if cand_norm in s_norm or s_norm in cand_norm:
                return (s, 1.0)

    cand_set = set(_norm_tokens(candidate_sentence))
    anchor_set = set(_norm_tokens(anchor_text))
    best_sent = sentences[0]
    best_score = 0.0

    for s in sentences:
        s_set = set(_norm_tokens(s))
        if not s_set:
            continue
        overlap_cand = (len(cand_set & s_set) / len(cand_set)) if cand_set else 0.0
        overlap_anch = (len(anchor_set & s_set) / len(anchor_set)) if anchor_set else 0.0
        score = max(overlap_cand, 0.7 * overlap_cand + 0.3 * overlap_anch)
        if score > best_score:
            best_score = score
            best_sent = s

    return (best_sent, round(best_score, 3))


def verify_extraction(
    source_text: str,
    extraction: LLMExtraction,
    rule_mode: RuleMode = "balanced",
) -> VerificationResult:
    """Verify LLM deadline/action extraction against the original letter (R1, K1, K7)."""
    flags: list[str] = []

    if extraction.parse_error:
        best_s, _ = _best_source_sentence(source_text, extraction.action_text or source_text[:120])
        return VerificationResult(
            decision="not_sure",
            confidence_score=0.0,
            verified_has_deadline=False,
            verified_deadline_type="none",
            verified_deadline="not_sure",
            verified_source_sentence=best_s,
            flags=["llm_parse_error"],
            rule_mode=rule_mode,
        )

    anchor = (
        extraction.deadline_text
        if extraction.has_deadline and extraction.deadline_text not in ("", "none")
        else extraction.action_text
    )
    matched_sent, sent_score = _best_source_sentence(
        source_text, extraction.source_sentence, anchor_text=anchor
    )

    # Compute grounding score
    score = sent_score
    src_markers = _extract_numeric_markers(source_text)
    t1_src = extract_calendar_dates(source_text)
    t2_src = TIER2_DURATION_RE.findall(source_text)
    t3_src = TIER3_CUES_RE.findall(source_text)

    if extraction.has_deadline and extraction.deadline_type in ("hard_date", "relative_period"):
        dl_text = extraction.deadline_text.strip()
        dl_markers = _extract_numeric_markers(dl_text)

        # 1. Anti-hallucination: any number or month in deadline must exist in original letter
        unseen = dl_markers - src_markers
        if unseen:
            flags.append(f"invented_number_or_date:{','.join(sorted(unseen))}")
            score = min(score, 0.15)

        # 2. K7: never turn a relative deadline into an explicit calendar date
        dl_cal = TIER1_CALENDAR_RE.findall(dl_text)
        if dl_cal and not t1_src:
            flags.append("k7_computed_calendar_date")
            score = min(score, 0.15)

        # 3. Check if the sentence is a programme-exit false deadline (e.g., Letters 13 & 14)
        if _EXIT_PHRASES_RE.search(matched_sent or source_text) and re.search(
            r"\b(?:dos|diez|2|10)\s+a[nñ]os\b", dl_text, flags=re.I
        ):
            flags.append("exit_programme_trap")
            score = min(score, 0.25)

        # 4. Check if sentence only mentions optional appeal while a primary deadline exists elsewhere
        if _APPEAL_PHRASES_RE.search(matched_sent) and not _PRIMARY_DEADLINE_RE.search(matched_sent):
            other_primary = [s for s in split_sentences(source_text) if _PRIMARY_DEADLINE_RE.search(s)]
            if other_primary:
                flags.append("appeal_only_sentence")
                score = min(score, 0.35)

        # 5. Confirm at least one numeric marker from deadline appears in matched sentence (if numbers exist)
        sent_markers = _extract_numeric_markers(matched_sent)
        if dl_markers and not (dl_markers & sent_markers):
            # Try finding a sentence that actually contains the deadline marker
            for cand_s in split_sentences(source_text):
                if dl_markers & _extract_numeric_markers(cand_s):
                    matched_sent = cand_s
                    sent_score = max(sent_score, 0.65)
                    score = max(score, 0.65)
                    break
            else:
                flags.append("deadline_not_in_source_sentence")
                score = min(score, 0.30)

        # 6. Bonus / strict check against regex cues
        has_regex_cue = bool(t1_src or t3_src or t2_src)
        if not has_regex_cue and dl_markers:
            flags.append("no_regex_time_cue")
            score = min(score, 0.55)
        if rule_mode == "strict" and not (t1_src or t3_src):
            flags.append("strict_requires_tier1_or_tier3_cue")
            score = min(score, 0.45)
        if (
            rule_mode == "strict"
            and not extraction.has_action
            and _CONCESSION_INFO_RE.search(source_text)
        ):
            flags.append("strict_non_actionable_concession")
            score = min(score, 0.45)

    # Confidence note penalty from model self-assessment
    conf_note = (extraction.confidence_note or "high").strip().lower()
    if conf_note == "low":
        flags.append("llm_low_confidence")
        score = min(score, 0.30)
    elif conf_note == "medium" and rule_mode == "strict":
        flags.append("strict_rejects_medium_confidence")
        score = min(score, 0.50)

    # Case A: LLM reports no numeric deadline -> check hybrid Concept A cue recovery
    if not extraction.has_deadline or extraction.deadline_type in ("none", "soft_urgency"):
        if conf_note == "low":
            return VerificationResult(
                decision="not_sure",
                confidence_score=round(score, 3),
                verified_has_deadline=False,
                verified_deadline_type="none",
                verified_deadline="not_sure",
                verified_source_sentence=matched_sent,
                flags=flags,
                rule_mode=rule_mode,
            )

        if extraction.deadline_type != "soft_urgency" and "concept-d" not in (
            extraction.model_name or ""
        ):
            recovered = _find_hybrid_recovery_cue(source_text)
            if recovered is not None:
                cue_text, cue_sent = recovered
                llm_summary_markers = _extract_numeric_markers(
                    f"{extraction.action_text} {extraction.plain_explanation}"
                )
                cue_markers = _extract_numeric_markers(cue_text)
                llm_mentions_num = bool(cue_markers & llm_summary_markers)
                llm_corroborates = llm_mentions_num or extraction.has_action
                rec_type = (
                    "hard_date" if TIER1_CALENDAR_RE.search(cue_text) else "relative_period"
                )
                if rule_mode == "permissive" or (
                    rule_mode == "balanced" and llm_corroborates
                ) or (rule_mode == "strict" and llm_mentions_num):
                    return VerificationResult(
                        decision="accepted",
                        confidence_score=0.85 if llm_mentions_num else 0.72,
                        verified_has_deadline=True,
                        verified_deadline_type=rec_type,
                        verified_deadline=cue_text,
                        verified_source_sentence=cue_sent,
                        flags=[*flags, "hybrid_rule_recovered"],
                        rule_mode=rule_mode,
                    )
                return VerificationResult(
                    decision="not_sure",
                    confidence_score=0.50,
                    verified_has_deadline=False,
                    verified_deadline_type="none",
                    verified_deadline="not_sure",
                    verified_source_sentence=cue_sent,
                    flags=[*flags, "uncorroborated_cue_recovery"],
                    rule_mode=rule_mode,
                )

        dl_type = extraction.deadline_type if extraction.deadline_type == "soft_urgency" else "none"
        dl_val = extraction.deadline_text if dl_type == "soft_urgency" else "none"
        return VerificationResult(
            decision="no_deadline",
            confidence_score=round(max(score, 0.75), 3),
            verified_has_deadline=False,
            verified_deadline_type=dl_type,
            verified_deadline=dl_val,
            verified_source_sentence=matched_sent,
            flags=flags,
            rule_mode=rule_mode,
        )

    # Case B: LLM claims a numeric deadline -> apply threshold regime (Sec. 4.3 & 5.3)
    if rule_mode == "permissive":
        hard_block = any(
            f.startswith("invented_number_or_date") or f == "k7_computed_calendar_date"
            for f in flags
        )
        min_sent = 0.25
    elif rule_mode == "strict":
        hard_block = any(
            f.startswith("invented_number_or_date")
            or f
            in (
                "k7_computed_calendar_date",
                "exit_programme_trap",
                "appeal_only_sentence",
                "deadline_not_in_source_sentence",
                "strict_requires_tier1_or_tier3_cue",
                "strict_non_actionable_concession",
                "strict_rejects_medium_confidence",
                "llm_low_confidence",
            )
            for f in flags
        )
        min_sent = 0.65
    else:  # balanced (chosen default)
        hard_block = any(
            f.startswith("invented_number_or_date")
            or f
            in (
                "k7_computed_calendar_date",
                "exit_programme_trap",
                "appeal_only_sentence",
                "deadline_not_in_source_sentence",
                "llm_low_confidence",
            )
            for f in flags
        )
        min_sent = 0.42

    if hard_block or score < min_sent:
        return VerificationResult(
            decision="not_sure",
            confidence_score=round(score, 3),
            verified_has_deadline=False,
            verified_deadline_type="none",
            verified_deadline="not_sure",
            verified_source_sentence=matched_sent,
            flags=flags or ["low_grounding_score"],
            rule_mode=rule_mode,
        )

    clean_dl = extraction.deadline_text.strip()
    norm_dl_type = (
        "hard_date"
        if TIER1_CALENDAR_RE.search(clean_dl)
        else ("relative_period" if TIER2_DURATION_RE.search(clean_dl) else extraction.deadline_type)
    )

    return VerificationResult(
        decision="accepted",
        confidence_score=round(score, 3),
        verified_has_deadline=True,
        verified_deadline_type=norm_dl_type,
        verified_deadline=clean_dl,
        verified_source_sentence=matched_sent,
        flags=flags,
        rule_mode=rule_mode,
    )
