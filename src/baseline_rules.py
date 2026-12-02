"""Concept A — Deterministic Rule-Based Baseline (Tech Report 1 Sec. 2.4 & Sec. 5).

Implements all three regex tiers reported in Tech Report 1 so the baseline
numbers (and exact false-alarm traps like ages "50 años", "365 días del año",
and exit intervals "dentro de dos/diez años") are 100% reproducible, plus
Spanish & Catalan action-keyword matching.
"""

from __future__ import annotations

import re

from src.readability import split_sentences
from src.schemas import BaselinePrediction

# Tier 1: Explicit calendar dates (DD/MM/YYYY or "20 de noviembre de 2026")
_MONTHS = (
    r"enero|febrero|marzo|abril|mayo|junio|julio|agosto|septiembre|setiembre|"
    r"octubre|noviembre|diciembre|gener|febrer|març|abril|maig|juny|juliol|"
    r"agost|setembre|octubre|novembre|desembre"
)
TIER1_CALENDAR_RE = re.compile(
    rf"\b(?:\d{{1,2}}[/-]\d{{1,2}}[/-]\d{{2,4}}|\d{{1,2}}\s+de\s+(?:{_MONTHS})\s+(?:de|del)\s+\d{{4}})\b",
    flags=re.IGNORECASE,
)

_STATUTE_PREFIX_RE = re.compile(
    r"(?:Ley|Decreto|Real\s+Decreto|Reglamento|Orden|RD-L|R\.D\.)[^.;:\n]*$",
    flags=re.IGNORECASE,
)

# Tier 2: Any numeric or word duration + días/meses/años/semanas/horas (ES & CA)
_NUM_OR_WORD = r"(?:\d+|un|uno|una|dos|tres|cuatro|cinco|seis|siete|ocho|nueve|diez|quince|veinte|treinta|dues|quatre|cinc|sis|set|vuit|nou|deu|quinze|vint|trenta)"
_UNIT = r"(?:d[ií]as?(?:\s+(?:h[aá]biles|naturales))?|dies(?:\s+(?:h[aà]bils|naturals))?|mes(?:es)?|mesos|a[nñ]os?|anys?|semanas?|setmanes?|horas?|hores?)"
TIER2_DURATION_RE = re.compile(
    rf"\b{_NUM_OR_WORD}\s+{_UNIT}\b",
    flags=re.IGNORECASE,
)

# Tier 3: Tighter deadline cue patterns from Tech Report 1 (Spanish & Catalan)
TIER3_CUES_RE = re.compile(
    rf"\b(?:plazo\s+(?:de|m[aá]ximo\s+de)|en\s+un\s+plazo\s+de|dentro\s+de|a\s+los|"
    rf"como\s+m[aá]ximo|antes\s+del?|hasta\s+el\s+d[ií]a|en\s+el\s+t[eé]rmino\s+de|"
    rf"dispone\s+de|termini\s+(?:de|m[aà]xim\s+de)|dins\s+de|abans\s+del?|"
    rf"com\s+a\s+m[aà]xim|disposeu\s+d['e])\s*(?:hasta\s+el\s+d[ií]a\s+)?"
    rf"(?:\d{{1,2}}\s+de\s+(?:{_MONTHS})(?:\s+de\s+\d{{4}})?|{_NUM_OR_WORD}(?:\s*\([^)]+\))?\s+{_UNIT}|\d{{1,2}}[/-]\d{{1,2}}[/-]\d{{2,4}})",
    flags=re.IGNORECASE,
)

ACTION_CUES_RE = re.compile(
    r"\b(?:deber[aá]|debe|tiene\s+que|es\s+necesario|le\s+recomendamos|le\s+rogamos|"
    r"aconsejamos|subsanen|presentar|aportar|entregar|enviar|acudir|comparecer|"
    r"pedir\s+cita|llamar|ingresar|efectuar\s+el\s+ingreso|llevar\s+esta\s+carta|"
    r"ll[eé]velo|anotar|cal\s+que|heu\s+de|disposeu|presenteu|porteu|trucar)\b",
    flags=re.IGNORECASE,
)


def _find_sentence_for_match(sentences: list[str], match_text: str) -> str:
    low = match_text.lower()
    for sent in sentences:
        if low in sent.lower():
            return sent
    return sentences[0] if sentences else ""


def extract_calendar_dates(text: str) -> list[str]:
    """Extract explicit calendar dates while filtering out statute/decree citations."""
    dates: list[str] = []
    for m in TIER1_CALENDAR_RE.finditer(text):
        prefix = text[max(0, m.start() - 45) : m.start()]
        if _STATUTE_PREFIX_RE.search(prefix):
            continue
        dates.append(" ".join(m.group(0).split()))
    return dates


def run_baseline_rules(text: str) -> BaselinePrediction:
    """Run Concept A three-tier regex baseline + action keyword detector."""
    sentences = split_sentences(text)
    t1 = extract_calendar_dates(text)
    t2 = [" ".join(m.group(0).split()) for m in TIER2_DURATION_RE.finditer(text)]
    t3 = [" ".join(m.group(0).split()) for m in TIER3_CUES_RE.finditer(text)]
    actions = [" ".join(m.group(0).split()) for m in ACTION_CUES_RE.finditer(text)]

    candidate = "none"
    source_sentence = ""
    if t1:
        candidate = t1[0]
        source_sentence = _find_sentence_for_match(sentences, t1[0])
    elif t3:
        candidate = t3[0]
        source_sentence = _find_sentence_for_match(sentences, t3[0])

    return BaselinePrediction(
        has_deadline_tier1_calendar=bool(t1),
        has_deadline_tier2_duration=bool(t2),
        has_deadline_tier3_cues=bool(t3),
        tier1_matches=t1,
        tier2_matches=t2,
        tier3_matches=t3,
        has_action_keyword=bool(actions),
        action_matches=actions,
        deadline_candidate=candidate,
        source_sentence=source_sentence,
    )
