"""Readability (INFLESZ / Szigriszt-Pazos) and simplification (SARI) metrics.

Implements Barrio-Cantalejo (2008) INFLESZ readability for Spanish & Catalan:
    INFLESZ = 206.835 - 62.3 * (syllables / words) - (words / sentences)
Bands:
    >= 80      : Muy fácil / Molt fàcil
    65 .. 79.9 : Bastante fácil / Prou fàcil (R2 target >= 65)
    55 .. 64.9 : Normal
    40 .. 54.9 : Algo difícil / Una mica difícil
    < 40       : Muy difícil / Molt difícil
"""

from __future__ import annotations

import re
from collections import Counter
from typing import Iterable

VOWELS_ALL = set("aeiouáéíóúüàèìòùï")
STRONG_VOWELS = set("aeoáéóàèò")
ACCENTED_WEAK = set("íúï")


def split_sentences(text: str) -> list[str]:
    """Split Spanish/Catalan text into non-empty sentences while ignoring abbreviations."""
    cleaned = re.sub(r"\s+", " ", text.strip())
    if not cleaned:
        return []
    # Protect common Spanish/Catalan abbreviations and decimal numbers
    protected = re.sub(
        r"\b(Sr|Sra|Vd|Uds|D|Dña|Dr|Dra|Art|art|Núm|núm|n\.º|Expte|Tel|Avda|p\.ej)\.",
        r"\1<DOT>",
        cleaned,
    )
    protected = re.sub(r"(\d)\.(\d)", r"\1<DOT>\2", protected)
    raw_parts = re.split(r"(?<=[.!?])\s+|\n+", protected)
    sentences = [p.replace("<DOT>", ".").strip() for p in raw_parts if p.strip()]
    return [s for s in sentences if re.search(r"\w", s)]


def tokenize_words(text: str) -> list[str]:
    """Return word tokens (alphabetic or numeric) for readability and length checks."""
    return re.findall(r"[A-Za-zÁÉÍÓÚÜÑáéíóúüñÀÈÌÒÙàèìòùÇç]+(?:'[A-Za-zÁÉÍÓÚÜÑáéíóúüñÀÈÌÒÙàèìòùÇç]+)?|\d+(?:[.,]\d+)?", text)


def count_word_syllables(word: str) -> int:
    """Count syllables in a Spanish/Catalan word via vowel-nucleus & hiatus rules."""
    w = re.sub(r"[^a-záéíóúüàèìòùïç]", "", word.lower())
    if not w:
        return 0
    # Silence 'u' in qu/gu before e/i unless diaeresis ü
    w = re.sub(r"([qg])u([eiéíèì])", r"\1\2", w)

    # Extract contiguous vowel clusters and split hiatuses inside each cluster
    syllables = 0
    i = 0
    n = len(w)
    while i < n:
        if w[i] in VOWELS_ALL:
            j = i
            while j < n and w[j] in VOWELS_ALL:
                j += 1
            cluster = w[i:j]
            syllables += _count_vowel_cluster_syllables(cluster)
            i = j
        else:
            i += 1
    return max(1, syllables)


def _count_vowel_cluster_syllables(cluster: str) -> int:
    if len(cluster) <= 1:
        return len(cluster)
    count = 1
    for a, b in zip(cluster, cluster[1:]):
        a_strong = a in STRONG_VOWELS or a in ACCENTED_WEAK
        b_strong = b in STRONG_VOWELS or b in ACCENTED_WEAK
        # Two strong vowels (or accented weak í/ú/ï) form a hiatus -> new syllable
        if a_strong and b_strong:
            count += 1
    return count


def compute_inflesz(text: str, language: str = "es") -> float:
    """Compute INFLESZ / Szigriszt-Pazos readability score for Spanish/Catalan text.

    Uses `textstat.szigriszt_pazos` with Spanish syllable rules (as specified in
    Technical Report 1), falling back to our vowel-nucleus estimator if unavailable.
    """
    words = tokenize_words(text)
    if not words:
        return 0.0
    try:
        import textstat  # type: ignore

        textstat.set_lang("es")
        return round(float(textstat.szigriszt_pazos(text)), 2)
    except Exception:
        sentences = split_sentences(text)
        num_sentences = max(1, len(sentences))
        alpha_words = [w for w in words if re.search(r"[a-zA-ZáéíóúüñàèìòùïçÁÉÍÓÚÜÑÀÈÌÒÙÇ]", w)]
        if not alpha_words:
            return 0.0
        total_syllables = sum(count_word_syllables(w) for w in alpha_words)
        n_words = len(words)
        score = 206.835 - 62.3 * (total_syllables / len(alpha_words)) - (n_words / num_sentences)
        return round(score, 2)


def inflesz_label(score: float, language: str = "es") -> str:
    """Return official INFLESZ difficulty band label."""
    if language == "ca":
        if score >= 80:
            return "Molt fàcil"
        if score >= 65:
            return "Prou fàcil"
        if score >= 55:
            return "Normal"
        if score >= 40:
            return "Una mica difícil"
        return "Molt difícil"
    if score >= 80:
        return "Muy fácil"
    if score >= 65:
        return "Bastante fácil"
    if score >= 55:
        return "Normal"
    if score >= 40:
        return "Algo difícil"
    return "Muy difícil"


def count_words(text: str) -> int:
    """Count words in text for the R2 <= 80 word budget."""
    return len(tokenize_words(text))


# --- Pure-Python SARI (Xu et al., TACL 2016) ---

def _ngrams(tokens: list[str], n: int) -> Counter[tuple[str, ...]]:
    if len(tokens) < n:
        return Counter()
    return Counter(tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1))


def _f1_prec_rec(pred_c: Counter, gold_c: Counter) -> tuple[float, float, float]:
    overlap = sum((pred_c & gold_c).values())
    pred_total = sum(pred_c.values())
    gold_total = sum(gold_c.values())
    if pred_total == 0 and gold_total == 0:
        return (1.0, 1.0, 1.0)
    if overlap == 0:
        return (0.0, 0.0, 0.0)
    prec = overlap / pred_total if pred_total else 0.0
    rec = overlap / gold_total if gold_total else 0.0
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
    return (f1, prec, rec)


def sentence_sari(source: str, prediction: str, references: Iterable[str]) -> float:
    """Compute SARI (0..100 scale) for a single source, prediction, and reference(s)."""
    src_tok = [w.lower() for w in tokenize_words(source)]
    sys_tok = [w.lower() for w in tokenize_words(prediction)]
    ref_toks = [[w.lower() for w in tokenize_words(r)] for r in references if r.strip()]
    if not ref_toks:
        return 0.0

    add_scores: list[float] = []
    keep_scores: list[float] = []
    del_scores: list[float] = []
    num_refs = len(ref_toks)

    for n in range(1, 5):
        src_ng = _ngrams(src_tok, n)
        sys_ng = _ngrams(sys_tok, n)

        # Average reference counts (EASSE / Xu et al. standard formulation)
        ref_sum: Counter[tuple[str, ...]] = Counter()
        for rt in ref_toks:
            ref_sum.update(_ngrams(rt, n))

        # KEEP: n-grams in source that remain
        src_keep = Counter({k: min(v, sys_ng[k]) for k, v in src_ng.items()})
        ref_keep_bin = Counter({k: 1 for k in src_ng if ref_sum[k] > 0})
        sys_keep_bin = Counter({k: 1 for k in src_keep if src_keep[k] > 0})
        keep_f1, _, _ = _f1_prec_rec(sys_keep_bin, ref_keep_bin)
        keep_scores.append(keep_f1)

        # DELETE: n-grams in source removed by prediction vs references
        sys_del = Counter({k: 1 for k in src_ng if sys_ng[k] == 0})
        ref_del = Counter({k: 1 for k in src_ng if ref_sum[k] < num_refs})
        _, del_prec, _ = _f1_prec_rec(sys_del, ref_del)
        del_scores.append(del_prec)

        # ADD: n-grams added by prediction not in source
        sys_add = Counter({k: 1 for k in sys_ng if src_ng[k] == 0})
        ref_add = Counter({k: 1 for k in ref_sum if src_ng[k] == 0})
        add_f1, _, _ = _f1_prec_rec(sys_add, ref_add)
        add_scores.append(add_f1)

    sari = (sum(add_scores) / 4 + sum(keep_scores) / 4 + sum(del_scores) / 4) / 3.0
    return round(sari * 100.0, 2)


def corpus_sari(sources: list[str], predictions: list[str], references_list: list[list[str]]) -> float:
    """Compute average SARI (0..100) across a corpus."""
    if not sources:
        return 0.0
    scores = [
        sentence_sari(s, p, refs)
        for s, p, refs in zip(sources, predictions, references_list)
    ]
    return round(sum(scores) / len(scores), 2)
