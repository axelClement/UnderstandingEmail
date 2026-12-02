"""Concept D — Human-written plain-language template fallback (Plan B for K1).

Used when running strictly offline without an LLM server, or if a local LLM
fails JSON generation. Templates never invent dates or facts (R2, R3).
"""

from __future__ import annotations

import re

from src.baseline_rules import run_baseline_rules
from src.readability import split_sentences
from src.schemas import LanguageCode, LLMExtraction

_TEMPLATES_ES = [
    {
        "name": "exit_programme",
        "pattern": re.compile(r"ha\s+finalizado\s+el\s+control\s+preventivo|salida\s+del\s+programa", re.I),
        "topic": "Resultado normal y fin de las revisiones en este programa.",
        "plain": (
            "Su prueba ha salido normal.\n"
            "Por su edad, ya termina este programa de control.\n"
            "No debe hacer nada ahora.\n"
            "Si nota molestias, vaya a su médico."
        ),
        "has_action": False,
        "action": "No debe hacer nada ahora; consulte a su médico si aparecen síntomas.",
        "has_deadline": False,
        "deadline_type": "none",
        "deadline": "none",
    },
    {
        "name": "positive_soh",
        "pattern": re.compile(r"indicios\s+de\s+sangre|ha\s+resultado\s+positivo|no\s+acudi[oó]\s+a\s+la\s+cita", re.I),
        "topic": "Aviso médico importante sobre su prueba de heces.",
        "plain": (
            "Han visto indicios de sangre en su prueba.\n"
            "Esto no significa que tenga cáncer.\n"
            "Necesitan hacerle una prueba más completa.\n"
            "Pida cita en su centro de salud pronto."
        ),
        "has_action": True,
        "action": "Pedir cita con su centro de salud o médico y llevar esta carta.",
        "has_deadline": False,
        "deadline_type": "soft_urgency",
        "deadline": "cuanto antes (sin fecha fija)",
    },
    {
        "name": "boe_subsanacion",
        "pattern": re.compile(r"subsan\w*|documentos\s+preceptivos", re.I),
        "topic": "Aviso oficial para completar o corregir documentos.",
        "plain": (
            "Falta algún papel en su trámite.\n"
            "Debe entregar los documentos que faltan.\n"
            "Mire el plazo exacto abajo."
        ),
        "has_action": True,
        "action": "Presentar los documentos que faltan ante el organismo.",
        "has_deadline": True,
        "deadline_type": "relative_period",
        "deadline": None,
    },
    {
        "name": "boe_debt_payment",
        "pattern": re.compile(r"liquidaci[oó]n\s+de\s+deudas|deber[aá]\s+ser\s+ingresada|efectuar\s+el\s+ingreso", re.I),
        "topic": "Aviso oficial de un pago pendiente.",
        "plain": (
            "Le reclaman un pago pendiente.\n"
            "Debe ingresar el importe en el banco indicado.\n"
            "Revise la frase original para ver la fecha."
        ),
        "has_action": True,
        "action": "Realizar el ingreso bancario indicado en el mensaje.",
        "has_deadline": True,
        "deadline_type": "relative_period",
        "deadline": None,
    },
]


def run_template_fallback(text: str, language: LanguageCode = "es") -> LLMExtraction:
    """Deterministic Concept D + Concept A fallback when no LLM is used."""
    baseline = run_baseline_rules(text)
    sentences = split_sentences(text)
    fallback_sentence = baseline.source_sentence or (sentences[0] if sentences else "")

    for tpl in _TEMPLATES_ES:
        if tpl["pattern"].search(text):
            dl_text = tpl["deadline"]
            if dl_text is None:
                dl_text = (
                    baseline.deadline_candidate
                    if baseline.deadline_candidate != "none"
                    else "none"
                )
            has_dl = bool(tpl["has_deadline"] and dl_text != "none")
            if language == "ca":
                topic = "Avís sanitari o administratiu important (mode plantilla sense IA)."
                plain = (
                    "Aquest resum s'ha fet amb regles sense model de llenguatge.\n"
                    "Reviseu la frase original sota d'aquesta targeta.\n"
                    "Consulteu el vostre centre o oficina si teniu dubtes."
                )
            else:
                topic = tpl["topic"]
                plain = tpl["plain"]
            return LLMExtraction(
                topic=topic,
                plain_explanation=plain,
                has_action=tpl["has_action"],
                action_text=tpl["action"],
                has_deadline=has_dl,
                deadline_type=tpl["deadline_type"] if has_dl else "none",  # type: ignore[arg-type]
                deadline_text=dl_text,
                source_sentence=fallback_sentence,
                confidence_note="medium" if has_dl else "high",
                model_name="concept-d-templates+concept-a",
            )

    if language == "ca":
        return LLMExtraction(
            topic="Missatge oficial o mèdic (revisió per regles).",
            plain_explanation=(
                "No hi ha cap model d'IA local connectat.\n"
                "Hem cercat dates i paraules clau automàticament.\n"
                "Llegiu la frase original abans d'actuar."
            ),
            has_action=baseline.has_action_keyword,
            action_text="Reviseu el text original per confirmar què heu de fer."
            if baseline.has_action_keyword
            else "No hem detectat una acció clara; reviseu la carta.",
            has_deadline=baseline.has_deadline_tier1_calendar or baseline.has_deadline_tier3_cues,
            deadline_type=(
                "hard_date"
                if baseline.has_deadline_tier1_calendar
                else ("relative_period" if baseline.has_deadline_tier3_cues else "none")
            ),
            deadline_text=baseline.deadline_candidate,
            source_sentence=fallback_sentence,
            confidence_note="low" if baseline.deadline_candidate != "none" else "medium",
            model_name="concept-d-templates+concept-a",
        )

    return LLMExtraction(
        topic="Carta o correo importante (revisión por reglas).",
        plain_explanation=(
            "No hay un modelo de IA local conectado.\n"
            "El sistema ha buscado fechas y palabras clave.\n"
            "Lea siempre la frase original antes de actuar."
        ),
        has_action=baseline.has_action_keyword,
        action_text="Revise el texto original para confirmar qué trámite le piden."
        if baseline.has_action_keyword
        else "No se detectó una acción clara; revise el mensaje.",
        has_deadline=baseline.has_deadline_tier1_calendar or baseline.has_deadline_tier3_cues,
        deadline_type=(
            "hard_date"
            if baseline.has_deadline_tier1_calendar
            else ("relative_period" if baseline.has_deadline_tier3_cues else "none")
        ),
        deadline_text=baseline.deadline_candidate,
        source_sentence=fallback_sentence,
        confidence_note="low" if baseline.deadline_candidate != "none" else "medium",
        model_name="concept-d-templates+concept-a",
    )
