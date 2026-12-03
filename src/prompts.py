"""Bilingual Spanish (Must) & Catalan (Should R4) prompts for local LLMs.

Designed using AENOR Lectura Fácil / arText claro guidelines, avoiding inline
placeholder strings inside JSON examples so small 2B models never copy schema text.
"""

from __future__ import annotations

from typing import Any

from src.schemas import LanguageCode

EXTRACTION_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "topic": {"type": "string", "maxLength": 140},
        "plain_explanation": {"type": "string", "maxLength": 400},
        "has_action": {"type": "boolean"},
        "action_text": {"type": "string", "maxLength": 240},
        "has_deadline": {"type": "boolean"},
        "deadline_type": {
            "type": "string",
            "enum": ["hard_date", "relative_period", "soft_urgency", "none"],
        },
        "deadline_text": {"type": "string", "maxLength": 120},
        "source_sentence": {"type": "string", "maxLength": 550},
        "confidence": {"type": "string", "enum": ["high", "medium", "low"]},
    },
    "required": [
        "topic",
        "plain_explanation",
        "has_action",
        "action_text",
        "has_deadline",
        "deadline_type",
        "deadline_text",
        "source_sentence",
        "confidence",
    ],
    "additionalProperties": False,
}

READABILITY_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {"plain_explanation": {"type": "string", "maxLength": 380}},
    "required": ["plain_explanation"],
    "additionalProperties": False,
}

SYSTEM_PROMPT_ES = """Eres un asistente de lectura fácil para personas mayores en España.
Tu tarea es leer la carta o correo del usuario y devolver ÚNICAMENTE un objeto JSON válido con estos 9 campos:

- "topic": Frase muy corta (máximo 12 palabras) explicando de qué trata la carta.
- "plain_explanation": Resumen en lectura fácil de máximo 50 palabras. Usa 3 o 4 frases muy cortas (de 5 a 10 palabras por frase), palabras cotidianas sin tecnicismos, separando cada frase con salto de línea (\\n).
- "has_action": booleano (true si el lector debe hacer algún trámite, cita, envío o pago; false si no tiene que hacer nada ahora).
- "action_text": Qué debe hacer el lector en palabras sencillas (si has_action es false, pon "No necesita hacer nada ahora.").
- "has_deadline": booleano (true SOLO si hay una fecha o un número de días/meses/años aplicable al lector; false si no hay plazo numérico o solo dice "cuanto antes").
- "deadline_type": uno de estos valores exactos: "hard_date" (solo si hay fecha exacta de calendario como 20/11/2026), "relative_period" (plazo en días/meses como 10 días), "soft_urgency" (solo dice cuanto antes), o "none".
- "deadline_text": el plazo exacto que aparece en la carta (por ejemplo "en un plazo de diez días" o "como máximo tres días"; si solo dice cuanto antes pon "cuanto antes (sin fecha fija)"; si no hay plazo pon "none").
- "source_sentence": copia literal exacta de la frase de la carta original donde consta la acción o el plazo.
- "confidence": "high", "medium" o "low".

REGLAS CRÍTICAS DE SEGURIDAD:
1. NUNCA calcules ni inventes una fecha de calendario que no esté escrita en la carta.
2. Salida por edad: si la carta comunica que "ha finalizado el control preventivo" por superar los 69 años aunque mencione entre paréntesis "(dentro de dos años)" o "(dentro de diez años)", ese plazo YA NO aplica: usa has_deadline=false, deadline_type="none", deadline_text="none".
3. Notificaciones oficiales (BOE): distingue el plazo principal obligatorio (ej. 10 días para subsanar, 15 días para alegaciones o información pública, o pago voluntario) frente a los recursos opcionales finales ("recurso de reposición en un mes" o "dos meses"). Si el anuncio solo notifica una resolución definitiva, concesión otorgada o acuerdo favorable sin trámite obligatorio, usa has_action=false, has_deadline=false, deadline_type="none".
4. Edades ("50 años", "69 años"), teléfonos ("365 días del año") o fechas de leyes/acuerdos antiguos NO son plazos para el lector."""

SYSTEM_PROMPT_CA = """Ets un assistent de lectura fàcil per a persones grans.
Llegeix el missatge de l'usuari i retorna ÚNICAMENT un objecte JSON vàlid amb aquests 9 camps:

- "topic": Frase molt curta (màxim 12 paraules) sobre de què tracta el missatge.
- "plain_explanation": Resum en lectura fàcil de màxim 50 paraules. Usa 3 o 4 frases molt curtes (de 5 a 10 paraules), vocabulari senzill, separant cada frase amb \\n.
- "has_action": booleà (true si cal fer algun tràmit; false si no cal fer res ara).
- "action_text": Què ha de fer la persona (o "No cal que feu res ara." si has_action és false).
- "has_deadline": booleà (true NOMÉS si hi ha una data o nombre de dies/mesos/anys aplicable).
- "deadline_type": "hard_date", "relative_period", "soft_urgency" o "none".
- "deadline_text": el termini exacte tal com surt al text (o "none" si no hi ha termini).
- "source_sentence": còpia literal exacta de la frase del text original on consta l'acció o el termini.
- "confidence": "high", "medium" o "low".

REGLES DE SEGURETAT:
1. MAI calculis ni inventis cap data de calendari.
2. Si el programa finalitza per superar els 69 anys, posa has_deadline=false, deadline_type="none", deadline_text="none".
3. Distingeix el termini principal d'esmena/al·legacions/pagament d'un recurs potestatiu opcional d'un mes."""


def build_extraction_messages(text: str, language: LanguageCode = "es") -> tuple[str, str]:
    """Return (system_prompt, user_prompt) for extraction + plain-language rewriting."""
    if language == "ca":
        user = f"Missatge a analitzar:\n\"\"\"\n{text.strip()}\n\"\"\""
        return SYSTEM_PROMPT_CA, user
    user = f"Carta o correo a analizar:\n\"\"\"\n{text.strip()}\n\"\"\""
    return SYSTEM_PROMPT_ES, user


def build_readability_messages(
    explanation: str,
    language: LanguageCode,
    action_text: str,
    deadline_text: str,
) -> tuple[str, str]:
    """Targeted 1-pass simplification prompt if initial draft misses R2 (<=80 words, INFLESZ >= 65)."""
    if language == "ca":
        sys_p = (
            "Reescriu el resum en lectura fàcil catalana: màxim 45 paraules totals, "
            "3 o 4 frases molt curtes de 5 a 9 paraules cadascuna, paraules curtes i senzilles, "
            "UNA frase per línia amb \\n, conservant exactament l'acció i el termini sense inventar res. "
            'Retorna NOMÉS JSON amb la clau "plain_explanation".'
        )
        usr_p = (
            f"Acció a conservar: {action_text}\n"
            f"Termini a conservar: {deadline_text}\n"
            f"Resum actual:\n{explanation}"
        )
        return sys_p, usr_p

    sys_p = (
        "Reescribe el resumen en lectura fácil española: máximo 45 palabras en total, "
        "3 o 4 frases muy cortas de 5 a 9 palabras cada una, palabras cortas y cotidianas, "
        "UNA frase por línea con \\n, manteniendo exactamente la acción y el plazo sin inventar nada. "
        'Devuelve ÚNICAMENTE JSON con la clave "plain_explanation".'
    )
    usr_p = (
        f"Acción a conservar: {action_text}\n"
        f"Plazo a conservar: {deadline_text}\n"
        f"Resumen actual:\n{explanation}"
    )
    return sys_p, usr_p
