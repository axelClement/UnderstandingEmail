"""Accessible local web UI (WCAG 2.2 AA, low cognitive load) for UnderstandingEmail."""

from __future__ import annotations

import html
import json
from pathlib import Path

import streamlit as st
import streamlit.components.v1 as components

from src.llm_backends import LlamaServerBackend, OllamaBackend
from src.parsers import parse_text_input, parse_uploaded_file
from src.pipeline import analyze_message
from src.schemas import LanguageCode, OutputCard, PrivacyViolationError, RuleMode, UnreadableInputError

SAMPLE_DIR = Path(__file__).resolve().parent / "data" / "sample_inputs"

UI_TEXT = {
    "es": {
        "page_title": "Entender cartas y correos importantes",
        "subtitle": "Ayuda de lectura en lenguaje claro, 100 % privada en tu ordenador.",
        "privacy_banner": (
            "Privacidad garantizada (GDPR Art. 9): tu carta o correo se procesa solo en memoria "
            "local y nunca se guarda ni se envía a servidores externos."
        ),
        "lang_label": "Idioma / Llengua",
        "font_label": "Tamaño de letra",
        "font_opts": ["Grande (20 px)", "Muy grande (24 px)"],
        "input_mode": "¿Cómo quieres introducir el mensaje?",
        "mode_sample": "Elegir un ejemplo",
        "mode_paste": "Pegar el texto",
        "mode_upload": "Subir archivo (.txt, .eml o .pdf)",
        "sample_label": "Selecciona un ejemplo real:",
        "paste_label": "Pega aquí el texto completo de la carta o del correo:",
        "upload_label": "Sube una carta o correo (.txt, .eml o .pdf):",
        "analyze_btn": "Explicar este mensaje",
        "q1_title": "1. ¿De qué trata este mensaje?",
        "q2_title": "2. ¿Qué debo hacer?",
        "q3_title": "3. ¿Hasta cuándo o en qué plazo?",
        "source_title": "Frase exacta de la carta original",
        "unsure_title": "ATENCIÓN: No estoy seguro del plazo exacto",
        "tts_btn_play": "Escuchar en voz alta",
        "tts_btn_stop": "Detener voz",
        "tts_hint": "Lectura sin conexión usando la voz del navegador (dura menos de 1 minuto).",
        "tech_title": "Detalles técnicos y métricas (evaluación)",
        "sidebar_title": "Ajustes del modelo local",
    },
    "ca": {
        "page_title": "Entendre cartes i correus importants",
        "subtitle": "Ajuda de lectura en llenguatge clar, 100 % privada al teu ordinador.",
        "privacy_banner": (
            "Privacitat garantida (GDPR Art. 9): la teva carta o correu es processa només en memòria "
            "local i no es desa ni s'envia mai a servidors externs."
        ),
        "lang_label": "Idioma / Llengua",
        "font_label": "Mida de lletra",
        "font_opts": ["Gran (20 px)", "Molt gran (24 px)"],
        "input_mode": "Com vols introduir el missatge?",
        "mode_sample": "Triar un exemple",
        "mode_paste": "Enganxar el text",
        "mode_upload": "Pujar arxiu (.txt, .eml o .pdf)",
        "sample_label": "Selecciona un exemple real:",
        "paste_label": "Enganxa aquí el text complet de la carta o correu:",
        "upload_label": "Puja una carta o correu (.txt, .eml o .pdf):",
        "analyze_btn": "Explicar aquest missatge",
        "q1_title": "1. De què tracta aquest missatge?",
        "q2_title": "2. Què he de fer?",
        "q3_title": "3. Fins quan o en quin termini?",
        "source_title": "Frase exacta del missatge original",
        "unsure_title": "ATENCIÓ: No n'estic segur del termini exacte",
        "tts_btn_play": "Escoltar en veu alta",
        "tts_btn_stop": "Aturar veu",
        "tts_hint": "Lectura fora de línia amb la veu del navegador (dura menys d'1 minut).",
        "tech_title": "Detalls tècnics i mètriques (avaluació)",
        "sidebar_title": "Configuració del model local",
    },
}

BUILTIN_SAMPLES = {
    "Carta médica: kit de muestra (España)": "sample_health_kit_es.txt",
    "Carta médica: salida por edad (trampa 2 años)": "sample_exit_trap_es.txt",
    "Carta oficial BOE: subsanación (10 días vs recursos)": "sample_boe_subsanacion_es.txt",
    "Correo electrónico (.eml): pago anual IBI": "sample_ibi_email.eml",
    "Carta en català: requeriment ajut municipal": "sample_catalan_notice_ca.txt",
}


def _inject_accessible_css(font_px: int) -> None:
    st.markdown(
        f"""
        <style>
        html, body, [class*="css"] {{
            font-size: {font_px}px !important;
            line-height: 1.55 !important;
            color: #102030;
        }}
        .stButton > button {{
            font-size: {font_px}px !important;
            font-weight: 700 !important;
            padding: 0.7rem 1.4rem !important;
            border-radius: 10px !important;
            border: 2px solid #0F2942 !important;
            background-color: #0F2942 !important;
            color: #FFFFFF !important;
        }}
        .stButton > button:hover {{
            background-color: #19446E !important;
        }}
        .privacy-box {{
            background-color: #EDF6FF;
            border-left: 6px solid #0B4F8A;
            padding: 0.9rem 1.1rem;
            border-radius: 8px;
            color: #0B253C;
            margin-bottom: 1rem;
            font-size: {max(16, font_px - 2)}px;
        }}
        .ai-badge {{
            background-color: #F4F6F8;
            border: 1px solid #4A5568;
            padding: 0.65rem 1rem;
            border-radius: 8px;
            color: #1A202C;
            font-weight: 600;
            margin-bottom: 1rem;
            font-size: {max(16, font_px - 2)}px;
        }}
        .card-box {{
            background-color: #FFFFFF;
            border: 2px solid #1E3A5F;
            border-radius: 12px;
            padding: 1.15rem 1.35rem;
            margin-bottom: 1rem;
            color: #102030;
        }}
        .card-title {{
            font-size: {font_px + 2}px;
            font-weight: 800;
            color: #0F2942;
            margin-bottom: 0.45rem;
        }}
        .deadline-ok {{
            background-color: #E8F5E9;
            border: 2px solid #1B5E20;
            border-radius: 12px;
            padding: 1.15rem 1.35rem;
            margin-bottom: 1rem;
            color: #0F3814;
        }}
        .deadline-unsure {{
            background-color: #FFF4E5;
            border: 3px solid #9A4D00;
            border-radius: 12px;
            padding: 1.15rem 1.35rem;
            margin-bottom: 1rem;
            color: #4D2600;
        }}
        .quote-box {{
            background-color: #F8FAFC;
            border-left: 6px solid #334E68;
            padding: 0.95rem 1.2rem;
            border-radius: 8px;
            color: #102A43;
            font-style: italic;
            margin-bottom: 1rem;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def _render_read_aloud(card: OutputCard, lang: LanguageCode, labels: dict[str, str], font_px: int) -> None:
    """Offline browser Web Speech API player (R5 < 60s, zero external calls)."""
    speech_parts = [
        labels["q1_title"],
        card.topic,
        " ".join(card.plain_explanation_lines),
        labels["q2_title"],
        card.action_text,
        labels["q3_title"],
        card.deadline_display,
    ]
    full_speech = ". ".join(p.strip().rstrip(".") for p in speech_parts if p and p.strip())
    speech_json = json.dumps(full_speech)
    voice_lang = "ca-ES" if lang == "ca" else "es-ES"

    html_widget = f"""
    <div style="font-family: sans-serif; margin: 4px 0;">
      <button id="playBtn" onclick="speakCard()" style="
        font-size: {font_px}px; font-weight: 700; padding: 10px 18px;
        background: #14532D; color: #FFFFFF; border: 2px solid #052E16;
        border-radius: 10px; cursor: pointer; margin-right: 10px;">
        🔊 {html.escape(labels["tts_btn_play"])}
      </button>
      <button id="stopBtn" onclick="stopCard()" style="
        font-size: {font_px}px; font-weight: 700; padding: 10px 16px;
        background: #FFFFFF; color: #1E293B; border: 2px solid #334155;
        border-radius: 10px; cursor: pointer;">
        ⏹ {html.escape(labels["tts_btn_stop"])}
      </button>
      <div style="font-size: {max(14, font_px - 4)}px; color: #334155; margin-top: 6px;">
        {html.escape(labels["tts_hint"])}
      </div>
    </div>
    <script>
      const textToRead = {speech_json};
      const targetLang = "{voice_lang}";
      function speakCard() {{
        if (!('speechSynthesis' in window)) {{
          alert("Tu navegador no soporta lectura en voz alta.");
          return;
        }}
        window.speechSynthesis.cancel();
        const utter = new SpeechSynthesisUtterance(textToRead);
        utter.lang = targetLang;
        utter.rate = 0.90;
        const voices = window.speechSynthesis.getVoices();
        const match = voices.find(v => v.lang && v.lang.toLowerCase().startsWith(targetLang.slice(0,2)));
        if (match) utter.voice = match;
        window.speechSynthesis.speak(utter);
      }}
      function stopCard() {{
        if ('speechSynthesis' in window) window.speechSynthesis.cancel();
      }}
    </script>
    """
    components.html(html_widget, height=110)


def _detect_backend(
    choice: str, ollama_url: str, ollama_model: str, llama_url: str
):
    if choice == "Offline (plantillas y reglas)":
        return None
    if choice == "Ollama (local)":
        return OllamaBackend(base_url=ollama_url, model_name=ollama_model)
    if choice == "llama-server (GGUF local)":
        return LlamaServerBackend(base_url=llama_url, model_name="local-gguf")

    # Auto-detect local backend
    ollama = OllamaBackend(base_url=ollama_url, model_name=ollama_model)
    if ollama.is_available():
        return ollama
    llama = LlamaServerBackend(base_url=llama_url, model_name="local-gguf")
    if llama.is_available():
        return llama
    return None


def main() -> None:
    st.set_page_config(
        page_title="Entender cartas y correos | AHCT",
        page_icon="✉️",
        layout="centered",
    )

    with st.sidebar:
        lang_choice = st.radio(
            "Idioma / Llengua",
            options=["es", "ca"],
            format_func=lambda x: "Español (ES)" if x == "es" else "Català (CA)",
            horizontal=True,
        )
        font_choice = st.radio(
            UI_TEXT[lang_choice]["font_label"],
            options=[20, 24],
            format_func=lambda px: UI_TEXT[lang_choice]["font_opts"][0 if px == 20 else 1],
            horizontal=True,
        )
        st.divider()
        st.subheader(UI_TEXT[lang_choice]["sidebar_title"])
        backend_choice = st.selectbox(
            "Motor de procesamiento local",
            options=[
                "Automático (detectar Ollama / llama-server)",
                "Ollama (local)",
                "llama-server (GGUF local)",
                "Offline (plantillas y reglas)",
            ],
        )
        ollama_url = st.text_input("URL local Ollama", value="http://127.0.0.1:11434")
        ollama_model = st.selectbox(
            "Modelo local Ollama",
            options=["qwen2.5:3b", "salamandra-2b", "hdnh2006/BSC-LT-salamandra-2b-instruct"],
        )
        llama_url = st.text_input("URL local llama-server", value="http://127.0.0.1:8080")
        rule_mode: RuleMode = st.selectbox(
            "Regla de decisión ante dudas (Sec. 5.3)",
            options=["balanced", "strict", "permissive"],
            index=0,
        )  # type: ignore[assignment]
        use_verifier = st.checkbox(
            "Verificar plazos contra la carta original (K1/K7)",
            value=True,
        )
        st.caption(
            "Nota técnica: R6 (exportación automática al calendario) queda desactivado por "
            "seguridad (Riesgo K7: los plazos relativos legales no pueden convertirse en fecha sin "
            "conocer el día de llegada)."
        )

    _inject_accessible_css(font_choice)
    labels = UI_TEXT[lang_choice]  # type: ignore[index]

    st.title(f"✉️ {labels['page_title']}")
    st.write(labels["subtitle"])
    st.markdown(
        f'<div class="privacy-box">🔒 {html.escape(labels["privacy_banner"])}</div>',
        unsafe_allow_html=True,
    )

    mode = st.radio(
        labels["input_mode"],
        options=["sample", "upload", "paste"],
        format_func=lambda m: {
            "sample": labels["mode_sample"],
            "upload": labels["mode_upload"],
            "paste": labels["mode_paste"],
        }[m],
        horizontal=True,
    )

    doc_text: str | None = None
    doc_error: str | None = None

    if mode == "sample":
        sample_key = st.selectbox(labels["sample_label"], options=list(BUILTIN_SAMPLES.keys()))
        sample_path = SAMPLE_DIR / BUILTIN_SAMPLES[sample_key]
        if sample_path.exists():
            raw = sample_path.read_bytes()
            try:
                doc = parse_uploaded_file(raw, sample_path.name)
                doc_text = doc.body_text
                with st.expander("Ver texto original del ejemplo"):
                    st.text(doc_text)
            except UnreadableInputError as exc:
                doc_error = str(exc)
        else:
            doc_error = "No se encontró el archivo de ejemplo. Ejecute `python scripts/build_datasets.py`."
    elif mode == "upload":
        uploaded = st.file_uploader(
            labels["upload_label"],
            type=["txt", "eml", "pdf"],
            accept_multiple_files=False,
        )
        if uploaded is not None:
            try:
                doc = parse_uploaded_file(uploaded.getvalue(), uploaded.name)
                doc_text = doc.body_text
                with st.expander("Ver texto extraído (solo en memoria)"):
                    st.text(doc_text)
            except UnreadableInputError as exc:
                doc_error = str(exc)
    else:
        pasted = st.text_area(labels["paste_label"], height=210)
        if pasted.strip():
            try:
                doc = parse_text_input(pasted)
                doc_text = doc.body_text
            except UnreadableInputError as exc:
                doc_error = str(exc)

    if doc_error:
        st.error(doc_error)

    if st.button(labels["analyze_btn"], use_container_width=True):
        if not doc_text:
            st.warning("Introduce o selecciona primero una carta o correo.")
        else:
            try:
                backend = _detect_backend(backend_choice, ollama_url, ollama_model, llama_url)
                with st.spinner("Analizando localmente..."):
                    card = analyze_message(
                        text=doc_text,
                        language=lang_choice,  # type: ignore[arg-type]
                        backend=backend,
                        use_verifier=use_verifier,
                        rule_mode=rule_mode,
                        enable_readability_loop=True,
                    )
            except PrivacyViolationError as exc:
                st.error(str(exc))
                return
            except Exception as exc:
                st.error(
                    f"No se pudo completar la llamada al modelo local ({exc}). "
                    "Puede cambiar a modo Offline (plantillas y reglas) en la barra lateral."
                )
                return

            st.markdown(
                f'<div class="ai-badge">🤖 {html.escape(card.ai_disclosure)}</div>',
                unsafe_allow_html=True,
            )

            # Card 1: What is it about? (1 sentence per line)
            lines_html = "<br>".join(html.escape(line) for line in card.plain_explanation_lines)
            st.markdown(
                f"""
                <div class="card-box">
                  <div class="card-title">{html.escape(labels['q1_title'])}</div>
                  <p><strong>{html.escape(card.topic)}</strong></p>
                  <p>{lines_html}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

            # Card 2: What must I do?
            st.markdown(
                f"""
                <div class="card-box">
                  <div class="card-title">{html.escape(labels['q2_title'])}</div>
                  <p>{html.escape(card.action_text)}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

            # Card 3: By when?
            dl_class = "deadline-unsure" if card.is_unsure else "deadline-ok"
            dl_header = (
                f"⚠️ {labels['unsure_title']}"
                if card.is_unsure
                else labels["q3_title"]
            )
            st.markdown(
                f"""
                <div class="{dl_class}">
                  <div class="card-title">{html.escape(dl_header)}</div>
                  <p><strong>{html.escape(card.deadline_display)}</strong></p>
                </div>
                """,
                unsafe_allow_html=True,
            )

            # Verbatim original sentence (ISO 14971 Risk K6 control)
            st.markdown(
                f"""
                <div class="quote-box">
                  <strong>{html.escape(labels['source_title'])}:</strong><br>
                  “{html.escape(card.source_sentence)}”
                </div>
                """,
                unsafe_allow_html=True,
            )

            st.info(card.safety_footer)

            # R5 Offline Read-Aloud
            _render_read_aloud(card, lang_choice, labels, font_choice)  # type: ignore[arg-type]

            # Technical evaluation metrics expander
            with st.expander(labels["tech_title"]):
                c1, c2, c3, c4 = st.columns(4)
                c1.metric("INFLESZ (meta >= 65)", f"{card.inflesz_score:.1f}")
                c2.metric("Palabras (meta <= 80)", str(card.word_count))
                c3.metric("Motor", card.backend_used)
                c4.metric("Latencia", f"{card.latency_s:.2f} s")
                st.write(f"**Banda INFLESZ:** {card.inflesz_label}")
                st.write(f"**Decisión verificador:** `{card.decision}` | **Flags:** `{card.verification_flags}`")
                if card.baseline_summary:
                    st.write(
                        f"**Baseline Concept A:** Tier1={card.baseline_summary.tier1_matches} | "
                        f"Tier3={card.baseline_summary.tier3_matches}"
                    )


if __name__ == "__main__":
    main()
