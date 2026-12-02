"""In-memory parsers for pasted text, .txt, .eml emails, and .pdf letters.

Privacy guarantee (GDPR Art. 5 & Art. 25, Requirement R3):
All uploaded bytes are parsed strictly in RAM and never written to disk.
"""

from __future__ import annotations

import email
import email.policy
import html
import io
import re

from pypdf import PdfReader

from src.schemas import MailDocument, UnreadableInputError


def _clean_whitespace(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _strip_html(raw_html: str) -> str:
    txt = re.sub(r"<(script|style)[^>]*>.*?</\1>", " ", raw_html, flags=re.S | re.I)
    txt = re.sub(r"<br\s*/?>", "\n", txt, flags=re.I)
    txt = re.sub(r"</p\s*>", "\n\n", txt, flags=re.I)
    txt = re.sub(r"<[^>]+>", " ", txt)
    return _clean_whitespace(html.unescape(txt))


def parse_text_input(
    text: str, filename: str = "pasted_text.txt", source_format: str = "text"
) -> MailDocument:
    """Normalize plain pasted text or .txt content."""
    cleaned = _clean_whitespace(text)
    if len(re.findall(r"[A-Za-zÁÉÍÓÚÜÑáéíóúüñÀÈÌÒÙàèìòùÇç]", cleaned)) < 10:
        raise UnreadableInputError(
            "El texto está vacío o no contiene suficiente texto legible para analizar."
        )
    words = len(re.findall(r"\b\w+\b", cleaned, flags=re.UNICODE))
    return MailDocument(
        source_format=source_format,  # type: ignore[arg-type]
        filename=filename,
        body_text=cleaned,
        word_count=words,
    )


def parse_txt_bytes(raw_bytes: bytes, filename: str = "letter.txt") -> MailDocument:
    """Decode .txt bytes using UTF-8 with Latin-1 fallback."""
    for enc in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
        try:
            decoded = raw_bytes.decode(enc)
            return parse_text_input(decoded, filename=filename, source_format="txt")
        except UnicodeDecodeError:
            continue
    raise UnreadableInputError(f"No se pudo decodificar el archivo de texto '{filename}'.")


def parse_eml_bytes(raw_bytes: bytes, filename: str = "email.eml") -> MailDocument:
    """Parse an RFC 5322 / MIME .eml email strictly in memory."""
    try:
        msg = email.message_from_bytes(raw_bytes, policy=email.policy.default)
    except Exception as exc:
        raise UnreadableInputError(f"El archivo .eml '{filename}' no es válido: {exc}") from exc

    subject = str(msg.get("Subject", "") or "").strip()
    sender = str(msg.get("From", "") or "").strip()
    date_hdr = str(msg.get("Date", "") or "").strip()

    plain_parts: list[str] = []
    html_parts: list[str] = []

    if msg.is_multipart():
        for part in msg.walk():
            ctype = part.get_content_type()
            disp = str(part.get("Content-Disposition", "") or "").lower()
            if "attachment" in disp:
                continue
            try:
                payload = part.get_content()
            except Exception:
                raw_part = part.get_payload(decode=True)
                payload = raw_part.decode("utf-8", errors="replace") if raw_part else ""
            if not isinstance(payload, str):
                continue
            if ctype == "text/plain":
                plain_parts.append(payload)
            elif ctype == "text/html":
                html_parts.append(_strip_html(payload))
    else:
        try:
            payload = msg.get_content()
        except Exception:
            raw_part = msg.get_payload(decode=True)
            payload = raw_part.decode("utf-8", errors="replace") if raw_part else ""
        if isinstance(payload, str):
            if msg.get_content_type() == "text/html":
                html_parts.append(_strip_html(payload))
            else:
                plain_parts.append(payload)

    body = _clean_whitespace("\n\n".join(plain_parts) if plain_parts else "\n\n".join(html_parts))
    if len(re.findall(r"[A-Za-zÁÉÍÓÚÜÑáéíóúüñÀÈÌÒÙàèìòùÇç]", body)) < 10:
        raise UnreadableInputError(
            f"El correo '{filename}' no contiene texto legible en el cuerpo."
        )

    header_lines: list[str] = []
    if subject:
        header_lines.append(f"Asunto: {subject}")
    if sender:
        header_lines.append(f"De: {sender}")
    full_text = ("\n".join(header_lines) + "\n\n" + body).strip() if header_lines else body
    words = len(re.findall(r"\b\w+\b", full_text, flags=re.UNICODE))

    return MailDocument(
        source_format="eml",
        filename=filename,
        subject=subject,
        sender=sender,
        date_header=date_hdr,
        body_text=full_text,
        word_count=words,
    )


def parse_pdf_bytes(raw_bytes: bytes, filename: str = "letter.pdf") -> MailDocument:
    """Extract embedded text from PDF bytes in memory; fail clearly on image scans."""
    try:
        reader = PdfReader(io.BytesIO(raw_bytes))
    except Exception as exc:
        raise UnreadableInputError(
            f"No se pudo abrir el PDF '{filename}'. Puede estar dañado o cifrado ({exc})."
        ) from exc

    pages_text: list[str] = []
    for page in reader.pages:
        txt = page.extract_text() or ""
        if txt.strip():
            pages_text.append(txt)

    combined = _clean_whitespace("\n\n".join(pages_text))
    alpha_chars = len(re.findall(r"[A-Za-zÁÉÍÓÚÜÑáéíóúüñÀÈÌÒÙàèìòùÇç]", combined))
    if alpha_chars < 15:
        raise UnreadableInputError(
            f"El PDF '{filename}' no contiene texto seleccionable (posiblemente es un escaneo "
            "en imagen). Por seguridad no se intenta adivinar el contenido: pegue el texto o use "
            "un PDF con texto."
        )
    words = len(re.findall(r"\b\w+\b", combined, flags=re.UNICODE))
    return MailDocument(
        source_format="pdf",
        filename=filename,
        body_text=combined,
        word_count=words,
    )


def parse_uploaded_file(raw_bytes: bytes, filename: str) -> MailDocument:
    """Dispatch uploaded .txt, .eml, or .pdf bytes to the appropriate in-memory parser."""
    lower = filename.lower()
    if lower.endswith(".pdf"):
        return parse_pdf_bytes(raw_bytes, filename=filename)
    if lower.endswith(".eml"):
        return parse_eml_bytes(raw_bytes, filename=filename)
    if lower.endswith(".txt"):
        return parse_txt_bytes(raw_bytes, filename=filename)
    raise UnreadableInputError(
        f"Formato no compatible para '{filename}'. Use texto pegado, .txt, .eml o .pdf."
    )
