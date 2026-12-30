"""Readable local OCR logs. Only the final page text can be included, never images or request headers."""
import html
import logging
import os
import re
from logging.handlers import TimedRotatingFileHandler
from pathlib import Path

logger = logging.getLogger("ocr_server")


def _enabled(name, default):
    return os.getenv(name, default).strip().lower() in {"true", "1", "yes", "on"}


SHOW_TEXT = _enabled("OCR_LOG_TEXT", "false")


def start():
    """Keep the live filename stable so a terminal can follow it across midnight."""
    logger.info("[Inspection] OCR_LOG_TEXT=%s | %s", SHOW_TEXT,
                "Page text is visible in logs" if SHOW_TEXT else "Summary only")
    if not _enabled("OCR_LOG_SAVE", "true") or any(
            isinstance(h, TimedRotatingFileHandler) for h in logger.handlers):
        return
    try:
        folder = Path(__file__).resolve().parent / (os.getenv("OCR_LOG_DIR") or "logs")
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / "ocr_server.log"
        handler = TimedRotatingFileHandler(
            path, when="midnight", backupCount=7, encoding="utf-8", errors="backslashreplace")
        handler.setFormatter(logging.Formatter("%(asctime)s | %(levelname)-7s | %(name)s | %(message)s"))
        logger.addHandler(handler)
        logger.info("OCR messages are also saved to %s", path)
    except (OSError, ValueError) as exc:
        logger.warning("Could not open OCR log file (%s). Continuing with console output.", exc)


def safe(text):
    return re.sub(r"[\x00-\x1f\x7f-\x9f\u2028\u2029]", " ", str(text))


def _readable(markdown):
    # Chandra emits HTML tables. Keep the cells in reading order on one line per row.
    text = re.sub(r"data:image/[^;\s]+;base64,[A-Za-z0-9+/=]+", "[image]", markdown, flags=re.I)
    text = re.sub(r"</tr>|<br\s*/?>", "\n", text, flags=re.I)
    text = re.sub(r"</t[dh]>", " | ", text, flags=re.I)
    text = re.sub(r"</?(?:table|thead|tbody|tr|td|th)\b[^>]*>", "", text, flags=re.I)
    return html.unescape(text).strip()


def page(doc_id, pg):
    """Format one complete page as one log record, even for concurrent documents."""
    try:
        flags = []
        if pg.blank:
            flags.append("BLANK - skipped")
        elif not pg.markdown.strip():
            flags.append("NO TEXT - check the scan")
        if pg.retried:
            flags.append("retried")
        if pg.truncated:
            flags.append("TRUNCATED - check end of page")
        if pg.unread:
            flags.append("NOT READ - a teacher has to check it")
        unsure = [w for block in pg.blocks for w in block.get("unsure") or []]
        details = ""
        if SHOW_TEXT and pg.markdown.strip():
            text = _readable(pg.markdown)
            details = "\n      OCR | " + "\n          | ".join(safe(row) for row in text.splitlines())
            if unsure:
                details += "\n   Unsure | " + ", ".join(
                    f"{safe(w.get('text', ''))} ({w.get('p', '?')})" for w in unsure)
        logger.info("[doc %s] Page %d | %s | %dx%d | confidence %.2f | %d characters | %d blocks"
                    " | %d uncertain words%s", doc_id, pg.page, ", ".join(flags) or "read",
                    pg.width, pg.height, pg.confidence, len(pg.markdown), len(pg.blocks), len(unsure), details)
    except Exception as exc:
        logger.warning("[doc %s] Could not format page log (%s)", doc_id, type(exc).__name__)
