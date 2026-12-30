"""ocr_layout.py — each page's layout blocks as the evaluator needs them (schema "viaexam.ocr/v1").

Chandra's ocr_layout output is HTML: one top-level <div> per block, with data-label (what the block
is) and data-bbox (where it is: x0 y0 x1 y1 on a 0–1000 grid of the image the model was given).
The server used to keep only the markdown, so the evaluator had to guess drawings, page regions and
headers back out of one string, and the OCR model's own description of a drawing reached the marking
model as if the student had written it. Each block is now kept:

  kind         text | heading | math | chemistry | table | drawing | header | footer
  label        Chandra's own label (Text, Equation-Block, Diagram, …)
  bbox         [x0, y0, x1, y1] on a 0–1000 grid of the UPRIGHT page: the page as rendered from the
               PDF or as photographed (after its EXIF turn), before the server's deskew. A caller
               crops the block from its own render of the page, at any resolution.
  text         the block's markdown, the same text combined_markdown has for it ("" for a drawing)
  description  a drawing only: what the OCR wrote for it (caption, alt text, labels, mermaid) —
               the OCR model's words, never the student's
  unsure       words and numbers the OCR model read with low confidence: its guesses at unclear
               writing ({"text", "p"}; p = the model's probability for the least sure token)

Pure Python (bs4 and Chandra's markdown converter): no model, no torch.
"""

from __future__ import annotations

import bisect
import html
import math
import re
import unicodedata
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

from bs4 import BeautifulSoup

try:
    from chandra.output import parse_markdown
except ImportError:          # the server refuses to start without chandra; tests may not have it
    parse_markdown = None

SCHEMA = "viaexam.ocr/v1"

# Chandra's labels (chandra/prompts.py) → what the evaluator does with the block.
KIND_BY_LABEL = {
    "Text": "text", "List-Group": "text", "Caption": "text", "Footnote": "text", "Complex-Block": "text",
    "Form": "text", "Code-Block": "text", "Bibliography": "text", "Table-Of-Contents": "text",
    "Section-Header": "heading",
    "Equation-Block": "math",
    "Chemical-Block": "chemistry",
    "Table": "table",
    "Image": "drawing", "Figure": "drawing", "Diagram": "drawing",
    "Page-Header": "header", "Page-Footer": "footer",
}
DRAWING_LABELS = {label for label, kind in KIND_BY_LABEL.items() if kind == "drawing"}

# The start of every block <div> (one carrying data-label). Blocks are cut at these, so a block
# with nested divs stays whole and a stray nested block becomes its own.
_BLOCK_START_RE = re.compile(r"<div\b[^>]*\bdata-label\s*=\s*[\"'][^\"']*[\"'][^>]*>", re.IGNORECASE)
_IMG_MD_RE = re.compile(r"!\[[^\]]*\]\([^)]*\)")
# The characters of one "word" for an unsure fragment: a word, or a number with its decimal point,
# sign and the operators written against it ("2/0.5"). LaTeX braces end it: 10^{-19} gives "-19".
_WORD_CHARS = re.compile(r"[\w.,/^+\-−·'′]")

MAX_UNSURE_PER_BLOCK = 20


@dataclass
class Block:
    kind: str
    label: str
    bbox: Optional[List[int]]
    text: str = ""
    description: str = ""
    unsure: List[Dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {"kind": self.kind, "label": self.label, "bbox": self.bbox, "text": self.text}
        if self.kind == "drawing":
            out["description"] = self.description
        if self.unsure:
            out["unsure"] = self.unsure
        return out


def _parse_bbox(value: Optional[str]) -> Optional[List[int]]:
    """'x0 y0 x1 y1' on the 0–1000 grid → [x0, y0, x1, y1] (ordered, clamped), or None."""
    try:
        nums = [int(round(float(v))) for v in str(value).replace(",", " ").split()]
    except (TypeError, ValueError):
        return None
    if len(nums) != 4:
        return None
    x0, x1 = sorted(min(max(n, 0), 1000) for n in (nums[0], nums[2]))
    y0, y1 = sorted(min(max(n, 0), 1000) for n in (nums[1], nums[3]))
    if x1 <= x0 or y1 <= y0:
        return None
    return [x0, y0, x1, y1]


def rotated_size(size: Tuple[int, int], angle: float) -> Tuple[float, float]:
    """The canvas PIL's rotate(angle, expand=True) gives a W×H image."""
    w, h = size
    a = math.radians(angle)
    c, s = abs(math.cos(a)), abs(math.sin(a))
    return w * c + h * s, w * s + h * c


def to_upright(bbox: Optional[List[int]], angle: float, upright_size: Optional[Tuple[int, int]]) -> Optional[List[int]]:
    """A bbox on the 0–1000 grid of the deskewed page (turned `angle` degrees counter-clockwise by
    PIL, canvas expanded) → the same region on the 0–1000 grid of the upright page, so it can be cut
    from any render of the page. The corners are turned back and their bounding box kept."""
    if bbox is None or not angle or not upright_size or min(upright_size) <= 0:
        return bbox
    w, h = upright_size
    rw, rh = rotated_size(upright_size, angle)
    a = math.radians(angle)
    c, s = math.cos(a), math.sin(a)
    xs, ys = [], []
    for u, v in ((bbox[0], bbox[1]), (bbox[2], bbox[1]), (bbox[0], bbox[3]), (bbox[2], bbox[3])):
        dx, dy = u / 1000 * rw - rw / 2, v / 1000 * rh - rh / 2
        # PIL turns a point (dx, dy) about the centre to (dx·c + dy·s, −dx·s + dy·c) (y down);
        # this is the inverse.
        xs.append(dx * c - dy * s + w / 2)
        ys.append(dx * s + dy * c + h / 2)
    x0, x1 = max(0.0, min(xs)), min(float(w), max(xs))
    y0, y1 = max(0.0, min(ys)), min(float(h), max(ys))
    out = [int(round(x0 / w * 1000)), int(round(y0 / h * 1000)), int(round(x1 / w * 1000)), int(round(y1 / h * 1000))]
    return out if out[2] > out[0] and out[3] > out[1] else bbox


# ── Question numbers Chandra's markdown converter loses ───────────────────────────────────────────
# It drops the number a student wrote before a list item and counts from 1 itself, so "3) … 5) …" came
# out as "1. … 2. …" and "a) …" as "1. a) …": other questions' numbers. And it leaves out page headers,
# where the "Q.3" written beside the printed "Q. No." can end up.
_OWN_NUMBER = re.compile(r"\s*(?:[(\[]?\s*(?:\d{1,3}|[०-९]{1,3}|[A-Za-z]|[ivxIVX]{2,6}|[अ-ह])\s*[.)\]:](?!\d)|[①-⑳]"
                         r"|Q(?:ue(?:s(?:tion)?)?)?\s*[.\-:)]*\s*\d)")
_PRINTED_NUMBER = re.compile(r"\bQ\.?\s*No\b\.?|प्र\.?\s*क्र\.?", re.IGNORECASE)
_QUESTION_NUMBER = re.compile(r"(?:^|[\s|(\[])(?:Q|Que|Ques|Question|Ans|Answer|प्र|प्रश्न)\s*[.\-:)\]]*\s*[\d०-९]{1,2}(?!\d)",
                              re.IGNORECASE)
_ROMAN = ((10, "x"), (9, "ix"), (5, "v"), (4, "iv"), (1, "i"))


def _counted(n: int, kind: str) -> str:
    """The n-th item's number in a list of this type attribute (1, a, A, i, I)."""
    if kind.lower() == "a" and 1 <= n <= 26:
        letter = "abcdefghijklmnopqrstuvwxyz"[n - 1]
        return letter.upper() if kind == "A" else letter
    if kind.lower() == "i" and 1 <= n <= 39:
        out = ""
        for value, numeral in _ROMAN:
            while n >= value:
                out, n = out + numeral, n - value
        return out.upper() if kind == "I" else out
    return str(n)


def _int(value: Any, otherwise: int) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return otherwise


def keep_list_numbers(raw: str) -> str:
    """`raw` with every numbered list as lines that carry their own numbers. A list the converter
    would number the same way is left as it is."""
    if "<ol" not in raw.lower():
        return raw
    soup = BeautifulSoup(raw, "html.parser")
    changed = False
    for ol in soup.find_all("ol"):
        items = ol.find_all("li", recursive=False)
        kind = str(ol.get("type") or "1")
        n = count = _int(ol.get("start"), 1)
        numbers, same = [], kind == "1"
        for li in items:
            n = _int(li.get("value"), n)
            text = li.get_text()
            if _OWN_NUMBER.match(text):
                plain = re.match(r"\s*(\d+)[.)]\s", text)
                numbers.append("")
                same = same and plain is not None and int(plain.group(1)) == count
            else:
                numbers.append(_counted(n, kind) + ". ")
                same = same and n == count
            n, count = n + 1, count + 1
        if same:
            continue
        for li, own in zip(items, numbers):
            first = next((c for c in li.contents if str(c).strip()), None)
            (first if getattr(first, "name", None) == "p" else li).insert(0, own)
            li.name = "div"
        ol.name = "section"             # not a div: the converter takes top-level divs for the page's blocks
        changed = True
    return str(soup) if changed else raw


def _has_question_number(text: str) -> bool:
    return bool(_QUESTION_NUMBER.search(_PRINTED_NUMBER.sub(" ", text)))


def readable(raw: str) -> str:
    """One page's raw output, ready for the markdown converter: list numbers kept, and a page header or
    footer that holds a question number made a text block."""
    starts = list(_BLOCK_START_RE.finditer(raw))
    for i in reversed(range(len(starts))):
        tag = starts[i].group(0)
        end = starts[i + 1].start() if i + 1 < len(starts) else len(raw)
        if re.search(r"page-(?:header|footer)", tag, re.IGNORECASE):
            if _has_question_number(BeautifulSoup(raw[starts[i].end():end], "html.parser").get_text(" ")):
                tag = re.sub(r"page-(?:header|footer)", "Text", tag, flags=re.IGNORECASE)
                raw = raw[:starts[i].start()] + tag + raw[starts[i].end():]
    return keep_list_numbers(raw)


def _markdown(div_html: str, headers: bool) -> str:
    if parse_markdown is None:
        return BeautifulSoup(div_html, "html.parser").get_text(" ", strip=True)
    return parse_markdown(keep_list_numbers(div_html), include_headers_footers=headers)


def _drawing_description(div) -> str:
    """What the OCR wrote for a drawing: alt texts, then the visible text (labels, mermaid, data)."""
    alts = [img.get("alt", "").strip() for img in div.find_all("img") if img.get("alt", "").strip()]
    for img in div.find_all("img"):
        img.decompose()
    visible = _IMG_MD_RE.sub(" ", _markdown(str(div), headers=False)) if div.get_text(strip=True) else ""
    parts = alts + ([visible.strip()] if visible.strip() else [])
    return re.sub(r"[ \t]+", " ", "\n".join(parts)).strip()


def _in_tag(raw: str, pos: int) -> bool:
    """Whether position `pos` of the raw HTML is inside a tag (an attribute such as data-bbox)."""
    return raw.rfind("<", 0, pos + 1) > raw.rfind(">", 0, pos + 1)


def _word_char(ch: str) -> bool:
    """Part of a word or number: letters and digits, what is written against a number, and the
    vowel signs, anusvara and virama of Indic scripts (Unicode marks, which \\w leaves out)."""
    return bool(_WORD_CHARS.match(ch)) or unicodedata.category(ch).startswith("M")


def _text_runs(raw: str, start: int, end: int) -> List[Tuple[int, int]]:
    """raw[start:end] without its markup: the runs of text between tags, outer spaces trimmed. A
    token carries the space before it (" स"), and that space must not join the word before it."""
    runs: List[Tuple[int, int]] = []
    lo: Optional[int] = None
    for i in range(start, end + 1):
        is_text = i < end and raw[i] not in "<>" and not _in_tag(raw, i)
        if is_text and lo is None:
            lo = i
        elif not is_text and lo is not None:
            a, b = lo, i
            while a < b and raw[a].isspace():
                a += 1
            while b > a and raw[b - 1].isspace():
                b -= 1
            if b > a:
                runs.append((a, b))
            lo = None
    return runs


def _fragment(raw: str, start: int, end: int) -> str:
    """The word or number around raw[start:end], as the reader sees it ("" when it is markup)."""
    lo, hi = start, end
    while lo > 0 and _word_char(raw[lo - 1]) and not _in_tag(raw, lo - 1):
        lo -= 1
    while hi < len(raw) and _word_char(raw[hi]) and not _in_tag(raw, hi):
        hi += 1
    text = raw[lo:hi]
    if "\\" in text or (lo > 0 and raw[lo - 1] == "\\"):
        return ""                                   # a LaTeX command name (\frac, \times)
    amp = raw.rfind("&", max(0, lo - 2), lo)
    if amp >= 0 and re.match(r"&#?\w+;", raw[amp:hi + 1]):
        return ""                                   # an HTML entity (&amp;), not writing
    text = html.unescape(text).strip().lstrip(".,/^+·'′").rstrip(".,/^+-−·'′")   # a leading minus is the sign
    return text if re.search(r"\w", text) else ""


def unsure_by_block(raw: str, starts: Sequence[int], spans: Sequence[Tuple[int, int, float]]) -> Dict[int, List[Dict[str, Any]]]:
    """Low-confidence token spans (start, end, p) in the raw output → per block index, the words and
    numbers they fall in: {"text", "p"}, least sure first, without markup and without repeats."""
    out: Dict[int, Dict[str, float]] = {}
    for start, end, p in spans:
        if start < 0 or end <= start or end > len(raw):
            continue
        for a, b in _text_runs(raw, start, end):
            block = bisect.bisect_right(starts, a) - 1
            if block < 0:
                continue
            text = _fragment(raw, a, b)
            if text:
                seen = out.setdefault(block, {})
                seen[text] = min(p, seen.get(text, 1.0))
    return {b: [{"text": t, "p": round(p, 3)} for t, p in sorted(words.items(), key=lambda tp: tp[1])][:MAX_UNSURE_PER_BLOCK]
            for b, words in out.items()}


def page_blocks(raw: str, angle: float = 0.0, upright_size: Optional[Tuple[int, int]] = None,
                unsure_spans: Sequence[Tuple[int, int, float]] = ()) -> List[Block]:
    """The blocks of one page's raw ocr_layout output, in the model's reading order."""
    if not raw:
        return []
    starts = [m.start() for m in _BLOCK_START_RE.finditer(raw)]
    unsure = unsure_by_block(raw, starts, unsure_spans) if unsure_spans else {}
    blocks: List[Block] = []
    for i, start in enumerate(starts):
        end = starts[i + 1] if i + 1 < len(starts) else len(raw)
        piece = raw[start:end]
        div = BeautifulSoup(piece, "html.parser").find("div")
        if div is None:
            continue
        label = (div.get("data-label") or "").strip() or "Text"
        if label == "Blank-Page":
            continue
        kind = KIND_BY_LABEL.get(label, "text")
        in_header = kind in ("header", "footer")
        if in_header and _has_question_number(div.get_text(" ")):
            kind = "text"
        bbox = to_upright(_parse_bbox(div.get("data-bbox")), angle, upright_size)
        if kind == "drawing":
            block = Block(kind, label, bbox, description=_drawing_description(div))
        else:
            text = _markdown(str(div), headers=in_header)
            if not text.strip():
                continue
            block = Block(kind, label, bbox, text=text)
        block.unsure = unsure.get(i, [])
        blocks.append(block)
    return blocks
