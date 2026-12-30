"""ocr_reread.py — the pages Chandra could not read, and what is changed to read them again.

A printed answer booklet has ruled lines, margin lines and rows of "Q. No." boxes: one big empty
table. On some of its pages Chandra writes that table, empty cell after empty cell up to the token
limit, and the student's answers never come (Science 10 A, Dec 2026: 13 of 46 booklet pages lost,
none of 12 on plain paper; the handwriting on them is neat). Chandra always takes its likeliest
token, so the same picture gives the same text every time: reading a page again only helps when
something is changed.

  StopRepeats       ends a page once it only repeats itself, instead of at the token limit
  PageInk, Pen      the page without its printed lines, and the handwriting on it
  problem()         why a page must be read again ("" when all its writing was read)
  ATTEMPTS          what is changed each time, in order
  NoTables          Chandra may not write a table

numpy, Pillow and torch; the model is not used here.
"""

from __future__ import annotations

import re
import statistics
import unicodedata
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from PIL import Image

try:
    from transformers import LogitsProcessor as _Processor, StoppingCriteria as _Criteria
except ImportError:          # tests without transformers
    _Processor = _Criteria = object


@dataclass(frozen=True)
class Attempt:
    """One more reading of a page, and what is different in it."""
    name: str                    # in the log, the dashboard and LangSmith
    clean: bool = False          # the picture without its printed lines
    tables: bool = True          # Chandra may write a table
    temperature: float = 0.0     # above 0: not always the likeliest token


# Each changes something else, so that what defeats one does not defeat the next. The last is what
# Chandra's own vLLM server does with a page that repeats itself; its Hugging Face code never retries.
ATTEMPTS: Tuple[Attempt, ...] = (
    Attempt("printed lines removed", clean=True),
    Attempt("no tables allowed", tables=False),
    Attempt("printed lines removed, no tables, temperature 0.4", clean=True, tables=False, temperature=0.4),
)

# ── The text Chandra wrote ────────────────────────────────────────────────────────────────────────

EMPTY_CELLS = 32                 # this many empty table cells in a row are a grid, not an answer
_CELLS_ONLY = re.compile(r"\s+|<br\s*/?>|</?(?:tr|tbody|thead)\b[^>]*>", re.I)
_CELL = re.compile(r"<(/?)t[dh]\b[^>]*>", re.I)
_MARKUP = re.compile(r"!\[[^\]]*\]\([^)]*\)|<[^>]+>|&lt;/?t\w*")
_BLOCK = re.compile(r"<div\b[^>]*\bdata-label\s*=[^>]*>", re.I)
_DRAWING = re.compile(r"data-label\s*=\s*[\"'](?:Image|Figure|Diagram)[\"']", re.I)
_BOX = re.compile(r"data-bbox\s*=\s*[\"']\s*(\d+)[\s,]+(\d+)[\s,]+(\d+)[\s,]+(\d+)", re.I)
# What these booklets print on every page. It is not the student's writing.
_PRINTED = re.compile(r"do not write your name or seat no\.? below this line|या पानावर बैठक क्रमांक किंवा नाव लिहू नये"
                      r"|\bQ\.?\s*No\b\.?|प्र\.?\s*क्र\.?", re.I)


def _repeated_tail(raw: str, shortest: int = 300, longest_period: int = 400) -> int:
    """Where the end of `raw` starts to be one short piece again and again (three times or more, at
    least `shortest` characters); −1 when it does not."""
    text = raw.rstrip()
    for period in range(1, longest_period + 1):
        need = max(shortest, 3 * period)
        if len(text) < need:
            break
        tail = text[-need:]
        if tail[period:] == tail[:-period]:
            start = len(text) - need
            while start > 0 and text[start - 1] == text[start - 1 + period]:
                start -= 1
            return start + period                # the piece itself is kept once
    return -1


def repeats(raw: str) -> bool:
    """The output ends in a short piece again and again, or has a grid of empty table cells in it."""
    if _repeated_tail(raw) >= 0:
        return True
    cells = _CELL.sub(r"<\1td>", _CELLS_ONLY.sub("", raw))
    return "<td></td>" * EMPTY_CELLS in cells


def without_repeats(raw: str) -> str:
    """`raw` without the repeated piece at its end."""
    start = _repeated_tail(raw)
    return raw if start < 0 else re.sub(r"<[^<>]*$", "", raw[:start])


def letters(markdown: str) -> int:
    """Letters, vowel signs and digits the student wrote, as read: no markup and none of the booklet's
    own words."""
    text = _PRINTED.sub(" ", _MARKUP.sub(" ", markdown))
    return sum(1 for ch in text if unicodedata.category(ch)[0] in "LMN")


def drawings(raw: str) -> List[Tuple[int, int, int, int]]:
    """The boxes (0–1000) of the drawings Chandra found. A "drawing" as large as the page is not one: it
    is what Chandra can call a page it did not read."""
    boxes = [tuple(int(n) for n in box.groups()) for box in
             (_BOX.search(tag) for tag in _BLOCK.findall(raw) if _DRAWING.search(tag)) if box]
    return [(x0, y0, x1, y1) for x0, y0, x1, y1 in boxes if 0 < (x1 - x0) * (y1 - y0) < PAGE_WIDE]


# ── The page itself ───────────────────────────────────────────────────────────────────────────────
# Measured on 60 scanned and photographed answer pages (blue, black and violet pen, pencil), in how
# much darker than the paper a pixel is in green light, 0–255: printed lines and text 35–75, pen and
# pencil 95–120. The booklets print in cyan or pink, which is much darker in one colour than the other.

PAGE = 2048                      # the page height at which the pixel counts below were taken
PAGE_WIDE = 800_000              # 80% of the page's 1000 × 1000
_FAINT = 16                      # darker than the paper by this: something is there
_PEN = 80                        # pen or pencil
_SAME_COLOUR = 0.66              # pen: red and green light are held back about equally

NO_PEN = 300                     # below: no handwriting (print alone gives up to 170, "(3) → ?" 570)
LITTLE_PEN = 1500                # below: a label or two words at most
PEN_PER_LETTER = 400             # above: writing is missing (69–186 on the 43 pages that were read, up to
                                 # 240 at the CPU's 1536 px; the 13 lost pages: 9,900–50,000 and no letter)


@dataclass(frozen=True)
class Pen:
    """The handwriting on a page."""
    on: np.ndarray               # its pixels
    scale: float = 1.0           # what one of them counts for on a page 2048 pixels high

    def pixels(self, outside: Sequence[Tuple[int, int, int, int]] = ()) -> int:
        """How much there is, without what lies in the boxes (0–1000) `outside`."""
        on = self.on
        if outside:
            on = on.copy()
            h, w = on.shape
            for x0, y0, x1, y1 in outside:
                on[y0 * h // 1000:-(-y1 * h // 1000), x0 * w // 1000:-(-x1 * w // 1000)] = False
        return int(round(int(on.sum()) * self.scale))


def _paper(channel: np.ndarray, tile: int = 32) -> np.ndarray:
    """How light the paper is around each pixel: a photo is darker in one corner than in the other."""
    h, w = channel.shape
    rows, cols = -(-h // tile), -(-w // tile)
    tiles = np.pad(channel, ((0, rows * tile - h), (0, cols * tile - w)), mode="edge")
    tiles = tiles.reshape(rows, tile, cols, tile).swapaxes(1, 2).reshape(rows, cols, -1)
    light = np.percentile(tiles[:, :, ::5], 85, axis=2).astype(np.uint8)
    return np.asarray(Image.fromarray(light).resize((w, h), Image.Resampling.BICUBIC), dtype=np.int16)


def _count(on: np.ndarray, length: int) -> np.ndarray:
    """How many of the `length` pixels around each pixel, along its row, are on."""
    half = length // 2
    total = np.cumsum(np.pad(on, ((0, 0), (half + 1, length - half - 1))), axis=1, dtype=np.int32)
    return total[:, length:] - total[:, :-length]


def _shifted(on: np.ndarray, rows: int) -> np.ndarray:
    out = np.zeros_like(on)
    if rows > 0:
        out[rows:] = on[:-rows]
    else:
        out[:rows] = on[-rows:]
    return out


def _grown(on: np.ndarray, by: int) -> np.ndarray:
    """`on` with every pixel up to `by` away."""
    out = on.copy()
    for axis in (0, 1):
        flat = out if axis == 0 else out.T
        grown = flat.copy()
        for k in range(1, by + 1):
            grown[k:] |= flat[:-k]
            grown[:-k] |= flat[k:]
        out = grown if axis == 0 else grown.T
    return out


def _lines(on: np.ndarray, green: np.ndarray, length: int, thick: int) -> Tuple[np.ndarray, np.ndarray]:
    """The pixels along thin straight lines that run with the rows, and how dark their middles are."""
    tall = on | _shifted(on, 1) | _shifted(on, -1)                    # a line is never perfectly level
    core = _count(tall, length) >= 0.93 * length
    if not core.any():
        return core, green[core]
    # A shaded drawing or a dark box is dark above and below as well. (A double line is so on one side.)
    core &= ~((_count(_shifted(on, thick), length) > length // 2) & (_count(_shifted(on, -thick), length) > length // 2))
    middle = core & on
    for k in (1, 2):
        middle[k:] &= green[k:] >= green[:-k]
        middle[:-k] &= green[:-k] >= green[k:]
    return _count(core, 2 * length) > 0, green[middle]                # to its ends, and across gaps


class PageInk:
    """What is on an upright page: its printed lines and its handwriting.

    pen             the handwriting
    without_lines() the page without its printed lines; the pen strokes across them stay"""

    def __init__(self, img: Image.Image) -> None:
        self.rgb = np.asarray(img.convert("RGB")).astype(np.int16)
        self.paper = np.stack([_paper(self.rgb[..., c].astype(np.uint8)) for c in range(3)], axis=2)
        ink = self.paper - self.rgb
        self.red, self.green, darkest = ink[..., 0], ink[..., 1], ink.max(axis=2)
        h, w = darkest.shape
        on = darkest > _FAINT
        length, thick = max(24, w // 16), max(4, h // 250)
        level, dark_level = _lines(on, self.green, length, thick)
        upright, dark_upright = _lines(np.ascontiguousarray(on.T), np.ascontiguousarray(self.green.T), length, thick)
        self.on, self.line, self.long = on, (level | upright.T) & (darkest > _FAINT // 3), length
        self.middles = np.concatenate([dark_level, dark_upright])

    @property
    def pen(self) -> Pen:
        h, w = self.line.shape
        pen = (self.green > _PEN) & (self.green > _SAME_COLOUR * self.red) & (self.red > _SAME_COLOUR * self.green) & ~self.line
        inner = np.zeros_like(pen)                                    # not the shadow along the page's edge
        inner[h // 40:h - h // 40, w // 40:w - w // 40] = pen[h // 40:h - h // 40, w // 40:w - w // 40]
        return Pen(inner, (PAGE / max(h, w)) ** 2)

    def without_lines(self) -> Image.Image:
        if self.middles.size < 200:
            return Image.fromarray(self.rgb.astype(np.uint8))
        printed = float(np.median(self.middles))
        spread = 1.4826 * float(np.median(np.abs(self.middles - printed)))
        strokes = self.green[self.on & ~self.line]
        strokes = strokes[strokes > printed + 2 * spread]
        pen = float(np.median(strokes)) if strokes.size > 200 else 0.0
        # On a line, what is darker than this is the pen crossing it.
        dark = self.green > max(printed + 2 * spread, (printed + pen) / 2 if pen else printed + 3 * spread)
        # … when a stroke leaves the line there, or when it is long: the student's own ruled table. The
        # dots where two printed lines cross are neither.
        half = self.long // 2
        ruled = (_count(_count(dark, half) >= 0.85 * half, half) > 0) | \
                (_count(_count(np.ascontiguousarray(dark.T), half) >= 0.85 * half, half) > 0).T
        strokes_near = _grown(dark & ~self.line, max(3, self.rgb.shape[0] // 340))
        gone = self.line & ~_grown(dark & (~self.line | strokes_near | ruled), 1)
        out = self.rgb.copy()
        out[gone] = self.paper[gone]
        return Image.fromarray(out.clip(0, 255).astype(np.uint8))


def most_pen_per_letter(read: Sequence[Tuple[str, str, Pen]]) -> float:
    """How much pen a letter may take on this sheet, from its pages with text (raw, markdown, pen): a
    student with large letters or a thick pen takes more than PEN_PER_LETTER on every page."""
    usual = [pen.pixels(drawings(raw)) / letters(markdown) for raw, markdown, pen in read]
    return max(PEN_PER_LETTER, 2.5 * statistics.median(usual)) if len(usual) >= 3 else PEN_PER_LETTER


def problem(raw: str, markdown: str, pen: Pen, per_letter: float = PEN_PER_LETTER) -> str:
    """Why this reading of a page is not good enough, or "". `markdown` is that of without_repeats(raw).

    As many letters as there is pen outside the drawings: everything was read, whatever Chandra did at
    the end (three of the 46 pages went into empty cells only after the last line of writing)."""
    n, drawn = letters(markdown), drawings(raw)
    ink = pen.pixels(drawn)
    if n and ink <= per_letter * n:
        return ""
    if repeats(raw):
        return "it only repeated itself"
    if drawn and ink < LITTLE_PEN:
        return ""                                # nothing but the drawing
    return "only a part was read" if n else "nothing was read"


# ── While Chandra writes ──────────────────────────────────────────────────────────────────────────

REPEATED_TOKENS = 320            # 80 empty cells. A page that is stuck writes to the token limit without this
LONGEST_PERIOD = 80              # a table row of 20 cells
_CHECK_EVERY = 16


class StopRepeats(_Criteria):
    """Ends a page of the batch when its last tokens are one short piece again and again."""

    def __init__(self, prompt_length: int) -> None:
        self.prompt_length = prompt_length

    def __call__(self, input_ids: torch.Tensor, scores: Any = None, **_: Any) -> torch.Tensor:
        done = torch.zeros(input_ids.shape[0], dtype=torch.bool, device=input_ids.device)
        written = input_ids.shape[1] - self.prompt_length
        if written < REPEATED_TOKENS or written % _CHECK_EVERY:
            return done
        tail = input_ids[:, -REPEATED_TOKENS:]
        for period in range(1, LONGEST_PERIOD + 1):
            done |= (tail[:, period:] == tail[:, :-period]).all(dim=1)
        return done


class NoTables(_Processor):
    """Chandra cannot write <table>, <tr>, <td>, …: no other tag it uses begins with a t."""

    def __init__(self, tokenizer: Any) -> None:
        self.tokens: List[Tuple[int, str]] = _vocabulary(tokenizer)
        self.masks: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None

    def _mask(self, wanted, size: int, device: Any) -> torch.Tensor:
        mask = torch.zeros(size, dtype=torch.bool)
        ids = [i for i, text in self.tokens if i < size and wanted(text)]
        mask[torch.tensor(ids, dtype=torch.long)] = True
        return mask.to(device)

    def __call__(self, input_ids: torch.Tensor, scores: torch.Tensor) -> torch.Tensor:
        size = scores.shape[-1]
        if self.masks is None or self.masks[0].shape[0] != size:
            self.masks = (self._mask(lambda t: "<t" in t, size, scores.device),          # "<td", "><table"
                          self._mask(lambda t: t.endswith("<"), size, scores.device),    # '"><', then "table"
                          self._mask(lambda t: t.startswith("t"), size, scores.device))
        tag, opens, t_word = self.masks
        after_open = opens[input_ids[:, -1].clamp(max=size - 1)]
        return scores.masked_fill(tag | (after_open[:, None] & t_word), float("-inf"))


_vocabularies: Dict[int, List[Tuple[int, str]]] = {}


def _vocabulary(tokenizer: Any) -> List[Tuple[int, str]]:
    """The tokens with a "<" in them or beginning with t, lower case. They are plain ASCII, which a byte-level
    vocabulary (Qwen's, Chandra's) spells as it is."""
    key = id(tokenizer)
    if key not in _vocabularies:
        _vocabularies[key] = [(i, text.lower()) for text, i in tokenizer.get_vocab().items()
                              if "<" in text or text[:1] in ("t", "T")]
    return _vocabularies[key]
