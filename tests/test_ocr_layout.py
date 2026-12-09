"""Layout blocks and low-confidence words in the OCR response (schema "viaexam.ocr/v1").

Synthetic pages only — no student's sheet. The model is stubbed.
Run:  python -m pytest tests/test_ocr_layout.py -q
"""

import io
import os
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from PIL import Image, ImageDraw
from fastapi.testclient import TestClient

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import ocr_confidence as oc  # noqa: E402
import ocr_layout as layout  # noqa: E402
import ocr_server as o  # noqa: E402

# One answer-sheet page as Chandra's ocr_layout prompt writes it.
PAGE = (
    '<div data-bbox="60 40 940 80" data-label="Page-Header"><p>Physics Final · Page 2</p></div>'
    '<div data-bbox="70 100 930 160" data-label="Text"><p>Q19) b) i) R = E/I − r = <math>2/0.5 - 3 = 4\\,\\Omega</math></p></div>'
    '<div data-bbox="100 180 600 420" data-label="Diagram"><img alt="A cell of emf E and internal resistance r in series with R"/>'
    '<pre>graph LR; E --> R</pre></div>'
    '<div data-bbox="80 440 920 480" data-label="Equation-Block"><math display="block">K = 150 \\times 1.6 = 240</math></div>'
    '<div data-bbox="80 500 500 560" data-label="Chemical-Block"><p><chem>O=C=O</chem></p></div>'
    '<div data-bbox="80 600 900 800" data-label="Image"><img alt="Hand-drawn ray diagram of a convex lens"/></div>'
    '<div data-bbox="0 0 1000 1000" data-label="Blank-Page"></div>'
    '<div data-bbox="40 950 960 990" data-label="Page-Footer"><p>2</p></div>'
)


def at(text, occurrence=1):
    """Start of the n-th `text` in PAGE."""
    pos = -1
    for _ in range(occurrence):
        pos = PAGE.index(text, pos + 1)
    return pos


# ── Blocks ────────────────────────────────────────────────────────────────────

def test_each_block_keeps_its_kind_place_and_text():
    blocks = layout.page_blocks(PAGE)
    assert [b.kind for b in blocks] == ["header", "text", "drawing", "math", "chemistry", "drawing", "footer"]
    header, text, diagram, math, chem, image, footer = blocks
    assert text.bbox == [70, 100, 930, 160] and text.label == "Text"
    assert text.text.startswith("Q19) b) i) R = E/I − r =") and "$2/0.5 - 3 = 4" in text.text
    assert math.text.startswith("$$") and "150 \\times 1.6" in math.text
    assert header.text == "Physics Final · Page 2" and footer.text == "2"


def test_a_drawing_is_never_text():
    """The OCR model's words for a drawing are its description, kept apart from the student's writing."""
    diagram, image = [b for b in layout.page_blocks(PAGE) if b.kind == "drawing"]
    assert diagram.text == "" and image.text == ""
    assert "A cell of emf E" in diagram.description and "graph LR" in diagram.description
    assert image.description == "Hand-drawn ray diagram of a convex lens"
    assert diagram.to_dict()["description"] and "description" not in layout.page_blocks(PAGE)[1].to_dict()


def test_bad_or_missing_boxes_and_empty_output():
    assert layout._parse_bbox("10 20 300 400") == [10, 20, 300, 400]
    assert layout._parse_bbox("300 400 10 20") == [10, 20, 300, 400]        # corners in any order
    assert layout._parse_bbox("10 20 1300 400") == [10, 20, 1000, 400]      # clamped to the grid
    assert layout._parse_bbox("10 20 30") is None and layout._parse_bbox(None) is None
    assert layout._parse_bbox("10 20 10 400") is None                       # no width
    assert layout.page_blocks("") == [] and layout.page_blocks("plain text, no blocks") == []
    (block,) = layout.page_blocks('<div data-label="Text" data-bbox="x y z w"><p>Answer</p></div>')
    assert block.bbox is None and block.text == "Answer"


def _ink_box(img):
    """0–1000 grid box of the dark pixels of `img`."""
    arr = np.asarray(img.convert("L")) < 128
    ys, xs = np.nonzero(arr)
    h, w = arr.shape
    return [xs.min() / w * 1000, ys.min() / h * 1000, (xs.max() + 1) / w * 1000, (ys.max() + 1) / h * 1000]


@pytest.mark.parametrize("angle", [4.0, -3.0])
def test_boxes_are_given_on_the_upright_page(angle):
    """The server deskews before the model reads the page; boxes are turned back, so a caller can cut
    the block from its own render of the original page."""
    page = Image.new("RGB", (1000, 1400), "white")
    ImageDraw.Draw(page).rectangle([200, 300, 500, 500], fill="black")
    turned = page.rotate(angle, resample=Image.Resampling.BICUBIC, expand=True, fillcolor="white")
    seen = [int(round(v)) for v in _ink_box(turned)]                   # where the model sees it
    back = layout.to_upright(seen, angle, page.size)
    truth = [200, 300 / 1.4, 500, 500 / 1.4]                           # [200, 214, 500, 357]
    for got, want, sign in zip(back, truth, (-1, -1, 1, 1)):
        assert 0 <= (got - want) * sign <= 25, (back, truth)           # contains it, a little larger
    assert layout.to_upright(seen, 0.0, page.size) == seen


# ── Words the model guessed ───────────────────────────────────────────────────

def test_unsure_tokens_become_words_of_their_block():
    spans = [
        (at("0.5"), at("0.5") + 3, 0.31),          # "21/3" read as "2/0.5": the number, with its fraction
        (at("930"), at("930") + 3, 0.20),          # inside data-bbox: markup, not writing
        (at("times"), at("times") + 5, 0.40),      # a LaTeX command, not writing
        (at("150"), at("150") + 3, 0.45),
        (at("emf"), at("emf") + 3, 0.10),          # inside the drawing's alt attribute
    ]
    blocks = layout.page_blocks(PAGE, unsure_spans=spans)
    by_kind = {b.kind: b for b in blocks}
    assert by_kind["text"].unsure == [{"text": "2/0.5", "p": 0.31}]
    assert by_kind["math"].unsure == [{"text": "150", "p": 0.45}]
    assert all(not b.unsure for b in blocks if b.kind not in ("text", "math"))
    assert by_kind["text"].to_dict()["unsure"] == [{"text": "2/0.5", "p": 0.31}]


def test_a_minus_sign_stays_with_its_number():
    raw = '<div data-label="Text" data-bbox="0 0 500 100"><p><math>10^{-19}</math> C</p></div>'
    (block,) = layout.page_blocks(raw, unsure_spans=[(raw.index("19"), raw.index("19") + 2, 0.2)])
    assert block.unsure == [{"text": "-19", "p": 0.2}]


def test_a_hindi_word_is_read_whole():
    """A token carries the space before it, and Devanagari vowel signs are marks, not letters: the
    unsure " स" at the start of "संश्लेषण" is that word, not "श स"."""
    raw = '<div data-label="Text" data-bbox="0 0 500 100"><p>प्रकाश संश्लेषण</p></div>'
    start = raw.index(" स")
    (block,) = layout.page_blocks(raw, unsure_spans=[(start, start + 2, 0.3)])
    assert block.unsure == [{"text": "संश्लेषण", "p": 0.3}]


def test_a_span_across_markup_gives_the_words_on_each_side():
    raw = ('<div data-label="Text" data-bbox="0 0 500 100"><p>I = 5</p></div>'
           '<div data-label="Text" data-bbox="0 100 500 200"><p>10 A &amp; 2 Ω</p></div>')
    across = (raw.index("5</p>"), raw.index("10 A") + 2, 0.25)     # "5", the tags, "10"
    entity = (raw.index("amp"), raw.index("amp") + 3, 0.1)         # inside "&amp;": markup
    first, second = layout.page_blocks(raw, unsure_spans=[across, entity])
    assert first.unsure == [{"text": "5", "p": 0.25}]
    assert second.unsure == [{"text": "10", "p": 0.25}]


class FakeTokenizer:
    """Tokens are strings; ids are their positions in VOCAB. 0 is the end token (special)."""
    VOCAB = ["<end>", "<p>", "R", " =", " 2", "/", "0", ".5", " -", " 3", "</p>", " ", "Ω"]
    pad_token_id = 0

    def decode(self, ids, skip_special_tokens=True, clean_up_tokenization_spaces=False):
        return "".join(self.VOCAB[i] for i in ids if not (skip_special_tokens and i == 0))

    def ids(self, *tokens):
        return [self.VOCAB.index(t) for t in tokens]


def test_low_confidence_spans_are_character_spans_of_the_output():
    tok = FakeTokenizer()
    ids = tok.ids("<p>", "R", " =", " 2", "/", "0", ".5", " -", " 3", "</p>", "<end>")
    probs = [0.99, 0.98, 0.97, 0.40, 0.95, 0.30, 0.35, 0.9, 0.2, 0.99, 1.0]
    raw = tok.decode(ids)
    spans = oc.low_confidence_spans(tok, ids, probs, 0.5, raw)
    assert [(raw[s:e], p) for s, e, p in spans] == [(" 2", 0.40), ("0.5", 0.30), (" 3", 0.2)]
    assert oc.low_confidence_spans(tok, ids, probs, 0.5, raw + "x") == []      # offsets would be wrong
    assert oc.low_confidence_spans(tok, ids, probs[:-1], 0.5, raw) == []


class ByteTokenizer:
    """Byte-level, like Chandra's tokenizer: a character can be split between two tokens, and each
    part decodes alone to U+FFFD."""

    def __init__(self, pieces):
        self.pieces = pieces

    def decode(self, ids, skip_special_tokens=True, clean_up_tokenization_spaces=False):
        return b"".join(self.pieces[i] for i in ids).decode("utf-8", errors="replace")


def test_coordinates_do_not_use_up_the_spans_and_a_split_character_counts(monkeypatch):
    pieces = [b'<div data-bbox="', b"1", b"2", b" ", b"3", b"4", b'">', b"<p>", b"R", b" =", b" 2",
              b" \xe0\xa4", b"\xb8\xe0\xa4\x82", b"</p>", b"</div>"]          # "स" split, then "ं"
    probs = [0.9, 0.3, 0.2, 0.9, 0.3, 0.2, 0.9, 0.99, 0.99, 0.99, 0.4, 0.95, 0.2, 0.6, 0.99]
    tok, ids = ByteTokenizer(pieces), list(range(len(pieces)))
    raw = tok.decode(ids)
    monkeypatch.setattr(oc, "MAX_SPANS_PER_PAGE", 2)
    spans = oc.low_confidence_spans(tok, ids, probs, 0.5, raw)
    assert [(raw[s:e], p) for s, e, p in spans] == [(" 2", 0.4), ("सं", 0.2)]


def test_the_recorder_notes_the_top_token_and_leaves_the_scores_alone():
    rec = oc.TopTokenRecorder()
    steps = [torch.tensor([[0.0, 4.0, 0.0], [1.0, 1.0, 1.0]]), torch.tensor([[9.0, 0.0, 0.0], [0.0, 0.0, 5.0]])]
    for s in steps:
        assert rec(None, s) is s
    sequences = torch.tensor([[7, 7, 1, 0], [7, 7, 0, 2]])                  # 2 prompt tokens, then 2 steps
    rows = rec.rows(sequences, 2, stop_ids=[0])
    (ids_a, p_a), (ids_b, p_b) = rows
    assert ids_a == [1, 0] and p_a[0] == pytest.approx(np.exp(4) / (np.exp(4) + 2), rel=1e-5)
    assert ids_b == [0] and p_b == [pytest.approx(1 / 3, rel=1e-5)]          # stops at the end token
    assert oc.TopTokenRecorder().rows(sequences, 2, [0]) is None             # nothing recorded


# ── The server: the generate wrapper and the response ─────────────────────────

def greedy_scores(vocab_size, choices):
    """Logits as greedy decoding sees them: each row's (token, p) is the top token, with probability p;
    the rest of the probability is spread evenly over the other tokens."""
    scores = torch.empty((len(choices), vocab_size))
    for r, (token, p) in enumerate(choices):
        scores[r] = float(np.log((1 - p) / (vocab_size - 1))) if p < 1 else -1e4
        scores[r, token] = float(np.log(p))
    return scores


class FakeChandra:
    """Writes the tokens of PLAN; the probability of each comes from PROBS (greedy decoding)."""
    PLAN = ["<p>", "R", " =", " 2", "/", "0", ".5", " -", " 3", "</p>", "<end>"]
    PROBS = [0.99, 0.98, 0.97, 0.40, 0.95, 0.30, 0.35, 0.9, 0.2, 0.99, 1.0]

    def __init__(self):
        self.processor = SimpleNamespace(tokenizer=FakeTokenizer())
        self.config = SimpleNamespace(image_token_id=None)

    def generate(self, input_ids=None, attention_mask=None, eos_token_id=None, streamer=None,
                 logits_processor=None, **kwargs):
        tok = self.processor.tokenizer
        seq = input_ids.clone()
        for token, p in zip(tok.ids(*self.PLAN), self.PROBS):
            scores = greedy_scores(len(tok.VOCAB), [(token, p)] * seq.shape[0])
            for proc in logits_processor or []:
                scores = proc(seq, scores)
            seq = torch.cat([seq, torch.full((seq.shape[0], 1), token)], dim=1)
            if streamer is not None:
                streamer.put(seq[:, -1:])
        return seq


def fake_generate_hf(batch, model, max_output_tokens=None):
    inputs = torch.ones((len(batch), 3), dtype=torch.long) * 5
    out = model.generate(input_ids=inputs, attention_mask=torch.ones_like(inputs), eos_token_id=[0])
    tok = model.processor.tokenizer
    return [SimpleNamespace(raw=tok.decode(row[3:].tolist()), token_count=len(row) - 3) for row in out]


def test_generate_returns_the_spans_the_model_was_unsure_of(monkeypatch):
    model = FakeChandra()
    o._instrument_model(model)
    monkeypatch.setattr(o, "_model", model)
    monkeypatch.setattr(o, "generate_hf", fake_generate_hf)
    monkeypatch.setattr(o, "BatchInputItem", lambda image, prompt_type: SimpleNamespace(image=image))
    (raw, tokens, spans), = o._generate([Image.new("RGB", (40, 40), "white")], max_tokens=50)
    assert raw == "<p>R = 2/0.5 - 3</p>"
    assert [(raw[s:e], round(p, 2)) for s, e, p in spans] == [(" 2", 0.4), ("0.5", 0.3), (" 3", 0.2)]
    monkeypatch.setattr(o, "OCR_TOKEN_CONFIDENCE", False)
    (_, _, spans), = o._generate([Image.new("RGB", (40, 40), "white")], max_tokens=50)
    assert spans == []


@pytest.fixture
def client(monkeypatch):
    def fake_batch(images):
        spans = [(PAGE.index("0.5"), PAGE.index("0.5") + 3, 0.31)]
        return [{"markdown": "Q19) b) i) R = E/I − r = 2/0.5 − 3 = 4 Ω", "raw": PAGE, "unsure": spans,
                 "upright_size": im.size, "blank": False, "rotation": 0.0, "retried": False, "truncated": False}
                for im in images]
    monkeypatch.setattr(o, "run_batch_ocr", fake_batch)
    monkeypatch.setattr(o, "INTERNAL_API_TOKEN", "")
    return TestClient(o.app)


def _png(size=(1200, 1600)):
    buf = io.BytesIO()
    Image.new("RGB", size, "white").save(buf, format="PNG")
    return buf.getvalue()


def test_the_response_carries_the_layout(client):
    body = client.post("/v1/ocr", files={"file": ("sheet.png", _png(), "image/png")}).json()
    assert body["schema_version"] == "viaexam.ocr/v1"
    page = body["pages"][0]
    assert (page["width"], page["height"]) == (1200, 1600)
    assert [b["kind"] for b in page["blocks"]] == ["header", "text", "drawing", "math", "chemistry", "drawing", "footer"]
    assert page["blocks"][1]["unsure"] == [{"text": "2/0.5", "p": 0.31}]
    assert page["blocks"][2]["text"] == "" and "A cell of emf E" in page["blocks"][2]["description"]
    # The text callers already use is unchanged.
    assert body["combined_markdown"] == "--- Page 1 ---\n\nQ19) b) i) R = E/I − r = 2/0.5 − 3 = 4 Ω"


def test_a_layout_that_cannot_be_read_leaves_the_markdown(client, monkeypatch):
    def broken(*a, **k):
        raise ValueError("bad html")
    monkeypatch.setattr(layout, "page_blocks", broken)
    body = client.post("/v1/ocr", files={"file": ("sheet.png", _png(), "image/png")}).json()
    assert body["pages"][0]["blocks"] == [] and body["combined_markdown"].startswith("--- Page 1 ---")
