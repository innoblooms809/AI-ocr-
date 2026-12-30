"""Pages Chandra could not read: how they are found, read again, and marked for a teacher (ocr_reread.py).

Drawn pages only, no student's sheet. The model is stubbed.
Run:  python -m pytest tests/test_ocr_reread.py -q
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

import ocr_layout as layout  # noqa: E402
import ocr_reread as rr  # noqa: E402
import ocr_server as o  # noqa: E402

PAPER, PRINT, PEN = (246, 246, 242), (120, 190, 214), (52, 62, 140)       # cyan print, blue pen
SIZE = (1536, 2048)
BELOW = (130, 640, 970, 930)                                              # under the last row of writing: printed lines only
GRID = '<div data-bbox="0 0 1000 1000" data-label="Table"><table><tr><td>Q. No.</td></tr>' + "<tr><td></td><td></td></tr>" * 60
STUCK_CELL = "<td></td>" * 90


def block(text, label="Text", box="80 90 900 400"):
    return f'<div data-bbox="{box}" data-label="{label}">{text}</div>'


def write(draw, x, y, letters, colour=PEN):
    """A row of pen strokes, one zigzag for a letter."""
    for k in range(letters):
        at = x + 30 * k
        draw.line([(at, y), (at + 8, y - 26), (at + 16, y), (at + 22, y - 14)], fill=colour, width=3)


def page(rows=0, letters=30, printed=True, size=SIZE, paper=PAPER):
    """A booklet page: ruled lines and a margin line, with `rows` rows of handwriting that cross the lines."""
    img = Image.new("RGB", size, paper)
    draw = ImageDraw.Draw(img)
    if printed:
        for y in range(200, size[1] - 100, 70):
            draw.line([(60, y), (size[0] - 60, y)], fill=PRINT, width=3)
        draw.line([(180, 60), (180, size[1] - 60)], fill=PRINT, width=3)
    for row in range(rows):
        write(draw, 240, 282 + 70 * row, letters)
    return img


def darker(img, box=None, than=90):
    """How many pixels in `box` (0–1000, as in Chandra's output) are much darker than the paper."""
    w, h = img.size
    x0, y0, x1, y1 = box or (0, 0, 1000, 1000)
    arr = np.asarray(img.convert("L"), dtype=int)[y0 * h // 1000:y1 * h // 1000, x0 * w // 1000:x1 * w // 1000]
    return int((arr < PAPER[1] - than).sum())


# ── The text Chandra wrote ────────────────────────────────────────────────────

@pytest.mark.parametrize("raw,stuck", [
    ("<table><tr>" + STUCK_CELL, True),
    ("<table>" + '<tr><td colspan="2"></td><td> </td></tr>\n' * 20, True),                  # rows of empty cells
    (block("<p>1) Photosynthesis</p>") + "the the " * 60, True),
    (block("<p>1) Photosynthesis is how a plant makes food.</p>"), False),
    ("<table>" + "".join(f"<tr><td>{n}</td><td></td></tr>" for n in range(40)) + "</table>", False),   # a table with one column filled in
    ("", False),
])
def test_a_page_that_only_repeats_itself(raw, stuck):
    assert rr.repeats(raw) is stuck


def test_what_was_written_before_the_repeats_is_kept():
    answer = block("<p>1) Photosynthesis</p>")
    kept = rr.without_repeats(answer + "<table><tr>" + STUCK_CELL)
    assert kept.startswith(answer) and kept.count("<td>") <= 1
    assert rr.without_repeats(answer) == answer


def test_only_the_students_letters_are_counted():
    assert rr.letters("Q. No.\nDo not write your name or seat no. below this line\n<td></td> ![](x.png)") == 0
    assert rr.letters("<b>H2O</b> - water") == 8
    assert rr.letters("प्र. क्र. पाणी") == 4                                  # पाणी: two letters and two vowel signs


def test_a_drawing_as_large_as_the_page_is_none():
    raw = block("", "Diagram", "100 200 600 700") + block("", "Image", "0 0 1000 1000") + block("<p>a cell</p>")
    assert rr.drawings(raw) == [(100, 200, 600, 700)]


# ── The page itself ───────────────────────────────────────────────────────────

def test_only_the_handwriting_is_pen():
    printed, written = rr.PageInk(page()).pen.pixels(), rr.PageInk(page(rows=4)).pen.pixels()
    assert printed < rr.NO_PEN < rr.LITTLE_PEN < written
    twice = rr.PageInk(page(rows=8)).pen.pixels()
    assert 1.8 < twice / written < 2.2
    in_box = (0, 0, 1000, 1000)
    assert rr.PageInk(page(rows=4)).pen.pixels([in_box]) == 0


def test_the_pen_counts_the_same_at_another_size():
    small = page(rows=6).resize((1152, 1536), Image.Resampling.LANCZOS)
    a, b = rr.PageInk(page(rows=6)).pen.pixels(), rr.PageInk(small).pen.pixels()
    assert 0.6 < b / a < 1.4


def test_a_shaded_photo_of_an_empty_page_has_no_pen():
    shade = np.linspace(0.55, 1.0, SIZE[0])[None, :, None]
    photo = Image.fromarray((np.asarray(page()) * shade).astype(np.uint8))
    assert rr.PageInk(photo).pen.pixels() < rr.NO_PEN


def test_printed_lines_go_and_the_writing_stays():
    before, clean = page(rows=6), rr.PageInk(page(rows=6)).without_lines()
    assert darker(before, BELOW, than=30) > 10_000 and darker(clean, BELOW, than=30) == 0
    assert darker(clean) > 0.9 * darker(before)


def test_the_students_own_table_stays():
    img = page(rows=2)
    draw = ImageDraw.Draw(img)
    for y in (900, 1035, 1170):
        draw.line([(300, y), (1300, y)], fill=PEN, width=4)
    for x in (300, 800, 1300):
        draw.line([(x, 900), (x, 1170)], fill=PEN, width=4)
    clean = rr.PageInk(img).without_lines()
    box = (190, 434, 853, 577)
    assert darker(clean, box) > 0.8 * darker(img, box)


@pytest.mark.parametrize("size", [(1, 1), (5, 5), (40, 30), (30, 2000), (2000, 30)])
def test_a_tiny_picture_is_no_error(size):
    ink = rr.PageInk(Image.new("RGB", size, "white"))
    assert ink.pen.pixels() == 0 and ink.pen.pixels([(0, 0, 500, 500)]) == 0
    assert ink.without_lines().size == size


# ── Was everything read? ──────────────────────────────────────────────────────

def pen(pixels):
    on = np.zeros((1000, 1000), dtype=bool)
    on.reshape(-1)[:pixels] = True
    return rr.Pen(on)


@pytest.mark.parametrize("raw,markdown,pixels,why", [
    (block("<p>answer</p>"), "a" * 200, 20_000, ""),
    (block("<p>answer</p>") + STUCK_CELL, "a" * 200, 20_000, ""),               # stuck only after the last line of writing
    (GRID, "", 20_000, "it only repeated itself"),
    (block("<p>Q.1</p>") + STUCK_CELL, "Q.1", 20_000, "it only repeated itself"),
    (block("<p>Q.1</p>"), "Q.1", 20_000, "only a part was read"),
    ("", "", 20_000, "nothing was read"),
    (block("", "Diagram", "0 0 1000 300"), "", 20_000, ""),                     # nothing but a drawing
    (block("", "Image", "0 0 1000 1000"), "", 20_000, "nothing was read"),      # the whole page called a drawing
])
def test_when_a_page_must_be_read_again(raw, markdown, pixels, why):
    assert rr.problem(raw, markdown, pen(pixels)) == why


def test_a_student_with_large_letters():
    usual = [("", "a" * 100, pen(60_000))] * 3                                  # 600 pixels a letter on every page
    assert rr.most_pen_per_letter(usual) == 1500
    assert rr.most_pen_per_letter(usual[:2]) == rr.PEN_PER_LETTER               # two pages do not say enough
    assert rr.problem("", "a" * 100, pen(60_000)) and not rr.problem("", "a" * 100, pen(60_000), 1500)


# ── While Chandra writes ──────────────────────────────────────────────────────

def tokens(*rows):
    return torch.tensor([list(row) for row in rows])


@pytest.mark.parametrize("period", [1, 4, 80])
def test_a_page_that_repeats_itself_ends_and_the_others_go_on(period):
    prompt, n = [7] * 500, rr.REPEATED_TOKENS                                   # the prompt repeats itself as well: image tokens
    stuck = prompt + [k % period for k in range(n)]
    other = prompt + list(range(n))
    assert rr.StopRepeats(len(prompt))(tokens(stuck, other), None).tolist() == [True, False]


def test_a_page_is_not_ended_too_early():
    stop, n = rr.StopRepeats(10), rr.REPEATED_TOKENS
    assert not stop(tokens([1] * (10 + n - 16)), None).any()                    # too short yet
    assert not stop(tokens([1] * 10 + [2, 3] + [4] * (n - 2)), None).any()      # its last tokens are not all the same
    assert not stop(tokens([1] * (10 + n + 1)), None).any()                     # looked at every 16 tokens only
    assert stop(tokens([1] * (10 + n + 16)), None).all()


class Vocabulary:
    WORDS = ["<td", ">", "<p", "><", "table", "p", "text", "a <tr", "The", "</", "td", "<div"]

    def get_vocab(self):
        return {word: i for i, word in enumerate(self.WORDS)}


def test_no_table_can_be_written():
    words = Vocabulary.WORDS
    rule = rr.NoTables(Vocabulary())

    def allowed(last):
        scores = rule(torch.tensor([[words.index(last)]]), torch.zeros(1, len(words) + 3))      # Chandra scores more tokens than it has words
        return {w for i, w in enumerate(words) if scores[0, i] == 0}

    assert set(words) - allowed("text") == {"<td", "a <tr"}
    assert set(words) - allowed("><") == {"<td", "a <tr", "table", "td", "text", "The"}         # "<" is written: nothing with a t
    assert "table" in allowed("The")                                                            # the word table in an answer


def test_what_is_added_to_chandras_own_call(monkeypatch):
    model = SimpleNamespace(processor=SimpleNamespace(tokenizer=Vocabulary()))

    def added(attempt):
        kwargs = {"input_ids": torch.zeros(1, 5, dtype=torch.long)}
        o._add_rules(model, kwargs, attempt)
        return kwargs

    first = added(None)
    assert [type(c) for c in first["stopping_criteria"]] == [rr.StopRepeats] and first["stopping_criteria"][0].prompt_length == 5
    assert "logits_processor" not in first and "do_sample" not in first
    clean, no_tables, both = (added(a) for a in rr.ATTEMPTS)
    assert "logits_processor" not in clean and [type(p) for p in no_tables["logits_processor"]] == [rr.NoTables]
    assert both["do_sample"] is True and both["temperature"] == 0.4 and "do_sample" not in no_tables
    monkeypatch.setattr(o, "OCR_STOP_REPEATS", False)
    assert "stopping_criteria" not in added(None)


def test_a_sheet_gets_the_same_text_on_another_day():
    def drawn():
        with o._same_every_time(True):
            return torch.rand(4).tolist()

    torch.manual_seed(5)
    expected = torch.rand(3).tolist()
    torch.manual_seed(5)
    assert drawn() == drawn()
    assert torch.rand(3).tolist() == expected                                   # other users of torch's chance numbers are not disturbed


# ── A whole document ──────────────────────────────────────────────────────────

ANSWER = block("<p>1) " + "Photosynthesis makes food " * 8 + "</p>")           # about as many letters as page(rows=6) has


class Chandra:
    """What the model writes for each page, pass after pass; `calls`: (page numbers, what was changed, pictures)."""

    def __init__(self, **pages):
        self.pages, self.calls = {int(k[1:]): list(v) for k, v in pages.items()}, []

    def __call__(self, images, limit, pages=None, reason="read", attempt=None):
        self.calls.append((list(pages), attempt.name if attempt else "", list(images)))
        out = []
        for n in pages:
            said = self.pages[n].pop(0)
            if isinstance(said, Exception):
                raise said
            out.append((said, 40, []))
        return out


@pytest.fixture
def read(monkeypatch):
    """read(chandra, images…): the pages of run_batch_ocr."""
    def run(chandra, *images):
        monkeypatch.setattr(o, "_model", object())
        monkeypatch.setattr(o, "generate_hf", object())
        monkeypatch.setattr(o, "BatchInputItem", object())
        monkeypatch.setattr(o, "_generate", chandra)
        return o.run_batch_ocr(list(images))
    return run


def test_a_page_taken_for_an_empty_table_is_read_without_its_lines(read):
    chandra = Chandra(p1=[ANSWER], p2=[GRID, ANSWER])
    good, lost = read(chandra, page(rows=6), page(rows=6))
    assert [(pages, change) for pages, change, _ in chandra.calls] == [([1, 2], ""), ([2], "printed lines removed")]
    assert darker(chandra.calls[0][2][1], BELOW, than=30) > 5_000 and darker(chandra.calls[1][2][0], BELOW, than=30) == 0
    assert "Photosynthesis" in lost["markdown"] and lost["retried"] and not lost["unread"] and not lost["truncated"]
    assert "Photosynthesis" in good["markdown"] and not good["retried"] and not good["unread"]


def test_each_reading_changes_something_else(read):
    chandra = Chandra(p1=[GRID, GRID, "", ANSWER])
    lost, = read(chandra, page(rows=6))
    assert [change for _, change, _ in chandra.calls] == [""] + [a.name for a in rr.ATTEMPTS]
    assert "Photosynthesis" in lost["markdown"] and not lost["unread"]


def test_a_page_that_stays_unread_is_for_a_teacher(read, monkeypatch):
    lost, = read(Chandra(p1=[GRID, GRID, "", GRID]), page(rows=6))
    assert lost["unread"] and lost["retried"] and "Photosynthesis" not in lost["markdown"]

    monkeypatch.setattr(o, "INTERNAL_API_TOKEN", "")
    buf = io.BytesIO()
    page(rows=6).save(buf, format="PNG")
    monkeypatch.setattr(o, "_generate", Chandra(p1=[GRID, GRID, "", GRID]))
    body = TestClient(o.app).post("/v1/ocr", files={"file": ("sheet.png", buf.getvalue(), "image/png")}).json()
    assert body["pages"][0]["unread"] is True and body["status"] == "success"
    assert any("Page 1 has writing that could not be read, also not when it was read again" in w and "teacher" in w for w in body["warnings"])


def test_reading_again_can_be_switched_off(read, monkeypatch):
    monkeypatch.setattr(o, "OCR_REREADS", 0)
    chandra = Chandra(p1=[GRID])
    lost, = read(chandra, page(rows=6))
    assert len(chandra.calls) == 1 and lost["unread"] and not lost["retried"]


def test_the_best_reading_is_kept(read):
    part = block("<p>1) Photosynthesis makes</p>")
    lost, = read(Chandra(p1=[GRID, part, block("<p>1)</p>"), GRID]), page(rows=6))
    assert "Photosynthesis makes" in lost["markdown"] and lost["unread"]        # a part of the page only: still for a teacher


def test_an_error_while_reading_again_loses_nothing(read):
    good, lost = read(Chandra(p1=[ANSWER], p2=[block("<p>1) Photo</p>"), RuntimeError("CUDA out of memory")]), page(rows=6), page(rows=6))
    assert "Photosynthesis" in good["markdown"] and "Photo" in lost["markdown"] and lost["unread"] and not good["unread"]


def test_a_page_read_to_its_end_is_not_read_again(read):
    chandra = Chandra(p1=[ANSWER + "<table><tr>" + STUCK_CELL])                  # stuck in the empty lines below the answer
    done, = read(chandra, page(rows=6))
    assert len(chandra.calls) == 1 and not done["unread"] and not done["truncated"]
    assert "Photosynthesis" in done["markdown"] and rr.repeats(done["raw"]) is False


def test_one_label_on_a_page_is_read_and_an_empty_page_is_not(read):
    label = page(printed=False)
    write(ImageDraw.Draw(label), 240, 282, 3)
    assert o.is_blank_page(label)                                               # too little ink for that check alone
    chandra = Chandra(p1=[block("<p>Q.4</p>")])
    one, empty = read(chandra, label, page(printed=False))
    assert [pages for pages, _, _ in chandra.calls] == [[1]]
    assert one["markdown"].strip() == "Q.4" and not one["blank"] and not one["unread"] and empty["blank"]


def test_a_printed_page_without_writing_is_no_work_for_a_teacher(read):
    empty, = read(Chandra(p1=[GRID, GRID]), page(rows=0))
    assert not empty["unread"]                                                  # read again once, never marked


# ── check_pages.py, for the GPU server ────────────────────────────────────────

def test_the_check_script_shows_what_each_reading_gives(monkeypatch, tmp_path, capsys):
    import check_pages as check
    chandra = Chandra(p1=[ANSWER], p3=[GRID, ANSWER, GRID, ANSWER], p4=[GRID, GRID, "", GRID])
    monkeypatch.setattr(o, "load_model", lambda: None)
    monkeypatch.setattr(o, "_generate", chandra)
    monkeypatch.setattr(o, "pdf_to_images", lambda data: [page(rows=6), page(rows=6), page(rows=6), page(rows=6), page(printed=False)])
    sheet = tmp_path / "sheet.pdf"
    sheet.write_bytes(b"%PDF-1.7")
    check.main([str(sheet), "--pages", "1,3-5", "--out", str(tmp_path / "out")])
    said = capsys.readouterr().out
    assert "3 page(s) with writing, 2 not read at the first pass: [3, 4]" in said and "page   5  blank" in said
    first, second, third = (a.name for a in rr.ATTEMPTS)
    for name, result in ((first, "1 of 2: [3]"), (second, "0 of 2: []"), (third, "1 of 2: [3]")):
        assert f"{name:<50} read {result}" in said
    assert "still not read, for a teacher: [4]" in said
    assert "Photosynthesis" in (tmp_path / "out" / "sheet-p03-1.txt").read_text(encoding="utf-8")
    assert len(list((tmp_path / "out").glob("*.jpg"))) == 9                     # page 1 once, pages 3 and 4 four times


# ── The student's own numbers ─────────────────────────────────────────────────

@pytest.mark.parametrize("raw,numbers", [
    ('<ol start="3"><li>Stem cells</li><li>Hydra</li></ol>', ["3. Stem cells", "4. Hydra"]),
    ('<ol type="a"><li>Stem cells</li><li>Hydra</li></ol>', ["a. Stem cells", "b. Hydra"]),
    ('<ol><li value="2">Stem cells</li><li value="5">Hydra</li></ol>', ["2. Stem cells", "5. Hydra"]),
])
def test_the_numbers_of_a_list_are_kept(raw, numbers):
    text = o.parse_markdown(layout.readable(block(raw)))
    assert [line.strip() for line in text.split("\n") if line.strip()] == numbers


def test_a_question_number_in_a_page_header_is_kept():
    raw = block("<p>Q.3</p>", "Page-Header") + block("<p>Hydra</p>")
    assert o.parse_markdown(layout.readable(raw)).split() == ["Q.3", "Hydra"]
    printed = block("<p>Q. No. &nbsp; Page 3</p>", "Page-Header") + block("<p>Hydra</p>")
    assert o.parse_markdown(layout.readable(printed)).split() == ["Hydra"]
