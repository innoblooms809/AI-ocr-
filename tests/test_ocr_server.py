"""Tests for ocr_server.py page conditioning and HTTP layer (the model is stubbed).

Run:  python -m pytest tests/test_ocr_server.py -q
"""

import io
import os
import sys

import pytest
from PIL import Image, ImageDraw
from fastapi.testclient import TestClient

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import ocr_server as o  # noqa: E402


def lined_page(angle: float = 0.0, size=(1200, 1600)) -> Image.Image:
    """A page of dark text-like bars, tilted by `angle` degrees."""
    img = Image.new("RGB", size, "white")
    d = ImageDraw.Draw(img)
    for y in range(150, size[1] - 150, 60):
        d.rectangle([120, y, size[0] - 120, y + 14], fill="black")
    return img.rotate(angle, resample=Image.Resampling.BICUBIC, expand=False, fillcolor="white")


def test_blank_page():
    assert o.is_blank_page(Image.new("RGB", (800, 1100), "white"))
    assert not o.is_blank_page(lined_page())


def test_faint_line_kept_but_rules_and_white_space_are_blank():
    page = Image.new("L", (350, 500), 250)
    draw = ImageDraw.Draw(page)
    for y in range(40, 480, 16):
        draw.line((5, y, 340, y), fill=160)
    assert o.is_blank_page(page)
    for x in range(70, 160, 6):
        draw.rectangle((x, 91, x+1, 98), fill=155)
    assert not o.is_blank_page(page)
    assert o.is_blank_page(Image.new("L", (10, 10), 255))


def test_deskew_finds_the_tilt():
    assert o.estimate_skew(lined_page(0)) == 0.0
    angle = o.estimate_skew(lined_page(3.0))
    assert -3.6 <= angle <= -2.4      # the correction turns the page back
    angle = o.estimate_skew(lined_page(-2.0))
    assert 1.4 <= angle <= 2.6


def test_preprocess_resizes_to_max_dim_and_straightens():
    img, rotation = o._preprocess_single(lined_page(3.0, size=(2400, 3200)), max_dim=2048)
    assert max(img.size) <= 2048 + 2
    assert rotation != 0.0


def test_confidence_any_script():
    assert o.compute_page_confidence("The mitochondria is the powerhouse of the cell.") > 0.8
    assert o.compute_page_confidence("प्रकाश संश्लेषण वह प्रक्रिया है जिससे पौधे भोजन बनाते हैं।") > 0.8
    assert o.compute_page_confidence("") == 0.0
    assert o.compute_page_confidence("|||| #### ---- ^^^^") < 0.2      # OCR noise
    assert o.compute_page_confidence("2 + 2 = 4") >= 0.5               # a numerical answer


def test_combine_pages_has_page_markers():
    pages = [o.PageOCR(page=1, markdown="1. Answer"), o.PageOCR(page=2, markdown="continues")]
    text = o.combine_pages(pages)
    assert text.startswith("--- Page 1 ---") and "--- Page 2 ---\n\ncontinues" in text


@pytest.fixture
def client(monkeypatch):
    def fake_batch(images):
        return [{"markdown": f"page {i + 1} text", "blank": False, "rotation": 0.0, "retried": False, "truncated": i == 1}
                for i in range(len(images))]
    monkeypatch.setattr(o, "run_batch_ocr", fake_batch)
    monkeypatch.setattr(o, "INTERNAL_API_TOKEN", "")
    return TestClient(o.app)


def _png() -> bytes:
    buf = io.BytesIO()
    lined_page().save(buf, format="PNG")
    return buf.getvalue()


def _pdf(pages: int) -> bytes:
    import fitz
    doc = fitz.open()
    for _ in range(pages):
        doc.new_page()
    return doc.tobytes()


def test_ocr_endpoints(client):
    for path in ("/ocrOutput", "/v1/ocr"):
        r = client.post(path, files={"file": ("sheet.png", _png(), "image/png")})
        assert r.status_code == 200, r.text
        body = r.json()
        assert body["combined_markdown"] == "--- Page 1 ---\n\npage 1 text"
    r = client.post("/v1/ocr", files={"file": ("sheet.pdf", _pdf(2), "application/pdf")})
    body = r.json()
    assert body["total_pages"] == 2 and body["pages"][1]["truncated"] is True
    assert any("Page 2" in w for w in body["warnings"])


def test_ocr_empty_table_warning_keeps_original_page(client, monkeypatch):
    grid = "<table><tr><td>Q. No.</td>" + "<td></td>" * 50 + "&lt;td</tr></table>"
    assert not o._empty_table_output(grid.replace("<td></td>", "<td>7</td>", 1))
    monkeypatch.setattr(o, "run_batch_ocr", lambda _: [
        dict(markdown=grid, blank=False, rotation=0, retried=False, truncated=True)])
    body = client.post("/ocrOutput", files={"file": ("grid.png", _png(), "image/png")}).json()
    assert body["pages"][0]["confidence"] == 0
    assert not body["pages"][0]["blank"] and body["pages"][0]["truncated"]
    assert grid in body["combined_markdown"]
    assert any("empty OCR table" in w for w in body["warnings"])


@pytest.mark.parametrize("show_text", [True, False])
def test_inspection_console_and_rotating_file(client, caplog, monkeypatch, tmp_path, show_text):
    import re
    import ocr_log
    monkeypatch.setattr(ocr_log, "SHOW_TEXT", show_text)
    monkeypatch.setenv("OCR_LOG_SAVE", "true")
    monkeypatch.setenv("OCR_LOG_DIR", str(tmp_path))
    caplog.set_level("INFO", logger="ocr_server")
    original = list(o.logger.handlers)
    try:
        ocr_log.start()
        ocr_log.start()
        r = client.post("/v1/ocr", files={"file": ("sheet.pdf", _pdf(2), "application/pdf")})
        assert r.json()["pages"][1]["truncated"]
        saved = (tmp_path / "ocr_server.log").read_text(encoding="utf-8")
        for text in (saved, caplog.text):
            assert text.count("Page 2 | TRUNCATED") == 1
            assert ("OCR | page 1 text" in text) == show_text
            assert len(set(re.findall(r"\[doc ([a-f0-9]{12})\]", text))) == 1
            assert "[doc -]" not in text
    finally:
        for handler in list(o.logger.handlers):
            if handler not in original:
                o.logger.removeHandler(handler)
                handler.close()


def test_ocr_log_is_readable_and_escapes_control_characters(caplog, monkeypatch):
    import ocr_log
    monkeypatch.setattr(ocr_log, "SHOW_TEXT", True)
    caplog.set_level("INFO", logger="ocr_server")
    pg = o.PageOCR(page=4, markdown="<table><tr><td>H₂O</td><td>पाणी</td></tr></table>\n\x1b[31m",
                   blocks=[{"unsure": [{"text": "H₂O", "p": 0.3}]}])
    ocr_log.page("unit", pg)
    assert "H₂O | पाणी" in caplog.text and "H₂O (0.3)" in caplog.text
    assert "\x1b" not in caplog.text and "<td>" not in caplog.text


@pytest.mark.parametrize("gpu,cap", [(False, 1536), (True, 6144)])
def test_returns_first_pass_with_partial_text(monkeypatch, gpu, cap):
    """With reading again switched off (OCR_REREADS=0); see test_ocr_reread.py for the rest."""
    calls = []

    def generate(images, limit, pages, **kwargs):
        calls.append((limit, pages))
        return [("complete answer", cap - 1, []), ("partial answer", cap, []), ("", 0, [])]

    monkeypatch.setattr(o, "IS_GPU", gpu)
    monkeypatch.setattr(o, "OCR_MAX_OUTPUT_TOKENS", cap)
    monkeypatch.setattr(o, "OCR_REREADS", 0)
    monkeypatch.setenv("OCR_CPU_MAX_OUTPUT_TOKENS_RETRY", "12288")
    monkeypatch.setenv("OCR_MAX_OUTPUT_TOKENS_RETRY", "12288")
    monkeypatch.setattr(o, "INTERNAL_API_TOKEN", "")
    monkeypatch.setattr(o, "_model", object())
    monkeypatch.setattr(o, "generate_hf", object())
    monkeypatch.setattr(o, "BatchInputItem", object())
    monkeypatch.setattr(o, "parse_markdown", lambda raw: raw)
    monkeypatch.setattr(o, "_generate", generate)
    monkeypatch.setattr(o, "pdf_to_images", lambda data: [lined_page() for _ in range(3)])
    response = TestClient(o.app).post("/ocrOutput", files={"file": ("test.pdf", _pdf(3), "application/pdf")})
    assert response.status_code == 200, response.text
    body = response.json()
    assert calls == [(cap, [1, 2, 3])]
    assert [page["truncated"] for page in body["pages"]] == [False, True, False]
    assert not any(page["retried"] for page in body["pages"])
    assert body["pages"][1]["markdown"] == "partial answer"
    assert "partial answer" in body["combined_markdown"]
    assert any("Page 2" in warning for warning in body["warnings"])
    assert any("Page 3" in warning for warning in body["warnings"])


def test_limits(client, monkeypatch):
    monkeypatch.setattr(o, "OCR_MAX_PAGES", 3)
    assert client.post("/v1/ocr", files={"file": ("big.pdf", _pdf(4), "application/pdf")}).status_code == 413
    monkeypatch.setattr(o, "OCR_MAX_FILE_BYTES", 10)
    assert client.post("/v1/ocr", files={"file": ("sheet.png", _png(), "image/png")}).status_code == 413
    assert client.post("/v1/ocr", files={"file": ("notes.txt", b"hello", "text/plain")}).status_code in (400, 413)


def test_token_and_ready(client, monkeypatch):
    monkeypatch.setattr(o, "INTERNAL_API_TOKEN", "tok")
    assert client.post("/v1/ocr", files={"file": ("sheet.png", _png(), "image/png")}).status_code == 401
    ok = client.post("/v1/ocr", files={"file": ("sheet.png", _png(), "image/png")}, headers={"X-Internal-Token": "tok"})
    assert ok.status_code == 200
    assert client.get("/health").status_code == 200
    assert client.get("/ready").status_code == 503   # no model in tests
