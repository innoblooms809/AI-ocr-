# -*- coding: utf-8 -*-
"""The OCR server on the CPU or the GPU, switched by OCR_DEVICE before it starts.

auto (default) uses the GPU when this PyTorch can, else the CPU; cpu stays on the CPU even with a GPU;
gpu insists on the GPU and stops at startup with the reason when it cannot have one. On a GPU the
server reads several pages in one model call (OCR_BATCH_SIZE 8): prompts left-padded, logits in
bfloat16, each page ending at its own step. The words the model was unsure of must stay with their
own page there too. A page is read at the same size on both devices. No GPU is needed: torch.cuda is
stubbed, and the batch runs on a fake model.

Run:  python -m pytest tests/test_device_and_batches.py -q
"""

import os
import shutil
import sys
from types import SimpleNamespace

import pytest
import torch
from fastapi.testclient import TestClient
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import ocr_server as o  # noqa: E402
from tests.test_ocr_layout import FakeTokenizer, greedy_scores  # noqa: E402


# ── The device setting ─────────────────────────────────────────────────────────

@pytest.fixture
def machine(monkeypatch):
    """machine(gpu_usable, cuda_build, driver): what torch reports where the server starts."""
    def set_(gpu_usable, cuda_build="12.8", driver=False):
        monkeypatch.setattr(torch.cuda, "is_available", lambda: gpu_usable)
        monkeypatch.setattr(torch.version, "cuda", cuda_build)
        monkeypatch.setattr(torch.version, "hip", None, raising=False)
        monkeypatch.setattr(shutil, "which", lambda name: "nvidia-smi" if driver and name == "nvidia-smi" else None)
    return set_


@pytest.mark.parametrize("setting", [None, "", "auto", " AUTO "])
def test_auto_takes_the_gpu_when_there_is_one(machine, setting):
    machine(True)
    assert o.use_gpu(setting) is True
    machine(False)
    assert o.use_gpu(setting) is False


def test_cpu_stays_on_the_cpu_on_a_gpu_machine(machine):
    machine(True)
    assert o.use_gpu("cpu") is False


@pytest.mark.parametrize("setting", ["gpu", "GPU", "cuda"])
def test_gpu_takes_the_gpu(machine, setting):
    machine(True)
    assert o.use_gpu(setting) is True


def test_gpu_without_one_stops_and_says_why(machine):
    machine(False, cuda_build=None)
    with pytest.raises(RuntimeError, match=r"CPU-only build.*OCR_DEVICE=cpu"):
        o.use_gpu("gpu")
    machine(False, cuda_build="12.8")
    with pytest.raises(RuntimeError, match="sees no GPU"):
        o.use_gpu("gpu")
    with pytest.raises(RuntimeError, match="not a device"):
        o.use_gpu("gpu0")


def test_auto_says_so_when_a_gpu_is_installed_but_this_python_cannot_use_it(machine, monkeypatch):
    said = []
    monkeypatch.setattr(o.logger, "warning", lambda msg, *a, **k: said.append(msg))
    machine(False, cuda_build=None, driver=True)
    assert o.use_gpu("auto") is False and "CPU-only build" in said[0]


def test_chandras_own_device_setting_gives_way_to_where_the_model_is(monkeypatch):
    """TORCH_DEVICE=cuda (from Chandra's docs, on the GPU server) with the model on the CPU would send
    every page to the GPU and stop the first one; a setting of the same kind is left alone."""
    from chandra.settings import settings as chandra_settings
    from chandra.model.hf import resolve_device
    on_cpu = SimpleNamespace(device=torch.device("cpu"))
    monkeypatch.setattr(chandra_settings, "TORCH_DEVICE", "cuda")
    o._pages_follow_the_model(on_cpu)
    assert chandra_settings.TORCH_DEVICE is None and resolve_device(torch, model=on_cpu) == "cpu"
    monkeypatch.setattr(chandra_settings, "TORCH_DEVICE", "cuda:1")
    o._pages_follow_the_model(SimpleNamespace(device=torch.device("cuda", 0)))
    assert chandra_settings.TORCH_DEVICE == "cuda:1"


def test_health_shows_the_setting_and_a_page_is_read_at_the_same_size_on_both(monkeypatch):
    monkeypatch.setattr(o, "INTERNAL_API_TOKEN", "")
    body = TestClient(o.app).get("/health").json()
    assert body["device_setting"] == o.OCR_DEVICE in ("auto", "cpu", "gpu", "cuda")
    assert body["device"] == ("CUDA" if o.IS_GPU else "CPU")
    assert o.OCR_MAX_DIM == body["page"]["max_side_px"]


def test_device_page_overrides(monkeypatch):
    monkeypatch.delenv("OCR_MAX_DIM", raising=False)
    monkeypatch.setenv("OCR_CPU_MAX_DIM", "1280")
    monkeypatch.setenv("OCR_GPU_MAX_DIM", "1920")
    monkeypatch.setattr(o, "IS_GPU", False)
    assert o._page_setting("MAX_DIM", 1536, 2048) == 1280
    monkeypatch.setattr(o, "IS_GPU", True)
    assert o._page_setting("MAX_DIM", 1536, 2048) == 1920
    monkeypatch.setenv("OCR_MAX_DIM", "1600")
    assert o._page_setting("MAX_DIM", 1536, 2048) == 1600


# ── Several pages in one model call, as on a GPU ──────────────────────────────

# Per page: the tokens Chandra writes and the probability of each.
PAGES = [
    (["<p>", "R", " =", " 2", "</p>", "<end>"], [0.99, 0.98, 0.97, 0.40, 0.99, 1.0]),
    (["<p>", "0", ".5", "<end>"], [0.99, 0.30, 0.95, 1.0]),                               # ends first
    (["<p>", " 3", " -", "Ω", "</p>", "<end>"], [0.99, 0.99, 0.95, 0.20, 0.99, 1.0]),
]


class FakeChandraOnGpu:
    """Writes PAGES[k] for each page k of the call at once: prompts of different lengths, left-padded;
    logits in bfloat16; a page that has ended writes padding (id 0), and the probabilities there are
    noise that must not count."""

    def __init__(self):
        self.processor = SimpleNamespace(tokenizer=FakeTokenizer())
        self.config = SimpleNamespace(image_token_id=None)

    def generate(self, input_ids=None, attention_mask=None, eos_token_id=None, streamer=None,
                 logits_processor=None, pages=(), **kwargs):
        tok = self.processor.tokenizer
        plans = [(tok.ids(*PAGES[k][0]), PAGES[k][1]) for k in pages]
        seq = input_ids.clone()
        for step in range(max(len(ids) for ids, _ in plans)):
            choices = [(ids[step], probs[step]) if step < len(ids) else (0, 0.6) for ids, probs in plans]
            chosen = [token for token, _ in choices]
            scores = greedy_scores(len(tok.VOCAB), choices).to(torch.bfloat16)
            for proc in logits_processor or []:
                scores = proc(seq, scores)
            seq = torch.cat([seq, torch.tensor(chosen).unsqueeze(1)], dim=1)
            if streamer is not None:
                streamer.put(seq[:, -1:])
        return seq


def fake_generate_hf(batch, model, max_output_tokens=None):
    """Chandra's generate_hf: one model call for the pages of the batch (the page is the image's width − 40)."""
    pages = [item.image.size[0] - 40 for item in batch]
    width = 2 + len(pages)
    ids = torch.full((len(pages), width), 5, dtype=torch.long)
    mask = torch.ones_like(ids)
    for r in range(len(pages)):                        # prompts of different lengths, padded on the left
        ids[r, :r], mask[r, :r] = 0, 0
    out = model.generate(input_ids=ids, attention_mask=mask, eos_token_id=[0], pages=pages)
    tok = model.processor.tokenizer
    return [SimpleNamespace(raw=tok.decode(row[width:].tolist()), token_count=len(row) - width) for row in out]


@pytest.mark.parametrize("confidence", [True, False])
def test_gpu_ignores_batch_padding_and_final_stop(monkeypatch, confidence, caplog):
    caplog.set_level("INFO", logger="ocr_server")
    model = FakeChandraOnGpu()
    o._instrument_model(model)
    monkeypatch.setattr(o, "_model", model)
    monkeypatch.setattr(o, "IS_GPU", True)
    monkeypatch.setattr(o, "OCR_TOKEN_CONFIDENCE", confidence)
    monkeypatch.setattr(o, "generate_hf", fake_generate_hf)
    monkeypatch.setattr(o, "BatchInputItem", lambda image, prompt_type: SimpleNamespace(image=image))
    monkeypatch.setattr(o, "OCR_BATCH_SIZE", 3)
    # Page 1 ends at the last step, page 2 ends early, page 3 has no stop token.
    monkeypatch.setitem(globals(), "PAGES", PAGES[:2] + [(["R"] * 6, [0.99] * 6)])
    images = [Image.new("RGB", (40 + i, 40)) for i in range(3)]
    out = o._generate(images, max_tokens=6)
    assert [tokens for _, tokens, _ in out] == [5, 3, 6]
    assert "pages [1, 2, 3] | tokens per page [5, 3, 6] | cut off [3]" in caplog.text


@pytest.mark.parametrize("batch_size", [3, 2, 1])
def test_each_page_of_a_batch_keeps_its_own_unsure_words(monkeypatch, batch_size):
    """3 pages in one call (as on a GPU), in calls of 2 + 1, and one by one (as on the CPU): the same."""
    model = FakeChandraOnGpu()
    o._instrument_model(model)
    monkeypatch.setattr(o, "_model", model)
    monkeypatch.setattr(o, "generate_hf", fake_generate_hf)
    monkeypatch.setattr(o, "BatchInputItem", lambda image, prompt_type: SimpleNamespace(image=image))
    monkeypatch.setattr(o, "OCR_BATCH_SIZE", batch_size)
    images = [Image.new("RGB", (40 + k, 40), "white") for k in range(len(PAGES))]
    out = o._generate(images, max_tokens=50)
    assert [raw for raw, _, _ in out] == ["<p>R = 2</p>", "<p>0.5", "<p> 3 -Ω</p>"]
    unsure = [[(raw[s:e], round(p, 2)) for s, e, p in spans] for raw, _, spans in out]
    assert unsure == [[(" 2", 0.40)], [("0", 0.30)], [("Ω", 0.20)]]
