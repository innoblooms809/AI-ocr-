"""Stopping a document: POST /v1/cancel, or its caller hangs up (cancellation.py).

A real web server is started on a free port, because a caller that hangs up cannot be played with
TestClient. The model is a stand-in that writes token after token, as model.generate() does.

Run:  python -m pytest tests/test_cancellation.py -q
"""

import contextvars
import io
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import httpx
import pytest
import torch
import uvicorn
from PIL import Image, ImageDraw

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cancellation  # noqa: E402
import ocr_server as o  # noqa: E402
import ocr_telemetry as ot  # noqa: E402


@pytest.fixture(autouse=True)
def nothing_was_stopped_before(monkeypatch):
    """A stopped id is refused for ten minutes, also in the next test."""
    monkeypatch.setattr(cancellation, "_remembered", cancellation.OrderedDict())


# ── The parts ──────────────────────────────────────────────────────────────────

def with_ticket(ticket, fn):
    """fn as the work of a request that has this ticket."""
    def run():
        cancellation._current.set(ticket)
        return fn()
    return contextvars.copy_context().run(run)


def test_without_a_request_nothing_changes():
    cancellation.check()
    assert not cancellation.stopped()
    assert cancellation.generate(lambda *a, **k: (a, k), 1, x=2) == ((1,), {"x": 2})
    lock = threading.Lock()
    with cancellation.hold(lock):
        assert lock.locked()
    assert not lock.locked()


def test_the_line_keeps_its_order_and_a_stopped_one_leaves_it():
    line, order, first_is_in, go_on = cancellation.Line(1), [], threading.Event(), threading.Event()
    tickets = {name: cancellation.Ticket(name) for name in "ABCD"}

    def work(name):
        with line.turn():
            order.append(name)
            if name == "A":
                first_is_in.set()
                go_on.wait(10)

    with ThreadPoolExecutor(4) as pool:
        futures = {}
        for name in "ABCD":
            futures[name] = pool.submit(with_ticket, tickets[name], lambda n=name: work(n))
            assert first_is_in.wait(10)
            while len(line._waiting) < len(futures) - 1:
                time.sleep(0.005)
        tickets["B"].stop("test")
        with pytest.raises(cancellation.Canceled):
            futures["B"].result(5)                 # while A still has its turn
        go_on.set()
        futures["C"].result(5), futures["D"].result(5)
    assert order == ["A", "C", "D"]
    with line.turn():                              # the place is free again
        pass


def test_a_stopped_request_does_not_wait_for_the_model():
    lock, ticket = threading.Lock(), cancellation.Ticket()
    lock.acquire()
    with ThreadPoolExecutor(1) as pool:
        future = pool.submit(with_ticket, ticket, lambda: cancellation.hold(lock).__enter__())
        time.sleep(0.05)
        ticket.stop("test")
        with pytest.raises(cancellation.Canceled):
            future.result(5)
    lock.release()
    assert lock.acquire(timeout=1), "the one that gave up must not hold the lock"


@pytest.fixture(scope="module")
def tiny_model():
    """A real transformers model, small and untrained."""
    from transformers import LlamaConfig, LlamaForCausalLM
    torch.manual_seed(0)
    model = LlamaForCausalLM(LlamaConfig(vocab_size=100, hidden_size=32, intermediate_size=64, num_hidden_layers=4,
                                         num_attention_heads=2, num_key_value_heads=2, eos_token_id=None,
                                         bos_token_id=None, pad_token_id=0)).eval()
    assert cancellation.watch_layers(model) == 4
    return model


def write(model, tokens, **kwargs):
    with torch.inference_mode():
        return cancellation.generate(model.generate, input_ids=torch.tensor([[5, 6, 7]]), attention_mask=torch.ones(1, 3),
                                     max_new_tokens=tokens, do_sample=False, **kwargs)


def test_the_model_ends_at_the_next_token_and_the_next_text_is_the_same(tiny_model):
    before = write(tiny_model, 12)
    ticket, seen = cancellation.Ticket(), []

    def stop_at_the_fifth(input_ids, scores, **_):
        seen.append(input_ids.shape[1])
        if len(seen) == 5:
            ticket.stop("test")
        return torch.zeros(1, dtype=torch.bool)

    with pytest.raises(cancellation.Canceled, match="test"):
        with_ticket(ticket, lambda: write(tiny_model, 5000, stopping_criteria=[stop_at_the_fifth]))
    assert len(seen) == 5
    assert torch.equal(write(tiny_model, 12), before)


def test_the_model_ends_inside_the_prompt(tiny_model):
    ticket, ran = cancellation.Ticket(), []
    hooks = [layer.register_forward_hook(lambda *_, i=i: (ran.append(i), i == 1 and ticket.stop("test"))[0])
             for i, layer in enumerate(tiny_model.model.layers)]
    try:
        with pytest.raises(cancellation.Canceled) as caught:
            with_ticket(ticket, lambda: write(tiny_model, 5))
    finally:
        for hook in hooks:
            hook.remove()
    assert ran == [0, 1], "layers 2 and 3 must not run any more"
    assert caught.value.__context__ is None, "the first traceback would keep the model's buffers in memory"


# ── The server ─────────────────────────────────────────────────────────────────

class SlowChandra:
    """Writes a token every 2 ms until its limit, or until a stopping criterion ends it."""

    def __init__(self):
        self.processor = SimpleNamespace(tokenizer=None)
        self.config = SimpleNamespace(image_token_id=None)
        self.calls = 0
        self.tokens = 0
        self.writing = threading.Event()

    def generate(self, input_ids=None, attention_mask=None, max_new_tokens=0, stopping_criteria=(), **_):
        self.calls += 1
        self.tokens = 0
        self.writing.set()
        for _ in range(max_new_tokens):
            time.sleep(0.002)
            self.tokens += 1
            input_ids = torch.cat([input_ids, torch.ones(input_ids.shape[0], 1, dtype=torch.long)], dim=1)
            if any(bool(criterion(input_ids, None).all()) for criterion in stopping_criteria):
                break
        return input_ids


LONG, SHORT = (900, 1200), (450, 600)       # a page of the first size takes minutes, of the second 40 ms


def sheet(size) -> bytes:
    img = Image.new("RGB", size, "white")
    draw = ImageDraw.Draw(img)
    for y in range(60, size[1] - 60, 40):
        draw.rectangle([40, y, size[0] - 40, y + 10], fill="black")
    out = io.BytesIO()
    img.save(out, format="PNG")
    return out.getvalue()


@pytest.fixture
def model(monkeypatch):
    slow = SlowChandra()
    o._instrument_model(slow)

    def generate_hf(batch, model, max_output_tokens):
        long = batch[0].image.size[0] > 600
        ids = torch.ones((len(batch), 4), dtype=torch.long)
        model.generate(input_ids=ids, attention_mask=ids, max_new_tokens=100_000 if long else 20)
        return [SimpleNamespace(raw="<p>photosynthesis makes food</p>", token_count=20) for _ in batch]

    monkeypatch.setattr(o, "_model", slow)
    monkeypatch.setattr(o, "generate_hf", generate_hf)
    monkeypatch.setattr(o, "BatchInputItem", lambda image, prompt_type: SimpleNamespace(image=image))
    monkeypatch.setattr(o, "parse_markdown", lambda raw: "photosynthesis makes food")
    monkeypatch.setattr(o, "OCR_TOKEN_CONFIDENCE", False)
    monkeypatch.setattr(o, "OCR_STOP_REPEATS", False)
    monkeypatch.setattr(o, "OCR_REREADS", 0)
    monkeypatch.setattr(o, "INTERNAL_API_TOKEN", "")
    monkeypatch.setattr(o, "_doc_slots", cancellation.Line(1))
    monkeypatch.setattr(o, "OCR_MAX_CONCURRENT", 1)
    monkeypatch.setattr(o, "_inflight", {"running": 0, "waiting": 0, "served": 0, "stopped": 0, "rejected": 0})
    return slow


@pytest.fixture
def url(model):
    server = uvicorn.Server(uvicorn.Config(o.app, host="127.0.0.1", port=0, log_level="warning", lifespan="off"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    while not server.started:
        time.sleep(0.01)
    yield f"http://127.0.0.1:{server.servers[0].sockets[0].getsockname()[1]}"
    server.should_exit = True
    thread.join(10)


@pytest.fixture
def pool():
    with ThreadPoolExecutor(6) as threads:
        yield threads


def send(url, size=LONG, run_id="", timeout=30.0, **headers):
    return httpx.post(f"{url}/v1/ocr", files={"file": ("sheet.png", sheet(size), "image/png")}, timeout=timeout,
                      headers={**({"X-Trace-Run-Id": run_id} if run_id else {}), **headers})


def cancel(url, run_id, **headers):
    return httpx.post(f"{url}/v1/cancel", json={"run_id": run_id}, timeout=20.0, headers=headers)


def wait_for(condition, seconds=10.0):
    until = time.time() + seconds
    while not condition():
        assert time.time() < until, "it did not happen in time"
        time.sleep(0.01)


def test_a_document_is_stopped_and_the_next_one_is_read(url, model, pool):
    first = pool.submit(send, url, LONG, "run-1")
    assert model.writing.wait(10)
    second = pool.submit(send, url, SHORT, "run-2")
    wait_for(lambda: o._inflight["waiting"] == 1)

    t = time.time()
    answer = cancel(url, "run-1").json()
    assert (answer["found"], answer["stopped"]) == (1, True)
    assert time.time() - t < 2, "the work ends at the next token, not at the end of the page"
    assert first.result(5).status_code == 499
    assert first.result().json()["error"] == "canceled"

    read = second.result(20)
    assert read.status_code == 200 and "photosynthesis makes food" in read.json()["combined_markdown"]
    assert model.calls == 2 and model.tokens == 20
    assert o._inflight == {"running": 0, "waiting": 0, "served": 1, "stopped": 1, "rejected": 0}
    assert not o._ocr_model_lock.locked()
    states = {d["backend_run_id"]: d["status"] for d in ot.documents(2)}
    assert states == {"run-1": "canceled", "run-2": "ok"}


def test_a_waiting_document_is_taken_out_of_the_line(url, model, pool):
    first = pool.submit(send, url, LONG, "run-1")
    assert model.writing.wait(10)
    waiting = pool.submit(send, url, LONG, "run-2")
    wait_for(lambda: o._inflight["waiting"] == 1)
    third = pool.submit(send, url, SHORT, "run-3")
    wait_for(lambda: o._inflight["waiting"] == 2)

    assert cancel(url, "run-2").json()["stopped"] is True
    assert waiting.result(5).status_code == 499
    assert model.calls == 1 and not first.done(), "the document being read goes on"
    assert o._inflight["running"] == 1 and o._inflight["waiting"] == 1

    cancel(url, "run-1")
    assert third.result(20).status_code == 200
    assert model.calls == 2, "the stopped one never reached the model"


def test_a_caller_that_hangs_up_frees_the_model(url, model):
    with pytest.raises(httpx.TimeoutException):
        send(url, LONG, "run-1", timeout=1.0)
    wait_for(lambda: o._inflight["stopped"] == 1)
    assert not o._ocr_model_lock.locked()
    # Its id was not stopped by anyone, so the same run may come again (the backend restarted).
    assert send(url, SHORT, "run-1").status_code == 200


def test_a_stop_that_is_faster_than_its_document(url, model, monkeypatch):
    assert cancel(url, "run-9").json() == {"status": "success", "run_id": "run-9", "found": 0, "stopped": True}
    assert send(url, SHORT, "run-9").status_code == 499
    assert model.calls == 0
    assert send(url, SHORT, "run-10").status_code == 200
    monkeypatch.setattr(cancellation, "REMEMBER_S", 0)
    assert send(url, SHORT, "run-9").status_code == 200, "forgotten after a while"


def test_a_shared_document_is_only_stopped_by_its_own_id(url, model, pool):
    """The model answer is read once for many sheets: stopping one sheet's run must not end it."""
    shared = pool.submit(send, url, LONG, "run-1", **{"X-Cancel-Id": "key-5"})
    assert model.writing.wait(10)
    assert cancel(url, "run-1").json()["found"] == 0
    assert not shared.done()
    assert cancel(url, "key-5").json()["found"] == 1
    assert shared.result(5).status_code == 499


def test_only_our_own_services_can_stop_a_document(url, model, pool, monkeypatch):
    monkeypatch.setattr(o, "INTERNAL_API_TOKEN", "tok")
    running = pool.submit(send, url, LONG, "run-1", **{"X-Internal-Token": "tok"})
    assert model.writing.wait(10)
    assert cancel(url, "run-1").status_code == 401
    assert not running.done()
    assert cancel(url, "run-1", **{"X-Internal-Token": "tok"}).json()["stopped"] is True
    assert running.result(5).status_code == 499


def test_a_stop_while_pages_are_read_again_returns_no_half_result(monkeypatch, model):
    """An error in the second reading keeps what was read; a stop must end the document."""
    def read_again(*_):
        raise cancellation.Canceled("test")
    monkeypatch.setattr(o, "_read_again", read_again)
    page = Image.open(io.BytesIO(sheet(SHORT))).convert("RGB")
    with pytest.raises(cancellation.Canceled):
        o.run_batch_ocr([page])
