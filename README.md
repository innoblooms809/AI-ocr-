# Chandra OCR-2 — Enterprise OCR Server

A local OCR server built on **Chandra OCR-2** (`datalab-to/chandra-ocr-2`). It accepts PNG/JPG/WEBP images and PDFs and returns structured Markdown.

Includes:
1. **FastAPI OCR server** (`ocr_server.py`): `POST /v1/ocr`, plus `GET /health` and `GET /ready`.
2. **Production launcher** (`run_production.py` / `run_production.ps1`).

---

## 📂 Project Structure

```
AI-OCR/
│
├── ocr_server.py                  # Main OCR server (Chandra OCR-2)
├── ocr_layout.py                  # Layout blocks of each page (viaexam.ocr/v1)
├── ocr_confidence.py              # Which words the model guessed (token probabilities)
├── ocr_reread.py                  # Pages Chandra could not read: found, and read again with something changed
├── cancellation.py                # Ends a stopped request, so the GPU is free for the next one at once
├── check_pages.py                 # Tries lost pages in every way, on the GPU machine
├── run_production.py              # Production launcher (uvicorn, 1 worker)
├── run_production.ps1             # Windows launcher (sets Intel MKL/OMP env vars)
│
├── app/
│   ├── config/
│   │   └── settings.py
│   ├── models/
│   │   ├── base_model.py          # Model adapter interface
│   │   └── chandra/
│   │       └── model.py           # Chandra OCR-2 adapter
│   ├── ocr/
│   │   ├── loader.py              # Model registry (chandra only)
│   │   ├── predictor.py
│   │   ├── parser.py
│   │   └── postprocess.py
│   ├── preprocessing/             # Image loading / enhancement helpers
│   ├── extraction/                # Question / answer extraction
│   ├── utils/
│   └── api/
│       └── main.py                # Alternative FastAPI app
│
├── models/
│   └── chandra-ocr-2/             # Chandra OCR-2 checkpoint
│
├── tests/
│   ├── test_ocr_server.py
│   ├── test_ocr_layout.py
│   ├── test_ocr_reread.py
│   ├── test_cancellation.py
│   └── test_model_inference.py
│
├── requirements.txt
├── requirements-gpu.txt           # Optional Linux NVIDIA kernels
├── .env
└── README.md
```

---

## 🛠️ Installation & Setup

1. **Activate the virtual environment** (PowerShell):
   ```powershell
   .\venv\Scripts\Activate.ps1
   ```

2. **Install dependencies**:
   ```powershell
   pip install -r requirements.txt
   ```

3. **Choose the device** with `OCR_DEVICE`, set before the server starts (or in `.env`). Keep secrets in the process environment because Git tracks `.env`.
   - `auto` (default): the GPU when this PyTorch can use one, otherwise the CPU
   - `cpu`: the CPU, even on a machine with a GPU
   - `gpu`: the GPU. The server stops at startup and says why when it cannot have one. A GPU needs
     the CUDA build of PyTorch in the Python that runs the server, for example
     `pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130`.

   `GET /health` shows `device` (the one in use) and `device_setting`. An old `DEVICE=` line does nothing.

### Optional acceleration on Linux NVIDIA GPUs

Run this once in the OCR environment after installing the base requirements and CUDA-enabled
PyTorch. Skip it for CPU servers. The server never installs packages at startup.

```bash
source venv/bin/activate
python -c 'import torch; print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0))'
```

If that prints your GPU, install the kernels. Pinning the current PyTorch build lets pip
report an incompatible dependency before replacing the working CUDA build.

```bash
python -m pip install setuptools wheel packaging ninja
python -m pip install --no-build-isolation -r requirements-gpu.txt "torch==$(python -c 'import torch; print(torch.__version__)')"
python -m pip check
python -c 'from causal_conv1d import causal_conv1d_fn, causal_conv1d_update; from fla.ops.gated_delta_rule import chunk_gated_delta_rule, fused_recurrent_gated_delta_rule; print("OCR kernels imported")'
```

If no compatible binary is available, building [causal-conv1d](https://github.com/Dao-AILab/causal-conv1d)
may require a CUDA toolkit with `nvcc` and a C++ compiler. Check the
[Flash Linear Attention requirements](https://github.com/fla-org/flash-linear-attention/blob/main/INSTALL.md)
if pip reports a version conflict. Recheck the kernels after changing PyTorch or CUDA.

Restart the OCR service with `OCR_DEVICE=gpu python run_production.py`. Process one PDF and check
the first batch for kernel fallback warnings. The separate `processor_kwargs` warning concerns
the processor API and can still appear.

---

## 🚀 Running the Server

Production mode (recommended):
```powershell
.\run_production.ps1
```

Or run the launcher directly:
```powershell
.\venv\Scripts\python.exe run_production.py
```

Dev mode with auto-reload:
```powershell
.\venv\Scripts\python.exe -m uvicorn ocr_server:app --host 0.0.0.0 --port 8000 --reload
```

Check that it is up:
- `GET http://localhost:8000/health` — the process is alive
- `GET http://localhost:8000/ready` — 200 once the model is loaded, 503 otherwise

---

## Inspect the OCR output

The console and `logs/ocr_server.log` show document IDs, batch page numbers, output
tokens per page, wait time, generation time, speed and peak GPU memory when available.
The page entries show the final text sent to the evaluator, uncertain words, confidence
and flags for blank, truncated, retried or unread pages. At the token limit the server returns
the partial text with `truncated=true`. Empty results produce a warning. The page entries appear
once all batches have finished.

Follow the file from this project folder on Linux with `tail -F logs/ocr_server.log`.
Search for the same backend run ID as the evaluator when the caller supplies
`X-Trace-Run-Id`. Each OCR request also has a separate document ID.

| Setting | Effect after restarting the server |
| --- | --- |
| `OCR_LOG_TEXT=true` | Includes page text and uncertain words in the console and saved logs |
| `OCR_LOG_SAVE=true` | Saves the OCR log and keeps seven rotated files |
| `OCR_LOG_DIR=logs` | Sets the folder relative to this project, or use an absolute path |

Keep these files private. For normal use set `OCR_LOG_TEXT=false` to omit student writing.
Use `OCR_LOG_SAVE=false` for console only. Process environment settings take priority over
the tracked `.env`. These switches are independent of OCR telemetry and LangSmith.

## Pages Chandra could not read

On some ruled booklet pages Chandra writes one big empty table, cell after cell up to the token
limit, and none of the student's answers. It always takes its likeliest token, so reading the same
picture again gives the same empty table. The server (`ocr_reread.py`) does this instead:

1. A page that only repeats itself is stopped after about 350 tokens.
2. The handwriting on the page (dark pen or pencil, not the printed lines) is compared with the
   letters that were read. Too few letters: the page was not read.
3. Such a page is read again, each time with something changed: without its printed lines, then with
   no table allowed, then both with temperature 0.4. The first good reading is kept. `retried` is true.
4. A page that still has writing nobody read gets `unread=true` and a warning. The evaluator then sends
   the answers that may be on it to a teacher, and does not simply count them as unanswered.

| Setting | Effect after restarting the server |
| --- | --- |
| `OCR_REREADS=3` | How often such a page is read again. `0`: never, it is only marked `unread`. `OCR_CPU_REREADS` and `OCR_GPU_REREADS` set it for one device |
| `OCR_STOP_REPEATS=true` | Stops a page that only repeats itself. `false`: it goes on to the token limit |

To see what each way of reading gives for pages that were lost, run this on the GPU machine. It
loads Chandra itself, so stop the server first or make sure the GPU has room for a second copy:

```powershell
.\venv\Scripts\python.exe check_pages.py "D:\sheets\answer-sheet.pdf" --pages 2-8
```

It prints a table and saves the texts and pictures in `logs/check-pages` (not tracked by Git). They
are students' work: keep them private.

## 🔗 Example Request

```bash
curl -X POST "http://localhost:8000/v1/ocr" \
  -F "file=@your_document.pdf"
```

If `INTERNAL_API_TOKEN` is set, also send `-H "X-Internal-Token: <token>"`.

## Stopping a document

A request to `/v1/ocr` or `/ocrOutput` can be stopped while it waits or runs. The model ends at its next
token, nothing of the document is kept, and the next document starts at once. The ViaExam backend does
this when a teacher presses **Stop** (`cancellation.py`, the same file as in the AI evaluator).

- **By its id.** Send `X-Cancel-Id` (or `X-Trace-Run-Id`) with the request, then:

  ```bash
  curl -X POST "http://localhost:8000/v1/cancel" \
    -H "Content-Type: application/json" \
    -d '{"run_id": "<the id you sent>"}'
  ```

  It answers when the work is over, after 8 seconds at the latest:
  `{"status": "success", "run_id": "…", "found": 1, "stopped": true}`. `found` is how many requests
  with this id were here. `stopped` is false while one of them is still ending. A request with this id
  that arrives in the next 10 minutes is refused, because it may still have been on its way.
- **By hanging up.** A request also ends when its caller closes the connection.

The stopped request gets HTTP 499 with `"error": "canceled"`. When `INTERNAL_API_TOKEN` is set,
`/v1/cancel` needs the `X-Internal-Token` header like the other calls.

---

## 📤 Response (`schema_version: "viaexam.ocr/v1"`)

`combined_markdown` is the whole document as text, with a `--- Page N ---` line before each page.

Each entry of `pages` also has the page's **layout blocks**, in reading order (built by `ocr_layout.py`):

```json
{"page": 2, "width": 1654, "height": 2339, "truncated": false, "retried": false, "unread": false, "blocks": [
  {"kind": "text", "label": "Text", "bbox": [70, 100, 930, 160],
   "text": "Q19) b) i) R = E/I − r = $2/0.5 - 3 = 4\\,\\Omega$",
   "unsure": [{"text": "2/0.5", "p": 0.31}]},
  {"kind": "drawing", "label": "Diagram", "bbox": [100, 180, 600, 420], "text": "",
   "description": "A cell of emf E in series with R"}
]}
```

- **`kind`**: one of `text`, `heading`, `math`, `chemistry`, `table`, `drawing`, `header` or `footer`. `label` is Chandra's own label (Text, Equation-Block, Diagram, Image…).
- **`bbox`**: `[x0, y0, x1, y1]` on a 0–1000 grid of the *upright* page. That is the page as rendered from the PDF or photographed, after its EXIF rotation and before the server's deskew. A caller can cut the block from its own render of the page at any resolution.
- **`text`**: the block's markdown, the same text `combined_markdown` has for it.
- **`description`** (drawings only): what the OCR model wrote for the drawing, i.e. its caption, alt text and the labels it read. These are the OCR model's words, never the student's, so a drawing's `text` is empty.
- **`unsure`**: the words and numbers the model read with low confidence, meaning its guesses at unclear writing. `p` is the model's probability for the least sure token. This needs `OCR_TOKEN_CONFIDENCE` (default `true`). A word is listed when one of its tokens is under `OCR_UNSURE_BELOW` (default `0.5`). Tune that threshold on real sheets.

The AI evaluator takes this whole response as `studentOcr` (`/v1/evaluate`) or `student_ocr` (`/evaluate-text`). It builds the student's text from the blocks, using a drawing's position, never its description. It cuts each drawing out by its `bbox` for the diagram marking. When marks are taken off a calculation, it sends any answer whose numbers were guessed to a teacher.

---

## 🧪 Tests

```powershell
.\venv\Scripts\python.exe -m pytest tests
```
