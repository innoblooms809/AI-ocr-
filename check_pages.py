r"""check_pages.py — can Chandra read the pages it lost, and which change helps?

Run it in the OCR server's folder on the machine with the GPU. It loads Chandra itself, so stop the
server first, or make sure the GPU has room for a second copy:

    .\venv\Scripts\python.exe check_pages.py "D:\sheets\answer-sheet.pdf"
    .\venv\Scripts\python.exe check_pages.py "D:\sheets\first.pdf" "D:\sheets\second.pdf" --pages 2-8,10

Every page is read once, as the server reads it. A page that could not be read is then read again in
every way of ocr_reread.ATTEMPTS (the server stops at the first one that works), so the table shows
what each of them gives. The texts, and the pictures as Chandra got them, are saved in the folder
logs/check-pages. They are students' work: keep them private.
"""

import argparse
import os
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Set

from PIL import Image

import ocr_reread as rr
import ocr_server as o

FIRST = "first pass"


def page_numbers(text: str) -> Set[int]:
    """"2-8,10" → {2, …, 8, 10}; "" → every page."""
    out: Set[int] = set()
    for piece in filter(None, (p.strip() for p in text.split(","))):
        first, _, last = piece.partition("-")
        out.update(range(int(first), int(last or first) + 1))
    return out


def _read(image: Image.Image, page: int, attempt: Optional[rr.Attempt], pen: rr.Pen) -> Dict[str, Any]:
    started = time.time()
    (raw, tokens, spans), = o._generate([image], o.OCR_MAX_OUTPUT_TOKENS, pages=[page],
                                        reason=f"check, {attempt.name if attempt else FIRST}", attempt=attempt)
    markdown = o._reading(raw, tokens, spans)["markdown"]
    return {"page": page, "how": attempt.name if attempt else FIRST, "raw": raw, "markdown": markdown, "tokens": tokens,
            "seconds": time.time() - started, "letters": rr.letters(markdown), "image": image, "pen": pen}


def check(images: Sequence[Image.Image], pages: Set[int]) -> List[Dict[str, Any]]:
    """Every reading of the chosen pages, with `problem`: why it is not good enough ("" when it is)."""
    chosen = [(n, img) for n, img in enumerate(images, start=1) if not pages or n in pages]
    first = []
    for n, img in chosen:
        ready = o._preprocess_single(img, o.OCR_MAX_DIM)[0]
        if o.is_blank_page(ready) and not o._has_writing(img):
            print(f"page {n:>3}  blank", flush=True)
            continue
        first.append((img, _read(ready, n, None, o._page_ink(img).pen)))
    # How much pen a letter takes on this sheet, from the pages that were read.
    per_letter = rr.most_pen_per_letter([(r["raw"], r["markdown"], r["pen"]) for _, r in first
                                         if r["letters"] >= 100 and not rr.repeats(r["raw"])])
    out = []
    for img, reading in first:
        readings = [reading]
        if rr.problem(reading["raw"], reading["markdown"], reading["pen"], per_letter):
            clean = o._enhanced(o._page_ink(img).without_lines())
            readings += [_read(clean if a.clean else reading["image"], reading["page"], a, reading["pen"]) for a in rr.ATTEMPTS]
        for r in readings:
            r["problem"] = rr.problem(r["raw"], r["markdown"], r["pen"], per_letter)
            print(f"page {r['page']:>3}  {r['how']:<50} {r['letters']:>5} letters  {r['tokens']:>5} tokens  {r['seconds']:>6.1f} s  "
                  f"{r['problem'] or 'read'}", flush=True)
        out += readings
    return out


def summary(readings: Sequence[Dict[str, Any]]) -> str:
    lost = [r["page"] for r in readings if r["how"] == FIRST and r["problem"]]
    seen = len({r["page"] for r in readings})
    if not lost:
        return f"{seen} page(s) with writing, all read at the first pass."
    lines = [f"{seen} page(s) with writing, {len(lost)} not read at the first pass: {lost}"]
    for a in rr.ATTEMPTS:
        read = [r["page"] for r in readings if r["how"] == a.name and not r["problem"]]
        lines.append(f"  {a.name:<50} read {len(read)} of {len(lost)}: {read}")
    still = [n for n in lost if not any(r["page"] == n and not r["problem"] for r in readings)]
    lines.append(f"  still not read, for a teacher: {still or 'none'}")
    return "\n".join(lines)


def save(readings: Sequence[Dict[str, Any]], folder: str, name: str) -> None:
    os.makedirs(folder, exist_ok=True)
    hows = [FIRST] + [a.name for a in rr.ATTEMPTS]
    for r in readings:
        path = os.path.join(folder, f"{name}-p{r['page']:02d}-{hows.index(r['how'])}")
        r["image"].save(path + ".jpg", quality=90)
        for end, text in ((".txt", r["markdown"]), (".raw.html", r["raw"])):
            with open(path + end, "w", encoding="utf-8") as f:
                f.write(text)


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Reads answer sheets with Chandra, and the pages it loses again in every way.")
    parser.add_argument("files", nargs="+", help="PDF or picture of an answer sheet")
    parser.add_argument("--pages", type=page_numbers, default=set(), help="for example 2-8,10 (default: all)")
    parser.add_argument("--out", default=os.path.join(o.PROJECT_ROOT, "logs", "check-pages"), help="folder for the texts and pictures")
    args = parser.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    o.load_model()
    everything = []
    for file in args.files:
        with open(file, "rb") as f:
            data = f.read()
        images = o.pdf_to_images(data) if data[:5] == b"%PDF-" else [Image.open(file).convert("RGB")]
        name = os.path.splitext(os.path.basename(file))[0]
        print(f"\n=== {name}: {len(images)} page(s)", flush=True)
        readings = check(images, args.pages)
        save(readings, args.out, name)
        everything.append(f"=== {name}: {summary(readings)}")
    print("\n" + "\n".join(everything))
    print(f"\nTexts and pictures: {os.path.abspath(args.out)}  (students' work, keep it private)")


if __name__ == "__main__":
    main()
