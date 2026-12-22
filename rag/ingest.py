"""Parse the regulations PDF (text, vector tables and image tables) into section-aware chunks
and store them in ChromaDB with bge-small-en-v1.5 embeddings.

Run:  python -m rag.ingest
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

import fitz  # PyMuPDF

from . import config

HEADING_COLOR = 0xFF4500  # section headings in this PDF are orange-red
BULLET_CHARS = {"\uf0b7", "\u2022", "\uf0a7", "\u25aa", "\uf0d8"}


@dataclass
class Para:
    page: int            # 1-based PDF page index
    text: str
    kind: str = "text"   # text | table
    caption: str = ""    # for image tables: the sentence introducing the table


@dataclass
class Section:
    title: str
    paras: list[Para] = field(default_factory=list)


# ---------------------------------------------------------------- tables
def _is_numberish(s: str) -> bool:
    return bool(re.fullmatch(r"[\d.\s%+\-–]+", s or ""))


def format_table(rows: list[list[str | None]]) -> str:
    """Turn a grid into readable 'Header: value' lines so the embedder and LLM see the structure."""
    rows = [[(c or "").replace("\n", " ").strip() for c in r] for r in rows]
    rows = [r for r in rows if any(r)]
    if not rows:
        return ""
    # header rows: leading rows with no numeric data cells
    n_head = 0
    for r in rows:
        if any(_is_numberish(c) and c for c in r[1:]):
            break
        n_head += 1
    if n_head >= len(rows) or n_head > 3:   # no numeric data: assume a single header row
        n_head = 1
    n_head = max(1, n_head) if len(rows) > 1 else 0
    head_rows = rows[:n_head]
    ncol = max(len(r) for r in rows)
    headers = []
    for ci in range(ncol):
        parts = []
        for hr in head_rows:
            # forward-fill merged header cells from the left
            j = ci
            while j > 0 and j < len(hr) and not hr[j] and hr is head_rows[0]:
                j -= 1
            val = hr[j] if j < len(hr) else ""
            if val and val not in parts:
                parts.append(val)
        headers.append(" ".join(parts) or f"Column {ci + 1}")
    out = ["Table columns: " + " | ".join(headers)]
    for r in rows[n_head:]:
        cells = [f"{headers[i]}: {c}" for i, c in enumerate(r) if c]
        out.append("- " + "; ".join(cells))
    return "\n".join(out)


def _ocr_engine():
    try:
        from rapidocr_onnxruntime import RapidOCR
        return RapidOCR()
    except Exception:  # noqa: BLE001
        try:
            from rapidocr import RapidOCR  # newer package name
            return RapidOCR()
        except Exception:  # noqa: BLE001
            return None


def _line_positions(mask, axis: int, min_frac: float) -> list[int]:
    """Centres of ruled lines: rows/cols of the mask whose fill ratio exceeds min_frac."""
    import numpy as np
    prof = mask.sum(axis=axis) / 255 / mask.shape[axis]
    idx = np.where(prof > min_frac)[0]
    pos, start = [], None
    for i, v in enumerate(idx):
        if start is None:
            start = v
        if i == len(idx) - 1 or idx[i + 1] != v + 1:
            pos.append(int((start + v) / 2))
            start = None
    return pos


def _rec(engine, img) -> tuple[str, float]:
    import unicodedata
    txt, score = engine.text_recognizer([img])[0][0]
    return unicodedata.normalize("NFKC", txt).strip(), float(score)


def _ocr_cell(engine, crop) -> str:
    """Read one table cell. Single-line cells go straight to the recogniser; very short cells
    are tiled 3x (the recogniser is unreliable on a lone glyph like 'O' or '7')."""
    import numpy as np
    import cv2

    g = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    yy, xx = np.where(g < 140)
    if len(yy) == 0:
        return ""
    tight = crop[max(0, yy.min() - 4):yy.max() + 4, max(0, xx.min() - 4):xx.max() + 4]
    th, tw = tight.shape[:2]
    pad = lambda im: cv2.copyMakeBorder(im, 6, 6, 12, 12, cv2.BORDER_CONSTANT, value=(255, 255, 255))
    # split the cell into text lines by horizontal projection
    tg = cv2.cvtColor(tight, cv2.COLOR_BGR2GRAY) < 140
    ink = tg.sum(axis=1) > 0
    parts, start = [], None
    for i, v in enumerate(list(ink) + [False]):
        if v and start is None:
            start = i
        elif not v and start is not None:
            if i - start > 8:
                parts.append((start, i))
            start = None
    if len(parts) > 1:
        texts = [_ocr_line(engine, tight[max(0, a - 3):b + 3]) for a, b in parts]
        return " ".join(t for t in texts if t)
    return _ocr_line(engine, tight)


def _ocr_line(engine, tight) -> str:
    import numpy as np
    import cv2

    g = cv2.cvtColor(tight, cv2.COLOR_BGR2GRAY)
    yy, xx = np.where(g < 140)
    if len(xx) == 0:
        return ""
    tight = tight[:, max(0, xx.min() - 4):xx.max() + 4]
    th, tw = tight.shape[:2]
    pad = lambda im: cv2.copyMakeBorder(im, 6, 6, 12, 12, cv2.BORDER_CONSTANT, value=(255, 255, 255))
    if tw < 2.5 * th:  # one or two glyphs
        binar = cv2.threshold(cv2.cvtColor(tight, cv2.COLOR_BGR2GRAY), 0, 255,
                              cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
        binar = cv2.cvtColor(binar, cv2.COLOR_GRAY2BGR)
        for src, gap, scale in [(tight, None, 1.0), (tight, None, 0.6), (tight, None, 1.6),
                                (binar, 4, 0.5), (binar, 4, 0.6), (binar, 10, 0.5)]:
            im = cv2.resize(src, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
            space = np.full_like(im, 255) if gap is None else np.full((im.shape[0], gap, 3), 255, np.uint8)
            for n in (3, 2, 5):
                tiled = np.hstack(sum([[im, space] for _ in range(n)], [])[:-1])
                txt, _ = _rec(engine, pad(tiled))
                txt = txt.replace(" ", "")
                if txt and len(txt) % n == 0 and txt == txt[: len(txt) // n] * n:
                    return txt[: len(txt) // n]
    txt, score = _rec(engine, pad(tight))
    return txt if score > 0.3 else ""


def ocr_table_image(engine, png_bytes: bytes) -> list[list[str]]:
    """OCR an image of a ruled table: find grid lines, then read each cell separately
    (whole-image OCR tends to drop single-character cells such as 'O' or 'A')."""
    import numpy as np
    import cv2

    img = cv2.imdecode(np.frombuffer(png_bytes, np.uint8), cv2.IMREAD_COLOR)
    img = cv2.resize(img, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    bw = cv2.adaptiveThreshold(~gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, 15, -2)
    h, w = bw.shape
    horiz = cv2.morphologyEx(bw, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (w // 4, 1)))
    vert = cv2.morphologyEx(bw, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, h // 8)))
    ys = _line_positions(horiz, 1, 0.5)
    xs = _line_positions(vert, 0, 0.5)
    if len(ys) >= 3 and len(xs) >= 3:
        rows = []
        for y0, y1 in zip(ys, ys[1:]):
            if y1 - y0 < 15:
                continue
            row = []
            for x0, x1 in zip(xs, xs[1:]):
                if x1 - x0 < 15:
                    continue
                crop = img[y0 + 3:y1 - 2, x0 + 3:x1 - 2]
                crop = cv2.copyMakeBorder(crop, 20, 20, 20, 20, cv2.BORDER_CONSTANT, value=(255, 255, 255))
                row.append(_ocr_cell(engine, crop))
            rows.append(row)
        return rows
    # fallback: no ruled grid -> cluster OCR boxes into rows
    res = engine(img)
    res = res[0] if isinstance(res, tuple) else getattr(res, "boxes", None) and list(
        zip(res.boxes, res.txts, res.scores))
    if not res:
        return []
    items = []
    for box, txt, _score in res:
        ys = [p[1] for p in box]
        xs = [p[0] for p in box]
        items.append(((min(ys) + max(ys)) / 2, min(xs), max(ys) - min(ys), txt.strip()))
    items.sort()
    rows, cur, cur_y = [], [], None
    for y, x, h, t in items:
        if cur_y is None or abs(y - cur_y) <= max(h * 0.6, 8):
            cur.append((x, t))
            cur_y = y if cur_y is None else (cur_y + y) / 2
        else:
            rows.append(cur)
            cur, cur_y = [(x, t)], y
    if cur:
        rows.append(cur)
    return [[t for _x, t in sorted(r)] for r in rows]


def fix_greek(s: str) -> str:
    # OCR often reads mu/sigma as 'u'/'o'/'g'; normalise the patterns used in relative grading.
    s = re.sub(r"(?<![A-Za-z])[uμµ](?=\s*[-+<=]|\s*$)", "μ", s)
    s = re.sub(r"(\d\.\d{2})\s*[o0σgб]\b", r"\1σ", s)
    s = re.sub(r"(μ\s*[+-]\s*\d\.\d{2})(?!σ)", r"\1σ", s)
    return s


# ---------------------------------------------------------------- parsing
def parse_pdf(path=config.PDF_PATH) -> list[Section]:
    doc = fitz.open(path)
    ocr = None
    sections: list[Section] = [Section("Front matter")]

    for pno, page in enumerate(doc, start=1):
        # vector tables (keep only real grids, not prose wrongly detected as a table)
        tables = []
        for t in page.find_tables().tables:
            rows = [r for r in t.extract() if not any(c and len(c) > 300 for c in r)]
            if len(rows) >= 2:
                tables.append((fitz.Rect(t.bbox), rows))

        blocks = page.get_text("dict", sort=True)["blocks"]
        page_items: list[tuple[float, str, object]] = []  # (y, kind, payload)

        for b in blocks:
            if b["type"] == 1:  # image block -> table image
                page_items.append((b["bbox"][1], "image", b))
                continue
            lines = []
            is_heading = False
            for ln in b.get("lines", []):
                spans = [s for s in ln["spans"] if s["text"].strip()]
                if not spans:
                    continue
                if spans[0]["size"] < 7.5:   # running header / page number
                    continue
                txt = "".join(s["text"] for s in spans).strip()
                if txt in BULLET_CHARS:
                    continue
                if spans[0]["color"] == HEADING_COLOR:
                    is_heading = True
                lines.append(txt)
            if not lines:
                continue
            rect = fitz.Rect(b["bbox"])
            if any(tr.intersects(rect) and (tr & rect).get_area() > 0.5 * rect.get_area()
                   for tr, _ in tables):
                continue  # text already represented by a table
            text = re.sub(r"\s+", " ", " ".join(lines)).strip()
            text = re.sub(r"(\w)- (\w)", r"\1-\2", text)
            page_items.append((b["bbox"][1], "heading" if is_heading else "text", text))

        for tr, rows in tables:
            page_items.append((tr.y0, "table", rows))
        page_items.sort(key=lambda x: x[0])

        for _y, kind, payload in page_items:
            if kind == "heading":
                sections.append(Section(payload))
            elif kind == "text":
                sections[-1].paras.append(Para(pno, payload))
            elif kind == "table":
                sections[-1].paras.append(Para(pno, format_table(payload), "table"))
            elif kind == "image":
                b = payload
                w = b["bbox"][2] - b["bbox"][0]
                if w < 150:  # small decorative images
                    continue
                if ocr is None:
                    ocr = _ocr_engine() or False
                if not ocr:
                    print(f"[warn] OCR engine unavailable; skipping table image on page {pno}")
                    continue
                rows = ocr_table_image(ocr, b["image"])
                rows = [[fix_greek(c) for c in r] for r in rows]
                # a 'Letter Grade' column cannot hold the digit 0: it is the letter O
                if rows:
                    for ci, h in enumerate(rows[0]):
                        if "letter" in h.lower():
                            for r in rows[1:]:
                                if ci < len(r):
                                    r[ci] = "O" if r[ci] == "0" else r[ci].upper()
                if rows:
                    # name the table after the nearest preceding sub-heading, e.g. "(i) Absolute Grading"
                    # caption = the paragraph directly above the image, e.g. "(i) Absolute Grading: ..."
                    prev = sections[-1].paras[-1] if sections[-1].paras else None
                    label = prev.text if prev and prev.page == pno and prev.kind == "text" else ""
                    txt = format_table(rows)
                    sections[-1].paras.append(Para(pno, txt, "table", caption=label))
    # drop empty sections; give the first real heading-less content a name
    out = [s for s in sections if s.paras]
    for s in out:
        if s.title == "Front matter":
            s.title = "Program Educational Objectives / Program Outcomes"
    return out


# ---------------------------------------------------------------- chunking
def _subheading(text: str) -> str:
    m = re.match(r"^([A-Z][A-Za-z&/()\-\s]{2,60}?):", text)
    return m.group(1).strip() if m else ""


def chunk_sections(sections: list[Section]) -> list[dict]:
    """Section-aware chunking: never mixes two sections, packs paragraphs up to CHUNK_MAX_CHARS,
    keeps tables whole, and overlaps one paragraph between consecutive chunks of a section."""
    chunks = []
    for sec in sections:
        buf: list[Para] = []

        def flush():
            if not buf:
                return
            pages = sorted({p.page for p in buf})
            body = "\n".join(p.text for p in buf)
            chunks.append({
                "section": sec.title,
                "pages": pages,
                "text": f"Section: {sec.title}\n{body}",
                "has_table": any(p.kind == "table" for p in buf),
            })

        for para in sec.paras:
            size = sum(len(p.text) for p in buf)
            if para.kind == "table":
                flush()
                # table chunk carries the section intro so it can be matched by meaning
                if para.caption:
                    intro = [p for p in sec.paras if p.kind == "text"][:1]
                    if intro and intro[0].text == para.caption:
                        intro = []
                    intro.append(Para(para.page, para.caption))
                else:
                    intro = [p for p in sec.paras if p.kind == "text"][:2]
                buf = intro + [para] if sum(len(p.text) for p in intro) < 900 else [para]
                flush()
                buf = []
                continue
            if buf and size + len(para.text) > config.CHUNK_MAX_CHARS:
                flush()
                buf = buf[-config.CHUNK_OVERLAP_PARAS:] if config.CHUNK_OVERLAP_PARAS else []
                if buf and buf[-1].kind == "table":
                    buf = []
            buf.append(para)
        flush()
    for i, c in enumerate(chunks):
        c["id"] = f"chunk-{i:03d}"
    return chunks


# ---------------------------------------------------------------- indexing
def store_chunks(chunks: list[dict]) -> None:
    """Embed chunks with bge-small-en-v1.5 and (re)write the ChromaDB collection + chunks.json."""
    # load torch/sentence-transformers BEFORE onnxruntime (OCR) - the reverse order segfaults on Windows
    from .embeddings import embed_passages, _model
    _model()
    import chromadb

    config.CHROMA_DIR.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(config.CHROMA_DIR))
    try:
        client.delete_collection(config.COLLECTION)
    except Exception:  # noqa: BLE001
        pass
    col = client.create_collection(config.COLLECTION, metadata={"hnsw:space": "cosine"})
    col.add(
        ids=[c["id"] for c in chunks],
        documents=[c["text"] for c in chunks],
        embeddings=embed_passages([c["text"] for c in chunks]),
        metadatas=[{
            "section": c["section"],
            "page_start": c["pages"][0],
            "page_end": c["pages"][-1],
            "pages": ",".join(map(str, c["pages"])),
            "has_table": c["has_table"],
        } for c in chunks],
    )
    (config.CHROMA_DIR / "chunks.json").write_text(json.dumps(chunks, indent=1, ensure_ascii=False),
                                                   encoding="utf-8")
    print(f"Indexed {len(chunks)} chunks into {config.CHROMA_DIR}")
    export_onnx_vectors(chunks)


def export_onnx_vectors(chunks: list[dict]) -> None:
    """Also write chunk vectors from the ONNX copy of bge-small, for the slim (Vercel) deployment,
    which searches them with numpy instead of running ChromaDB."""
    import numpy as np
    from .onnx_embed import ONNX_DIR, encode
    if not (ONNX_DIR / "model_quantized.onnx").exists():
        print("[info] no ONNX model found; skipping vectors_onnx.npy (run scripts_export_onnx.py)")
        return
    np.save(config.CHROMA_DIR / "vectors_onnx.npy", encode([c["text"] for c in chunks]))
    print(f"Exported {len(chunks)} ONNX vectors to {config.CHROMA_DIR / 'vectors_onnx.npy'}")


def build_index() -> list[dict]:
    """Full pipeline: parse the PDF (with OCR for image tables), chunk, embed, store."""
    from .embeddings import _model
    _model()  # see the import-order note in store_chunks
    sections = parse_pdf()
    chunks = chunk_sections(sections)
    print(f"Parsed {len(sections)} sections")
    store_chunks(chunks)
    return chunks


if __name__ == "__main__":
    import sys
    if "--onnx-vectors" in sys.argv:
        export_onnx_vectors(json.loads((config.CHROMA_DIR / "chunks.json").read_text(encoding="utf-8")))
    elif "--from-chunks" in sys.argv:
        # rebuild the vector index from the saved chunks.json (no PDF parsing / OCR needed)
        store_chunks(json.loads((config.CHROMA_DIR / "chunks.json").read_text(encoding="utf-8")))
    else:
        build_index()
