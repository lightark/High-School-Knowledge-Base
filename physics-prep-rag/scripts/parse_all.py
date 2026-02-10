#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Parse assets (PDF/DOCX/PPTX/PNG with OCR) -> docs_text/raw/*.md + manifest.jsonl

Run from project root:
  python3 scripts/parse_all.py

Project layout (expected):
  physics-prep-rag/
    assets/pdf/*.pdf
    assets/word/*.docx
    assets/ppt/*.pptx
    assets/png/*.png
    docs_text/raw/
    ocr_cache/
    manifest.jsonl
    config.yaml
"""

from __future__ import annotations

import json
import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Dict, Any, Optional, Tuple

import yaml
from tqdm import tqdm

# PDF
import fitz  # PyMuPDF

# DOCX
from docx import Document

# PPTX
from pptx import Presentation

# OCR
from PIL import Image
import pytesseract


# -----------------------------
# Helpers
# -----------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def load_config() -> dict:
    cfg_path = PROJECT_ROOT / "config.yaml"
    if not cfg_path.exists():
        raise FileNotFoundError(f"config.yaml not found at {cfg_path}")
    with cfg_path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def ensure_dir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)


def sha1(s: str) -> str:
    return hashlib.sha1(s.encode("utf-8", errors="ignore")).hexdigest()


def slugify_relpath(p: Path) -> str:
    """
    Turn a relative path like assets/pdf/a/b.pdf into a safe filename.
    """
    rel = p.as_posix().replace("/", "__")
    rel = rel.replace(" ", "_")
    return rel


def write_text_if_changed(path: Path, text: str) -> None:
    ensure_dir(path.parent)
    if path.exists():
        old = path.read_text(encoding="utf-8", errors="ignore")
        if old == text:
            return
    path.write_text(text, encoding="utf-8")


def append_jsonl(path: Path, records: List[Dict[str, Any]]) -> None:
    ensure_dir(path.parent)
    with path.open("a", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def truncate_middle(s: str, max_len: int = 400) -> str:
    if len(s) <= max_len:
        return s
    head = s[: max_len // 2]
    tail = s[-max_len // 2 :]
    return head + "\n...\n" + tail


def normalize_text(s: str) -> str:
    # Mild normalization: strip excessive trailing spaces, keep newlines.
    lines = [ln.rstrip() for ln in (s or "").splitlines()]
    # Remove leading/trailing empty lines
    while lines and not lines[0].strip():
        lines.pop(0)
    while lines and not lines[-1].strip():
        lines.pop()
    return "\n".join(lines).strip()


# -----------------------------
# Chunk model
# -----------------------------

@dataclass
class Chunk:
    source_rel: str              # e.g., assets/pdf/foo.pdf
    source_type: str             # pdf|docx|pptx|png
    locator: str                 # e.g., page=3 or slide=5 or image=filename
    text: str                    # extracted text (normalized)
    ocr_used: bool = False       # whether OCR was used for this chunk
    extra: Optional[dict] = None # any extra metadata


# -----------------------------
# OCR utilities
# -----------------------------

def ocr_pil_image(img: Image.Image, lang: str) -> str:
    # Basic OCR; you can tune later
    return pytesseract.image_to_string(img, lang=lang)


def pdf_page_to_pil(page: fitz.Page, dpi: int) -> Image.Image:
    mat = fitz.Matrix(dpi / 72.0, dpi / 72.0)
    pix = page.get_pixmap(matrix=mat, alpha=False)
    mode = "RGB"
    img = Image.frombytes(mode, [pix.width, pix.height], pix.samples)
    return img


# -----------------------------
# Parsers
# -----------------------------

def parse_pdf(path: Path, cfg: dict) -> List[Chunk]:
    parsing_cfg = (cfg.get("parsing") or {})
    min_chars = int(parsing_cfg.get("pdf_min_text_chars_for_no_ocr", 80))

    ocr_cfg = ((parsing_cfg.get("ocr") or {}) if parsing_cfg else {}) or {}
    ocr_enabled = bool(ocr_cfg.get("enabled", True))
    ocr_lang = str(ocr_cfg.get("language", "chi_sim+eng"))
    ocr_dpi = int(ocr_cfg.get("dpi", 300))

    chunks: List[Chunk] = []
    doc = fitz.open(path)
    rel = path.relative_to(PROJECT_ROOT).as_posix()

    for i in range(doc.page_count):
        page = doc.load_page(i)
        text = normalize_text(page.get_text("text") or "")
        ocr_used = False

        # If text is too short, likely scanned; fallback OCR
        if ocr_enabled and len(text) < min_chars:
            try:
                img = pdf_page_to_pil(page, dpi=ocr_dpi)
                text_ocr = normalize_text(ocr_pil_image(img, lang=ocr_lang))
                if text_ocr:
                    text = text_ocr
                    ocr_used = True
            except Exception as e:
                # Keep empty/short text but record error in extra
                chunks.append(
                    Chunk(
                        source_rel=rel,
                        source_type="pdf",
                        locator=f"page={i+1}",
                        text=text,
                        ocr_used=False,
                        extra={"ocr_error": str(e)},
                    )
                )
                continue

        # Always create a chunk per page (even if empty; later you can filter)
        chunks.append(
            Chunk(
                source_rel=rel,
                source_type="pdf",
                locator=f"page={i+1}",
                text=text,
                ocr_used=ocr_used,
                extra=None,
            )
        )

    doc.close()
    return chunks


def parse_docx(path: Path, cfg: dict) -> List[Chunk]:
    # We chunk by headings (best for teaching materials)
    rel = path.relative_to(PROJECT_ROOT).as_posix()
    doc = Document(path)

    chunks: List[Chunk] = []
    current_title = "Document"
    current_level = 1
    buffer: List[str] = []

    def flush():
        nonlocal buffer, current_title, current_level
        text = normalize_text("\n".join(buffer))
        if text:
            locator = f"section={current_title}"
            chunks.append(
                Chunk(
                    source_rel=rel,
                    source_type="docx",
                    locator=locator,
                    text=text,
                    ocr_used=False,
                    extra={"heading_level": current_level},
                )
            )
        buffer = []

    for para in doc.paragraphs:
        raw = para.text or ""
        txt = raw.strip()
        if not txt:
            continue

        style = (para.style.name or "").lower()
        if style.startswith("heading"):
            # new section
            flush()
            # heading level
            try:
                lvl = int(style.replace("heading", "").strip())
                current_level = max(1, min(lvl, 6))
            except Exception:
                current_level = 2
            current_title = txt
        else:
            buffer.append(txt)

    flush()
    # If no headings existed and doc is small, ensure at least one chunk
    if not chunks:
        all_text = normalize_text("\n".join(p.text for p in doc.paragraphs if p.text))
        if all_text:
            chunks.append(
                Chunk(
                    source_rel=rel,
                    source_type="docx",
                    locator="section=Document",
                    text=all_text,
                    ocr_used=False,
                    extra={"heading_level": 1},
                )
            )
    return chunks


def parse_pptx(path: Path, cfg: dict) -> List[Chunk]:
    rel = path.relative_to(PROJECT_ROOT).as_posix()
    prs = Presentation(path)
    chunks: List[Chunk] = []

    for idx, slide in enumerate(prs.slides, start=1):
        texts: List[str] = []
        title = ""

        # Title (if present)
        if slide.shapes.title and slide.shapes.title.has_text_frame:
            title = (slide.shapes.title.text or "").strip()

        # Slide text
        for shape in slide.shapes:
            if not hasattr(shape, "has_text_frame"):
                continue
            if not shape.has_text_frame:
                continue
            t = (shape.text or "").strip()
            if t:
                texts.append(t)

        # Notes
        notes_text = ""
        try:
            if slide.has_notes_slide and slide.notes_slide:
                ntf = slide.notes_slide.notes_text_frame
                if ntf:
                    notes_text = (ntf.text or "").strip()
        except Exception:
            notes_text = ""

        body = "\n\n".join(texts)
        body = normalize_text(body)

        # Compose a chunk per slide
        composed_parts = []
        if title:
            composed_parts.append(f"【标题】{title}")
        if body:
            composed_parts.append(body)
        if notes_text and normalize_text(notes_text):
            composed_parts.append("【讲者备注】\n" + normalize_text(notes_text))

        slide_text = normalize_text("\n\n".join(composed_parts))
        chunks.append(
            Chunk(
                source_rel=rel,
                source_type="pptx",
                locator=f"slide={idx}",
                text=slide_text,
                ocr_used=False,
                extra={"title": title} if title else None,
            )
        )

    return chunks


def parse_png(path: Path, cfg: dict) -> List[Chunk]:
    parsing_cfg = (cfg.get("parsing") or {})
    ocr_cfg = ((parsing_cfg.get("ocr") or {}) if parsing_cfg else {}) or {}
    ocr_enabled = bool(ocr_cfg.get("enabled", True))
    ocr_lang = str(ocr_cfg.get("language", "chi_sim+eng"))

    rel = path.relative_to(PROJECT_ROOT).as_posix()
    chunks: List[Chunk] = []

    text = ""
    extra = None
    if ocr_enabled:
        try:
            img = Image.open(path).convert("RGB")
            text = normalize_text(ocr_pil_image(img, lang=ocr_lang))
        except Exception as e:
            extra = {"ocr_error": str(e)}
            text = ""
    chunks.append(
        Chunk(
            source_rel=rel,
            source_type="png",
            locator=f"image={path.name}",
            text=text,
            ocr_used=bool(text),
            extra=extra,
        )
    )
    return chunks


# -----------------------------
# Markdown + manifest writers
# -----------------------------

def chunks_to_markdown(source_rel: str, chunks: List[Chunk]) -> str:
    lines: List[str] = []
    lines.append(f"# 来源：{source_rel}")
    lines.append("")
    for c in chunks:
        lines.append(f"## {c.source_type.upper()} · {c.locator}" + (" · OCR" if c.ocr_used else ""))
        if c.extra:
            # Keep extra small
            try:
                extra_preview = json.dumps(c.extra, ensure_ascii=False)
            except Exception:
                extra_preview = str(c.extra)
            lines.append(f"> meta: {extra_preview}")
        lines.append("")
        if c.text:
            lines.append(c.text)
        else:
            lines.append("_（无可提取文本）_")
        lines.append("")
        lines.append("---")
        lines.append("")
    return "\n".join(lines).strip() + "\n"


def write_outputs_for_file(file_path: Path, chunks: List[Chunk], cfg: dict) -> Tuple[Path, List[Dict[str, Any]]]:
    """
    Write a single markdown file under docs_text/raw/ and return:
      - md_path
      - manifest records (chunk-level)
    """
    rel = file_path.relative_to(PROJECT_ROOT)
    rel_str = rel.as_posix()

    out_dir = PROJECT_ROOT / "docs_text" / "raw"
    ensure_dir(out_dir)

    md_name = slugify_relpath(rel).rsplit(".", 1)[0] + ".md"
    md_path = out_dir / md_name

    md_text = chunks_to_markdown(rel_str, chunks)
    write_text_if_changed(md_path, md_text)

    records: List[Dict[str, Any]] = []
    for c in chunks:
        # Stable chunk id
        cid = sha1(f"{c.source_rel}|{c.locator}|{c.text[:200]}")
        records.append(
            {
                "chunk_id": cid,
                "source_rel": c.source_rel,
                "source_type": c.source_type,
                "locator": c.locator,
                "ocr_used": c.ocr_used,
                "text_len": len(c.text or ""),
                "md_path": md_path.relative_to(PROJECT_ROOT).as_posix(),
                "preview": truncate_middle(c.text or "", 300),
                "extra": c.extra or {},
            }
        )

    return md_path, records


# -----------------------------
# Main
# -----------------------------

def iter_asset_files() -> List[Path]:
    assets = PROJECT_ROOT / "assets"
    patterns = [
        "pdf/**/*.pdf",
        "word/**/*.docx",
        "ppt/**/*.pptx",
        "png/**/*.png",
    ]
    files: List[Path] = []
    for pat in patterns:
        files.extend(sorted(assets.glob(pat)))
    return files


def main() -> None:
    cfg = load_config()

    # Ensure required dirs
    ensure_dir(PROJECT_ROOT / "docs_text" / "raw")
    ensure_dir(PROJECT_ROOT / "ocr_cache")  # reserved
    manifest_path = PROJECT_ROOT / "manifest.jsonl"

    files = iter_asset_files()
    if not files:
        print("No assets found. Put files under assets/pdf, assets/word, assets/ppt, assets/png and rerun.")
        return

    all_records: List[Dict[str, Any]] = []
    print(f"Found {len(files)} asset files.")

    for fp in tqdm(files, desc="Parsing assets"):
        suffix = fp.suffix.lower()
        try:
            if suffix == ".pdf":
                chunks = parse_pdf(fp, cfg)
            elif suffix == ".docx":
                chunks = parse_docx(fp, cfg)
            elif suffix == ".pptx":
                chunks = parse_pptx(fp, cfg)
            elif suffix == ".png":
                chunks = parse_png(fp, cfg)
            else:
                continue

            # Filter out completely empty chunks (optional). Keep if you want full trace.
            # Here: keep them, but you can drop empties later in ingest.
            md_path, records = write_outputs_for_file(fp, chunks, cfg)
            all_records.extend(records)

        except Exception as e:
            # record failure
            rel = fp.relative_to(PROJECT_ROOT).as_posix()
            all_records.append(
                {
                    "chunk_id": sha1(f"error|{rel}"),
                    "source_rel": rel,
                    "source_type": suffix.lstrip("."),
                    "locator": "file",
                    "ocr_used": False,
                    "text_len": 0,
                    "md_path": "",
                    "preview": "",
                    "extra": {"parse_error": str(e)},
                }
            )

    # Rewrite manifest from scratch each run? Here we overwrite to keep it clean.
    # If you prefer append-only, change to append_jsonl and remove unlink.
    if manifest_path.exists():
        manifest_path.unlink()
    append_jsonl(manifest_path, all_records)

    print("\n✅ Parsing complete.")
    print(f"- Markdown outputs: { (PROJECT_ROOT / 'docs_text' / 'raw').as_posix() }")
    print(f"- Manifest: { manifest_path.as_posix() }")
    print("\nNext step:")
    print("  python3 scripts/ingest.py  (after we implement ingest)")


if __name__ == "__main__":
    main()
