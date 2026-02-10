#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Parse assets (PDF/DOCX/PPTX/PNG with OCR + MD) -> docs_text/raw/*.md + manifest.jsonl

Run from project root (physics-prep-rag/):
  python3 scripts/parse_all.py

Input:
  assets/pdf/**/*.pdf
  assets/word/**/*.docx
  assets/ppt/**/*.pptx
  assets/png/**/*.png
  assets/md/**/*.md        (✅ OCR/handwritten markdown sources)

Output:
  docs_text/raw/*.md       (one md per source file)
  manifest.jsonl           (chunk-level records, includes full text)
"""

from __future__ import annotations

import json
import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple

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


PROJECT_ROOT = Path(__file__).resolve().parents[1]


# -----------------------------
# Helpers
# -----------------------------

def load_config() -> dict:
    cfg_path = PROJECT_ROOT / "config.yaml"
    if not cfg_path.exists():
        return {}
    with cfg_path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def ensure_dir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)


def normalize_text(s: str) -> str:
    lines = [ln.rstrip() for ln in (s or "").splitlines()]
    while lines and not lines[0].strip():
        lines.pop(0)
    while lines and not lines[-1].strip():
        lines.pop()
    return "\n".join(lines).strip()


def truncate_middle(s: str, max_len: int = 400) -> str:
    if len(s) <= max_len:
        return s
    head = s[: max_len // 2]
    tail = s[-max_len // 2 :]
    return head + "\n...\n" + tail


def sha256_text(s: str) -> str:
    return hashlib.sha256((s or "").encode("utf-8", errors="ignore")).hexdigest()


def sha256_id(*parts: str) -> str:
    joined = "|".join([p or "" for p in parts])
    return hashlib.sha256(joined.encode("utf-8", errors="ignore")).hexdigest()


def slugify_relpath(p: Path) -> str:
    rel = p.as_posix().replace("/", "__").replace(" ", "_")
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


# -----------------------------
# 分类（你要的“物理强基”就在这里）
# -----------------------------

def infer_category_from_path(path: Path) -> str:
    """
    返回值可以是任意符号：A1/B7 也行。
    我这里给默认：Physics / Physics_QJ / Math / Math_QJ / Other

    规则优先级：
      1) 目录命中 assets/**/physics/qiangji 或 文件路径包含“强基”
      2) physics
      3) math
      4) other
    """
    p = path.as_posix().lower()

    # 强基优先
    if "/assets/" in p and ("/physics/qiangji/" in p or "强基" in p):
        return "Physics_QJ"
    if "/assets/" in p and "/math/qiangji/" in p:
        return "Math_QJ"

    if "/assets/" in p and ("/physics/" in p or "物理" in p or "physics" in p):
        return "Physics"
    if "/assets/" in p and ("/math/" in p or "数学" in p or "math" in p):
        return "Math"

    # 如果你仍把所有 pdf 都放 assets/pdf 下，也能靠文件名关键词识别一点：
    if "强基" in p:
        return "Physics_QJ"

    return "Other"


# -----------------------------
# Chunk model
# -----------------------------

@dataclass
class Chunk:
    source_rel: str
    source_type: str
    locator: str
    text: str
    ocr_used: bool = False
    extra: Optional[dict] = None
    category: Optional[str] = None


# -----------------------------
# OCR utilities
# -----------------------------

def ocr_pil_image(img: Image.Image, lang: str) -> str:
    return pytesseract.image_to_string(img, lang=lang)


def pdf_page_to_pil(page: fitz.Page, dpi: int) -> Image.Image:
    mat = fitz.Matrix(dpi / 72.0, dpi / 72.0)
    pix = page.get_pixmap(matrix=mat, alpha=False)
    return Image.frombytes("RGB", [pix.width, pix.height], pix.samples)


# -----------------------------
# Parsers
# -----------------------------

def parse_pdf(path: Path, cfg: dict) -> List[Chunk]:
    category = infer_category_from_path(path)

    parsing_cfg = (cfg.get("parsing") or {})
    min_chars = int(parsing_cfg.get("pdf_min_text_chars_for_no_ocr", 80))

    ocr_cfg = (parsing_cfg.get("ocr") or {}) if parsing_cfg else {}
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

        if ocr_enabled and len(text) < min_chars:
            try:
                img = pdf_page_to_pil(page, dpi=ocr_dpi)
                text_ocr = normalize_text(ocr_pil_image(img, lang=ocr_lang))
                if text_ocr:
                    text = text_ocr
                    ocr_used = True
            except Exception as e:
                chunks.append(
                    Chunk(
                        source_rel=rel,
                        source_type="pdf",
                        locator=f"page={i+1}",
                        text=text,
                        ocr_used=False,
                        extra={"ocr_error": str(e)},
                        category=category,
                    )
                )
                continue

        chunks.append(
            Chunk(
                source_rel=rel,
                source_type="pdf",
                locator=f"page={i+1}",
                text=text,
                ocr_used=ocr_used,
                extra=None,
                category=category,
            )
        )

    doc.close()
    return chunks


def parse_docx(path: Path, cfg: dict) -> List[Chunk]:
    category = infer_category_from_path(path)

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
            chunks.append(
                Chunk(
                    source_rel=rel,
                    source_type="docx",
                    locator=f"section={current_title}",
                    text=text,
                    ocr_used=False,
                    extra={"heading_level": current_level},
                    category=category,
                )
            )
        buffer = []

    for para in doc.paragraphs:
        txt = (para.text or "").strip()
        if not txt:
            continue
        style = (para.style.name or "").lower()
        if style.startswith("heading"):
            flush()
            try:
                lvl = int(style.replace("heading", "").strip())
                current_level = max(1, min(lvl, 6))
            except Exception:
                current_level = 2
            current_title = txt
        else:
            buffer.append(txt)

    flush()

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
                    category=category,
                )
            )
    return chunks


def parse_pptx(path: Path, cfg: dict) -> List[Chunk]:
    category = infer_category_from_path(path)

    rel = path.relative_to(PROJECT_ROOT).as_posix()
    prs = Presentation(path)
    chunks: List[Chunk] = []

    for idx, slide in enumerate(prs.slides, start=1):
        texts: List[str] = []
        title = ""

        if slide.shapes.title and slide.shapes.title.has_text_frame:
            title = (slide.shapes.title.text or "").strip()

        for shape in slide.shapes:
            if not hasattr(shape, "has_text_frame"):
                continue
            if not shape.has_text_frame:
                continue
            t = (shape.text or "").strip()
            if t:
                texts.append(t)

        notes_text = ""
        try:
            if slide.has_notes_slide and slide.notes_slide:
                ntf = slide.notes_slide.notes_text_frame
                if ntf:
                    notes_text = (ntf.text or "").strip()
        except Exception:
            notes_text = ""

        body = normalize_text("\n\n".join(texts))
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
                category=category,
            )
        )

    return chunks


def parse_png(path: Path, cfg: dict) -> List[Chunk]:
    category = infer_category_from_path(path)

    parsing_cfg = (cfg.get("parsing") or {})
    ocr_cfg = (parsing_cfg.get("ocr") or {}) if parsing_cfg else {}
    ocr_enabled = bool(ocr_cfg.get("enabled", True))
    ocr_lang = str(ocr_cfg.get("language", "chi_sim+eng"))

    rel = path.relative_to(PROJECT_ROOT).as_posix()

    text = ""
    extra = None
    if ocr_enabled:
        try:
            img = Image.open(path).convert("RGB")
            text = normalize_text(ocr_pil_image(img, lang=ocr_lang))
        except Exception as e:
            extra = {"ocr_error": str(e)}
            text = ""

    return [
        Chunk(
            source_rel=rel,
            source_type="png",
            locator=f"image={path.name}",
            text=text,
            ocr_used=bool(text),
            extra=extra,
            category=category,
        )
    ]


def parse_md(path: Path, cfg: dict) -> List[Chunk]:
    """
    ✅ OCR 得到的 md（或手工整理的 md）：
    - 默认：一个文件一个 chunk（最稳，先跑通）
    - 以后要更细切分再升级
    """
    category = infer_category_from_path(path)
    rel = path.relative_to(PROJECT_ROOT).as_posix()
    text = normalize_text(path.read_text(encoding="utf-8", errors="ignore"))
    return [
        Chunk(
            source_rel=rel,
            source_type="md",
            locator="file",
            text=text,
            ocr_used=False,
            extra=None,
            category=category,
        )
    ]


# -----------------------------
# Markdown + manifest writers
# -----------------------------

def chunks_to_markdown(source_rel: str, chunks: List[Chunk]) -> str:
    lines: List[str] = []
    lines.append(f"# 来源：{source_rel}")
    lines.append(f"<!-- category: {chunks[0].category if chunks else 'Unknown'} -->")
    lines.append("")
    for c in chunks:
        lines.append(f"## {c.source_type.upper()} · {c.locator}" + (" · OCR" if c.ocr_used else ""))
        if c.extra:
            try:
                extra_preview = json.dumps(c.extra, ensure_ascii=False)
            except Exception:
                extra_preview = str(c.extra)
            lines.append(f"> meta: {extra_preview}")
        lines.append("")
        lines.append(c.text if c.text else "_（无可提取文本）_")
        lines.append("")
        lines.append("---")
        lines.append("")
    return "\n".join(lines).strip() + "\n"


def write_outputs_for_file(file_path: Path, chunks: List[Chunk]) -> Tuple[Path, List[Dict[str, Any]]]:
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
        cid = sha256_id(c.source_rel, c.locator, c.text)  # 任意位置改动都会变
        content_hash = sha256_text(c.text)

        records.append(
            {
                "chunk_id": cid,
                "content_hash": content_hash,
                "category": c.category or "Other",
                "source_rel": c.source_rel,
                "source_type": c.source_type,
                "locator": c.locator,
                "ocr_used": c.ocr_used,
                "text_len": len(c.text or ""),
                "md_path": md_path.relative_to(PROJECT_ROOT).as_posix(),
                "preview": truncate_middle(c.text or "", 300),
                "text": c.text or "",  # ✅ 供 ingest 直接向量化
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
        "md/**/*.md",   # ✅ OCR md 放这里
    ]
    files: List[Path] = []
    for pat in patterns:
        files.extend(sorted(assets.glob(pat)))
    return files


def main() -> None:
    cfg = load_config()
    ensure_dir(PROJECT_ROOT / "docs_text" / "raw")
    ensure_dir(PROJECT_ROOT / "ocr_cache")  # 保留

    manifest_path = PROJECT_ROOT / "manifest.jsonl"
    files = iter_asset_files()
    if not files:
        print("No assets found under assets/. Put files under assets/pdf|word|ppt|png|md and rerun.")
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
            elif suffix == ".md":
                chunks = parse_md(fp, cfg)
            else:
                continue

            _, records = write_outputs_for_file(fp, chunks)
            all_records.extend(records)

        except Exception as e:
            rel = fp.relative_to(PROJECT_ROOT).as_posix()
            all_records.append(
                {
                    "chunk_id": sha256_id("error", rel),
                    "content_hash": "",
                    "category": "Other",
                    "source_rel": rel,
                    "source_type": suffix.lstrip("."),
                    "locator": "file",
                    "ocr_used": False,
                    "text_len": 0,
                    "md_path": "",
                    "preview": "",
                    "text": "",
                    "extra": {"parse_error": str(e)},
                }
            )

    if manifest_path.exists():
        manifest_path.unlink()
    append_jsonl(manifest_path, all_records)

    print("\n✅ Parsing complete.")
    print(f"- docs_text/raw: {(PROJECT_ROOT / 'docs_text' / 'raw').as_posix()}")
    print(f"- manifest: {manifest_path.as_posix()}")
    print("\nNext:")
    print("  python3 scripts/ingest.py")


if __name__ == "__main__":
    main()
