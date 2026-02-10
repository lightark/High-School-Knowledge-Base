#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import json
import os
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from paddleocr import PaddleOCR
from pdf2image import convert_from_path


def parse_args():
    p = argparse.ArgumentParser(
        description="OCR scanned PDFs to Markdown using PaddleOCR (PaddleX pipeline)."
    )
    p.add_argument(
        "--pdf",
        type=str,
        default="",
        help="Path to a single PDF file to OCR. If set, --pdf_dir is ignored.",
    )
    p.add_argument(
        "--pdf_dir",
        type=str,
        default="/mnt/4T-Hard-Disk/LiangJunjie/PDFs",
        help="Directory containing PDFs (used when --pdf is not set).",
    )
    p.add_argument(
        "--out_dir",
        type=str,
        default="/mnt/4T-Hard-Disk/LiangJunjie/ocr_md",
        help="Output directory for Markdown files and manifest.jsonl.",
    )
    p.add_argument(
        "--dpi",
        type=int,
        default=200,
        help="DPI used by pdf2image when rendering PDF pages to images.",
    )
    p.add_argument(
        "--max_pages",
        type=int,
        default=0,
        help="Limit pages per PDF for testing (0 means no limit).",
    )
    p.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing .md output if exists.",
    )
    p.add_argument(
        "--workers",
        type=int,
        default=4,
        help="Number of workers for parallel processing.",
    )
    return p.parse_args()


def append_manifest(manifest_path: Path, item: dict) -> None:
    with manifest_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(item, ensure_ascii=False) + "\n")


def pdf_to_images(pdf_path: Path, dpi: int):
    return convert_from_path(str(pdf_path), dpi=dpi)


def ocr_page(ocr: PaddleOCR, pil_img):
    img = np.array(pil_img)
    if img.ndim == 3:
        img = img[:, :, ::-1]
    return ocr.predict(img)


def extract_lines(pred_result) -> list[str]:
    if not pred_result or not isinstance(pred_result, list):
        return []
    d = pred_result[0]
    if isinstance(d, dict) and "rec_texts" in d:
        return [t.strip() for t in d.get("rec_texts", []) if isinstance(t, str) and t.strip()]
    return []


def ocr_one_pdf(pdf: Path, out_dir: Path, manifest_path: Path, ocr: PaddleOCR,
                dpi: int, max_pages: int, overwrite: bool):
    out_md = out_dir / f"{pdf.stem}.md"

    if out_md.exists() and out_md.stat().st_size > 0 and not overwrite:
        print(f"SKIP (exists): {pdf.name}")
        return

    print(f"OCR: {pdf}")

    item = {
        "pdf": str(pdf),
        "md": str(out_md),
        "status": "ok",
        "pages": 0,
        "dpi": dpi,
        "error": None,
    }

    try:
        images = pdf_to_images(pdf, dpi=dpi)
        if max_pages and max_pages > 0:
            images = images[:max_pages]

        item["pages"] = len(images)

        md_lines = [f"# {pdf.stem}\n"]

        for i, img in enumerate(images, start=1):
            md_lines.append(f"\n## Page {i}\n")

            pred = ocr_page(ocr, img)
            lines = extract_lines(pred)

            if lines:
                md_lines.extend(lines)
            else:
                md_lines.append("(no text detected)")

            try:
                img.close()
            except Exception:
                pass

        out_md.write_text("\n".join(md_lines), encoding="utf-8")

    except Exception as e:
        item["status"] = "error"
        item["error"] = repr(e)
        print(f"ERROR on {pdf.name}: {e}")

    append_manifest(manifest_path, item)


def main():
    args = parse_args()

    os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "manifest.jsonl"

    ocr = PaddleOCR(lang="ch")

    pdfs: list[Path] = []
    if args.pdf:
        pdf_path = Path(args.pdf)
        if not pdf_path.exists():
            raise FileNotFoundError(f"--pdf not found: {pdf_path}")
        pdfs = [pdf_path]
    else:
        pdf_dir = Path(args.pdf_dir)
        if not pdf_dir.exists():
            raise FileNotFoundError(f"--pdf_dir not found: {pdf_dir}")
        pdfs = sorted(pdf_dir.glob("*.pdf"))

    if not pdfs:
        print("No PDFs found.")
        return

    print(f"Output dir: {out_dir}")
    print(f"Manifest: {manifest_path}")
    print(f"PDFs to process: {len(pdfs)}")
    print(f"DPI: {args.dpi}, max_pages: {args.max_pages if args.max_pages else 'ALL'}")
    print(f"Workers: {args.workers}")
    print("----")

    # 使用 ProcessPoolExecutor 来并行处理 PDF 文件
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        executor.map(lambda pdf: ocr_one_pdf(pdf, out_dir, manifest_path, ocr, args.dpi, args.max_pages, args.overwrite), pdfs)


if __name__ == "__main__":
    main()
