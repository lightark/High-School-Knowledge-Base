# physics-prep-rag

A lightweight local RAG project for teaching prep (PDF/DOCX/PPTX/PNG OCR) with online LLM calls.

## Directory layout
- assets/           Put your original files here (pdf/word/ppt/png)
- docs_text/        Parsed text output (raw/ and distilled/)
- ocr_cache/        OCR intermediate outputs (cached)
- index/            Chroma vector store persistence
- prompts/          Prompt templates for lesson plan / script / problems / advice
- scripts/          parse_all.py ingest.py generate.py (placeholders)
- db/               SQLite placeholder (future student analytics)
- output/           Generated materials

## Quick start
1) Put files in `assets/`
2) Install deps (see requirements.txt)
3) Run parsing -> indexing -> generation:
   - python3 scripts/parse_all.py
   - python3 scripts/ingest.py
   - python3 scripts/generate.py "匀变速直线运动 普通班 45分钟 教案"
