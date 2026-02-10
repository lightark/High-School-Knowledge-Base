#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Initialize a lightweight local RAG project for teaching prep:
- Assets: PDF / DOCX / PPTX / PNG
- Text extraction output: docs_text/
- OCR cache: ocr_cache/
- Vector index: index/ (Chroma)
- Prompts templates
- SQLite placeholder for future student analytics

Run:
  python3 init_physics_prep_rag.py
"""

from __future__ import annotations

import os
from pathlib import Path
from datetime import datetime
import sqlite3
import textwrap

PROJECT_NAME = "physics-prep-rag"


def safe_write(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        return
    path.write_text(content, encoding="utf-8")


def create_dirs(base: Path) -> None:
    dirs = [
        "assets/pdf",
        "assets/word",
        "assets/ppt",
        "assets/png",
        "docs_text/raw",
        "docs_text/distilled",
        "ocr_cache",
        "index",
        "prompts",
        "scripts",
        "output",
        "db",
        "tests",
    ]
    for d in dirs:
        (base / d).mkdir(parents=True, exist_ok=True)


def create_sqlite_placeholder(db_path: Path) -> None:
    if db_path.exists():
        return
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    cur = conn.cursor()

    # Minimal schema placeholders (not used now; reserved for future)
    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS students (
          id TEXT PRIMARY KEY,
          name TEXT,
          class_name TEXT,
          notes TEXT,
          created_at TEXT
        );
        """
    )
    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS assessments (
          id TEXT PRIMARY KEY,
          student_id TEXT,
          date TEXT,
          topic TEXT,
          score REAL,
          mistakes_json TEXT,
          created_at TEXT,
          FOREIGN KEY(student_id) REFERENCES students(id)
        );
        """
    )
    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS mastery (
          id TEXT PRIMARY KEY,
          student_id TEXT,
          topic TEXT,
          level INTEGER,
          updated_at TEXT,
          FOREIGN KEY(student_id) REFERENCES students(id)
        );
        """
    )

    conn.commit()
    conn.close()


def main() -> None:
    cwd = Path.cwd()
    base = cwd / PROJECT_NAME
    base.mkdir(parents=True, exist_ok=True)

    create_dirs(base)

    # ---- Config ----
    config = textwrap.dedent(
        f"""\
        # Project config (edit as needed)
        project:
          name: "{PROJECT_NAME}"
          created_at: "{datetime.now().isoformat(timespec='seconds')}"

        # Online LLM provider (choose ONE provider and fill in)
        llm:
          provider: "openrouter"   # openrouter | groq | gemini | other
          base_url: "https://openrouter.ai/api/v1"
          api_key_env: "OPENROUTER_API_KEY"
          model: "openrouter/auto"  # example; replace with a free/low-cost model route you prefer
          timeout_seconds: 60

        # Embeddings
        # NOTE: You can start with online embeddings (or later switch to local embeddings if desired).
        embeddings:
          provider: "openai_compatible"     # openai_compatible | other
          base_url: "https://openrouter.ai/api/v1"
          api_key_env: "OPENROUTER_API_KEY"
          model: "text-embedding-3-small"   # example; change based on provider support
          batch_size: 64

        # Chroma vector store
        vector_store:
          type: "chroma"
          persist_dir: "index"
          collection: "teaching_docs"

        # Ingestion / parsing
        parsing:
          # PDF: prefer text extraction; fall back to OCR if page has too little text
          pdf_min_text_chars_for_no_ocr: 80

          # OCR settings (PNG + scanned PDF pages)
          ocr:
            enabled: true
            engine: "tesseract"  # tesseract
            language: "chi_sim+eng"
            dpi: 300

        # Chunking (tune later)
        chunking:
          strategy: "hybrid"     # hybrid | by_heading | by_page | fixed
          max_chars: 1800
          overlap_chars: 200

        # SQLite placeholder (reserved for future student analytics)
        sqlite:
          enabled: true
          path: "db/teacher_assistant.sqlite3"
        """
    )
    safe_write(base / "config.yaml", config)

    # ---- README ----
    readme = textwrap.dedent(
        """\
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
        """
    )
    safe_write(base / "README.md", readme)

    # ---- requirements ----
    # Kept intentionally small; you can expand later.
    requirements = textwrap.dedent(
        """\
        # Core
        pyyaml>=6.0
        tqdm>=4.66.0

        # Parsing
        pymupdf>=1.23.0
        python-docx>=1.1.0
        python-pptx>=0.6.23

        # OCR
        pillow>=10.0.0
        pytesseract>=0.3.10

        # Vector DB
        chromadb>=0.5.0

        # RAG framework (choose one; start with LlamaIndex)
        llama-index>=0.10.0
        """
    )
    safe_write(base / "requirements.txt", requirements)

    # ---- Prompt templates ----
    lesson_plan = textwrap.dedent(
        """\
        你是一位资深高中物理教师与教研员。你将收到“检索到的资料片段（带来源）”。
        任务：基于这些资料，生成一份【可直接上课】的教案。

        输出要求：
        - 适用对象：{class_type}（例如：普通班/提高班）
        - 课时：{minutes}分钟
        - 结构必须包含：
          1) 教学目标（知识/方法/素养）
          2) 教学重难点
          3) 教学流程（按时间分配，含教师活动/学生活动/提问点）
          4) 易错点与纠错话术（至少5条）
          5) 板书设计（分区/关键式子/图示提示）
          6) 当堂练习（分层：基础2题/提高2题，给答案要点）
        - 必须在末尾列出【依据来源】（文件名+页码/幻灯片号/图片名）。
        - 如果资料不足，请明确写出“缺口”，并给出你建议补充的资料类型。
        """
    )
    safe_write(base / "prompts" / "lesson_plan.md", lesson_plan)

    lecture_script = textwrap.dedent(
        """\
        你是一位擅长课堂表达的高中物理教师。基于检索资料，写一份【讲稿】：
        - 口语化但严谨
        - 关键处要“停顿/强调/板书提示”
        - 每个关键概念配一个直观类比或图像化解释（最多2个）
        - 最后给“课堂追问链”（由浅入深6问）
        - 末尾列出【依据来源】
        """
    )
    safe_write(base / "prompts" / "lecture_script.md", lecture_script)

    problem_set = textwrap.dedent(
        """\
        基于检索资料，为生成一套题目（可当堂/作业）：
        - 基础：3题（检测概念）
        - 中档：3题（方法迁移）
        - 提高：2题（综合/变式）
        - 每题提供：考点、易错点提示、答案要点（不必写超长解析）
        - 题目风格要贴近高中物理常见题型
        - 末尾列出【依据来源】
        """
    )
    safe_write(base / "prompts" / "problem_set.md", problem_set)

    teaching_advice = textwrap.dedent(
        """\
        基于检索资料，给出【教学建议清单】：
        - 最佳讲解顺序（理由）
        - 学生最可能误解的3个点（如何预防）
        - 课堂互动设计建议（演示/提问/小练）
        - 若分层教学（普通/提高）应如何调整
        - 末尾列出【依据来源】
        """
    )
    safe_write(base / "prompts" / "teaching_advice.md", teaching_advice)

    # ---- Script placeholders ----
    safe_write(
        base / "scripts" / "parse_all.py",
        textwrap.dedent(
            """\
            #!/usr/bin/env python3
            # Placeholder: parse assets (PDF/DOCX/PPTX/PNG OCR) -> docs_text/ + manifest.jsonl
            # You will implement:
            # - PDF text extraction via PyMuPDF; fallback OCR for scanned pages
            # - DOCX via python-docx
            # - PPTX via python-pptx (slides + speaker notes)
            # - PNG via OCR (pytesseract)
            #
            # Output each parsed file as Markdown under docs_text/raw/
            # and write chunk-level metadata to manifest.jsonl.
            #
            # Run: python3 scripts/parse_all.py
            print("parse_all.py placeholder (not implemented yet).")
            """
        ),
    )

    safe_write(
        base / "scripts" / "ingest.py",
        textwrap.dedent(
            """\
            #!/usr/bin/env python3
            # Placeholder: ingest docs_text/ into Chroma using LlamaIndex
            #
            # Run: python3 scripts/ingest.py
            print("ingest.py placeholder (not implemented yet).")
            """
        ),
    )

    safe_write(
        base / "scripts" / "generate.py",
        textwrap.dedent(
            """\
            #!/usr/bin/env python3
            # Placeholder: query -> retrieve relevant chunks -> call online LLM -> write output/*
            #
            # Run: python3 scripts/generate.py "你的需求..."
            import sys
            q = sys.argv[1] if len(sys.argv) > 1 else ""
            print("generate.py placeholder (not implemented yet). Query =", q)
            """
        ),
    )

    # ---- Minimal test set placeholder ----
    safe_write(
        base / "tests" / "regression_questions.txt",
        "匀变速直线运动 普通班 45分钟 教案\n牛顿第二定律 讲稿（含板书）\n动量守恒 分层作业\n",
    )

    # ---- SQLite placeholder ----
    create_sqlite_placeholder(base / "db" / "teacher_assistant.sqlite3")

    # ---- .gitignore ----
    gitignore = textwrap.dedent(
        """\
        __pycache__/
        .DS_Store
        .venv/
        output/
        ocr_cache/
        index/
        *.sqlite3
        """
    )
    safe_write(base / ".gitignore", gitignore)

    print(f"✅ Project scaffold created: {base}")
    print("\nNext steps (optional):")
    print(f"  1) cd {PROJECT_NAME}")
    print("  2) python3 -m venv .venv && source .venv/bin/activate")
    print("  3) pip install -r requirements.txt")
    print("  4) Put files into assets/ (pdf/word/ppt/png)")
    print("  5) Implement scripts/parse_all.py, ingest.py, generate.py (placeholders exist)")


if __name__ == "__main__":
    main()
