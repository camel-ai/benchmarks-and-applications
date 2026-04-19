# ========= Copyright 2023-2026 @ CAMEL-AI.org. All Rights Reserved. =========
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ========= Copyright 2023-2026 @ CAMEL-AI.org. All Rights Reserved. =========
"""CLI entrypoint for scholarly video abstract generation."""

from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Prepare a paper workspace from a PDF and run the CAMEL-based "
            "scholarly video abstract generation pipeline."
        )
    )
    parser.add_argument(
        "--input_pdf",
        type=Path,
        required=True,
        help="Path to the source paper PDF.",
    )
    parser.add_argument(
        "--work_dir",
        type=Path,
        required=True,
        help=(
            "Paper workspace directory. The runner copies the PDF here and "
            "writes content.json if it does not exist."
        ),
    )
    parser.add_argument(
        "--out_dir",
        type=Path,
        required=True,
        help="Output directory for generated artifacts.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        required=True,
        help="Local YAML configuration file with provider credentials.",
    )
    parser.add_argument("--plan_by", default="GEMINI", help="Planning model key.")
    parser.add_argument("--eval_by", default="GPT4_AZ", help="Evaluation model key.")
    parser.add_argument(
        "--art_work",
        default="GEMINI",
        help="Model key used for artwork generation prompts.",
    )
    return parser.parse_args()


def ensure_paths(args: argparse.Namespace) -> None:
    if not args.input_pdf.exists():
        raise SystemExit(f"Input PDF not found: {args.input_pdf}")
    if args.input_pdf.suffix.lower() != ".pdf":
        raise SystemExit(f"Input file must be a PDF: {args.input_pdf}")
    if not args.config.exists():
        raise SystemExit(
            "Config file not found. Copy config.example.yml to config.yml and "
            f"fill in your credentials: {args.config}"
        )


def prepare_workspace(input_pdf: Path, work_dir: Path) -> tuple[Path, Path]:
    work_dir = work_dir.resolve()
    work_dir.mkdir(parents=True, exist_ok=True)

    target_pdf = work_dir / input_pdf.name
    if input_pdf.resolve() != target_pdf.resolve():
        shutil.copy2(input_pdf, target_pdf)

    content_json = work_dir / "content.json"
    if not content_json.exists():
        content = extract_content_from_pdf(target_pdf)
        content_json.write_text(
            json.dumps(content, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    return work_dir, target_pdf


def extract_content_from_pdf(pdf_path: Path) -> dict[str, object]:
    try:
        from docling.document_converter import DocumentConverter
    except ImportError as exc:
        raise SystemExit(
            "Docling is required to prepare content.json. "
            "Install dependencies with: pip install -r requirements.txt"
        ) from exc

    converter = DocumentConverter()
    result = converter.convert(str(pdf_path))

    content = {
        "title": "",
        "authors": [],
        "content": "",
        "figures": [],
        "tables": [],
        "url": "",
    }

    document = getattr(result, "document", None)
    if document is not None and hasattr(document, "export_to_markdown"):
        content["content"] = document.export_to_markdown()
        content["title"] = getattr(document, "title", "") or ""
        content["authors"] = getattr(document, "authors", []) or []
    else:
        content["content"] = getattr(result, "text", str(result))

    return content


def run_pipeline(args: argparse.Namespace, work_dir: Path, out_dir: Path) -> None:
    os.environ.setdefault("CUDA_LAUNCH_BLOCKING", "1")

    from pipeline.preacher import Preacher

    package_root = Path(__file__).resolve().parent
    schedule_example_path = package_root / "memory" / "schedule_example.json"
    out_dir.mkdir(parents=True, exist_ok=True)

    agent = Preacher(
        input_path=work_dir,
        output_dir=out_dir.resolve(),
        llm_config_path=args.config.resolve(),
        schedule_example_path=schedule_example_path.resolve(),
        plan_by=args.plan_by,
        eval_by=args.eval_by,
        art_work=args.art_work,
        with_example=True,
        with_reflection=True,
        with_rollback=True,
        silent=False,
    )
    agent.run()


def main() -> int:
    args = parse_args()
    ensure_paths(args)
    work_dir, target_pdf = prepare_workspace(args.input_pdf, args.work_dir)
    print(f"Prepared workspace: {work_dir}")
    print(f"Paper PDF: {target_pdf}")
    print(f"Output directory: {args.out_dir.resolve()}")
    run_pipeline(args, work_dir, args.out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
