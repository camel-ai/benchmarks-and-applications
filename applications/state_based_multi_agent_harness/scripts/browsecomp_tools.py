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
#!/usr/bin/env python3
"""Interactively call the local BrowseComp-Plus search tools.

Examples:
    python scripts/browsecomp_tools.py
    python scripts/browsecomp_tools.py 'search("Ada Lovelace", top_k=3)'
"""

from __future__ import annotations

import argparse
import ast
import re
import shutil
import sys
import textwrap
from pathlib import Path
from typing import Any, Callable

import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from camel_harness.tool.browse_search import (  # noqa: E402
    DEFAULT_CORPUS_PATH,
    DEFAULT_EMBEDDING_MODEL,
    DEFAULT_EMBEDDING_URL,
    DEFAULT_INDEX_PATH,
    DEFAULT_SNIPPET_MAX_TOKENS,
    DEFAULT_SNIPPET_TOKENIZER,
    DEFAULT_TASK_PREFIX,
    configure_browse_search,
    get_document,
    search,
)

HELP_TEXT = """Available calls:
  search("query")
  search("query", top_k=10)
  get_document("docid")

Other commands:
  help       Show this message
  exit       Leave the console

Quotes are required around queries and document IDs. The input is parsed as a
restricted function call; arbitrary Python code is not executed.
"""

_TOOLS: dict[str, Callable[..., Any]] = {
    "search": search,
    "get_document": get_document,
}
_CONTROL_CHARACTERS = re.compile(r"[\x00-\x08\x0b-\x1f\x7f]")


class CommandError(ValueError):
    """Raised when a console command is invalid."""


def parse_tool_call(command: str) -> tuple[str, list[Any], dict[str, Any]]:
    """Parse a restricted ``search(...)`` or ``get_document(...)`` call."""
    try:
        parsed = ast.parse(command.strip(), mode="eval")
    except SyntaxError as exc:
        raise CommandError(f"Invalid syntax: {exc.msg}") from exc

    call = parsed.body
    if not isinstance(call, ast.Call) or not isinstance(call.func, ast.Name):
        raise CommandError("Enter search(...) or get_document(...).")
    if call.func.id not in _TOOLS:
        raise CommandError(f"Unknown tool {call.func.id!r}. Type 'help' for usage.")

    args: list[Any] = []
    kwargs: dict[str, Any] = {}
    try:
        for argument in call.args:
            if isinstance(argument, ast.Starred):
                raise CommandError("Starred arguments are not supported.")
            args.append(ast.literal_eval(argument))
        for keyword in call.keywords:
            if keyword.arg is None:
                raise CommandError("Expanded keyword arguments are not supported.")
            if keyword.arg in kwargs:
                raise CommandError(
                    f"Argument {keyword.arg!r} was supplied more than once."
                )
            kwargs[keyword.arg] = ast.literal_eval(keyword.value)
    except CommandError:
        raise
    except (ValueError, TypeError) as exc:
        raise CommandError("Arguments must be literal strings or integers.") from exc

    _validate_call(call.func.id, args, kwargs)
    return call.func.id, args, kwargs


def _validate_call(name: str, args: list[Any], kwargs: dict[str, Any]) -> None:
    allowed_keywords = {"query", "top_k"} if name == "search" else {"docid"}
    unexpected = set(kwargs) - allowed_keywords
    if unexpected:
        names = ", ".join(sorted(unexpected))
        raise CommandError(f"Unexpected argument(s) for {name}: {names}")

    maximum_positional = 2 if name == "search" else 1
    if len(args) > maximum_positional:
        raise CommandError(f"Too many positional arguments for {name}.")

    primary_name = "query" if name == "search" else "docid"
    if not args and primary_name not in kwargs:
        raise CommandError(f"{name} requires {primary_name!r}.")
    if args and primary_name in kwargs:
        raise CommandError(f"{primary_name!r} was supplied more than once.")

    primary_value = args[0] if args else kwargs[primary_name]
    if not isinstance(primary_value, str) or not primary_value.strip():
        raise CommandError(f"{primary_name!r} must be a non-empty quoted string.")

    if name == "search":
        if len(args) == 2 and "top_k" in kwargs:
            raise CommandError("'top_k' was supplied more than once.")
        top_k = args[1] if len(args) == 2 else kwargs.get("top_k", 5)
        if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k <= 0:
            raise CommandError("'top_k' must be a positive integer.")


def _clean_text(value: Any) -> str:
    return _CONTROL_CHARACTERS.sub("", str(value)).replace("\t", "    ")


def _split_front_matter(text: str) -> tuple[dict[str, str], str]:
    """Extract the simple YAML-like metadata used by the corpus documents."""
    cleaned = _clean_text(text).strip()
    if not cleaned.startswith("---\n"):
        return {}, cleaned
    metadata_text, separator, body = cleaned[4:].partition("\n---\n")
    if not separator:
        return {}, cleaned

    metadata: dict[str, str] = {}
    for line in metadata_text.splitlines():
        key, delimiter, value = line.partition(":")
        if delimiter and key.strip():
            metadata[key.strip()] = value.strip()
    return metadata, body.strip()


def _wrap_body(text: str, width: int, indent: str = "") -> str:
    """Wrap text while retaining paragraph and list boundaries."""
    lines: list[str] = []
    for raw_line in _clean_text(text).splitlines():
        line = raw_line.strip()
        if not line:
            if lines and lines[-1] != "":
                lines.append("")
            continue

        bullet = re.match(r"^((?:[-*]|\d+[.)])\s+)(.*)$", line)
        if bullet:
            prefix, content = bullet.groups()
            wrapped = textwrap.fill(
                content,
                width=width,
                initial_indent=indent + prefix,
                subsequent_indent=indent + " " * len(prefix),
                break_long_words=False,
                break_on_hyphens=False,
            )
        else:
            wrapped = textwrap.fill(
                line,
                width=width,
                initial_indent=indent,
                subsequent_indent=indent,
                break_long_words=False,
                break_on_hyphens=False,
            )
        lines.append(wrapped)
    return "\n".join(lines).rstrip()


def format_search_results(
    query: str,
    results: list[dict[str, Any]],
    width: int,
) -> str:
    """Render ranked search results for a terminal."""
    if not results:
        return f'No results found for "{_clean_text(query)}".'

    output = [f'Search results for "{_clean_text(query)}" ({len(results)}):']
    for rank, result in enumerate(results, start=1):
        metadata, body = _split_front_matter(result.get("snippet", ""))
        title = metadata.get("title")
        score = result.get("score")
        score_text = f"{score:.4f}" if isinstance(score, (int, float)) else "n/a"
        heading = f"[{rank}]"
        if title:
            heading += f" {_clean_text(title)}"
        output.extend(
            [
                "",
                heading,
                f"    docid: {_clean_text(result.get('docid', ''))}",
                f"    score: {score_text}",
                _wrap_body(body, width=width, indent="    "),
            ]
        )
    return "\n".join(output).rstrip()


def format_document(document: dict[str, Any] | None, width: int) -> str:
    """Render a complete corpus document for a terminal."""
    if document is None:
        return "Document not found."

    metadata, body = _split_front_matter(document.get("text", ""))
    title = metadata.pop("title", None)
    output = [title or f"Document {document.get('docid', '')}"]
    output.append(f"docid: {_clean_text(document.get('docid', ''))}")
    output.extend(f"{key}: {_clean_text(value)}" for key, value in metadata.items())
    output.extend(["", _wrap_body(body, width=width)])
    return "\n".join(output).rstrip()


def execute(
    command: str,
    width: int,
    before_call: Callable[[str], None] | None = None,
) -> str:
    """Execute one validated tool call and return its formatted output."""
    name, args, kwargs = parse_tool_call(command)
    if before_call is not None:
        before_call(name)
    result = _TOOLS[name](*args, **kwargs)
    if name == "search":
        query = args[0] if args else kwargs["query"]
        return format_search_results(query, result, width)
    return format_document(result, width)


def run_console(
    width: int,
    before_call: Callable[[str], None] | None = None,
) -> int:
    """Run the BrowseComp tool read-eval-print loop."""
    print("BrowseComp-Plus tool console. Type 'help' for usage, 'exit' to quit.")
    print("The local index and corpus are loaded when you run the first tool call.")
    while True:
        try:
            command = input("browsecomp> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0

        if not command:
            continue
        if command.lower() in {"exit", "exit()", "quit", "quit()"}:
            return 0
        if command.lower() in {"help", "help()", "?"}:
            print(HELP_TEXT)
            continue

        try:
            print(execute(command, width, before_call=before_call))
        except CommandError as exc:
            print(f"Input error: {exc}", file=sys.stderr)
        except Exception as exc:
            print(f"Tool error: {type(exc).__name__}: {exc}", file=sys.stderr)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command",
        nargs="?",
        help="Run one call, for example: 'search(\"Ada Lovelace\", top_k=3)'",
    )
    parser.add_argument("--index-path", default=DEFAULT_INDEX_PATH)
    parser.add_argument("--corpus-path", default=DEFAULT_CORPUS_PATH)
    parser.add_argument("--embedding-url", default=DEFAULT_EMBEDDING_URL)
    parser.add_argument("--embedding-model", default=DEFAULT_EMBEDDING_MODEL)
    parser.add_argument(
        "--embedding-timeout",
        type=float,
        default=10.0,
        help="Seconds to wait while checking the embedding endpoint.",
    )
    parser.add_argument("--task-prefix", default=DEFAULT_TASK_PREFIX)
    parser.add_argument(
        "--snippet-max-tokens",
        type=int,
        default=DEFAULT_SNIPPET_MAX_TOKENS,
        help="Maximum tokens per search snippet; use 0 to disable truncation.",
    )
    parser.add_argument("--snippet-tokenizer", default=DEFAULT_SNIPPET_TOKENIZER)
    parser.add_argument(
        "--no-search-gpu",
        action="store_true",
        help="Keep the FAISS search index on CPU.",
    )
    parser.add_argument(
        "--width",
        type=int,
        default=min(shutil.get_terminal_size(fallback=(100, 24)).columns, 120),
        help="Output width (default: current terminal width, capped at 120).",
    )
    args = parser.parse_args()
    if args.width < 40:
        parser.error("--width must be at least 40")
    if args.snippet_max_tokens < 0:
        parser.error("--snippet-max-tokens must be >= 0")
    if args.embedding_timeout <= 0:
        parser.error("--embedding-timeout must be > 0")
    return args


def check_embedding_endpoint(
    url: str,
    model: str,
    task_prefix: str,
    timeout: float,
) -> None:
    """Fail quickly when the configured server cannot create embeddings."""
    endpoint = f"{url.rstrip('/')}/v1/embeddings"
    try:
        response = requests.post(
            endpoint,
            json={"input": [task_prefix + "connection test"], "model": model},
            timeout=timeout,
        )
    except requests.RequestException as exc:
        raise RuntimeError(
            f"Cannot reach the embedding endpoint at {endpoint}: {exc}"
        ) from exc

    if response.ok:
        try:
            payload = response.json()
            embedding = payload["data"][0]["embedding"]
        except (KeyError, IndexError, TypeError, ValueError) as exc:
            raise RuntimeError(
                f"The embedding endpoint at {endpoint} returned an unexpected "
                "response."
            ) from exc
        if not embedding:
            raise RuntimeError(
                f"The embedding endpoint at {endpoint} returned no data."
            )
        return

    try:
        payload = response.json()
        detail = payload.get("message") or payload.get("error") or response.text
    except (TypeError, ValueError):
        detail = response.text
    detail = _clean_text(detail).strip() or response.reason
    hint = ""
    if "--is-embedding" in detail or "embedding model" in detail.lower():
        hint = " Restart the SGLang server with the --is-embedding flag."
    raise RuntimeError(
        f"Embedding endpoint check failed (HTTP {response.status_code}): "
        f"{detail}.{hint}"
    )


def make_before_call(args: argparse.Namespace) -> Callable[[str], None]:
    """Create a hook that checks dependencies and reports first-load progress."""
    first_search = True

    def before_call(name: str) -> None:
        nonlocal first_search
        if name != "search" or not first_search:
            return
        print(
            f"Checking embedding endpoint {args.embedding_url} ...",
            file=sys.stderr,
            flush=True,
        )
        check_embedding_endpoint(
            url=args.embedding_url,
            model=args.embedding_model,
            task_prefix=args.task_prefix,
            timeout=args.embedding_timeout,
        )
        print(
            "Embedding endpoint is ready. Loading the BrowseComp index and "
            "corpus (about 3.3 GB on disk); the first search can take a while ...",
            file=sys.stderr,
            flush=True,
        )
        first_search = False

    return before_call


def main() -> int:
    args = parse_args()
    configure_browse_search(
        index_path=args.index_path,
        corpus_path=args.corpus_path,
        embedding_url=args.embedding_url,
        embedding_model=args.embedding_model,
        task_prefix=args.task_prefix,
        snippet_max_tokens=args.snippet_max_tokens or None,
        snippet_tokenizer=args.snippet_tokenizer,
        use_gpu=not args.no_search_gpu,
    )
    before_call = make_before_call(args)

    if args.command:
        try:
            print(execute(args.command, args.width, before_call=before_call))
        except CommandError as exc:
            print(f"Input error: {exc}", file=sys.stderr)
            return 2
        except Exception as exc:
            print(f"Tool error: {type(exc).__name__}: {exc}", file=sys.stderr)
            return 1
        return 0
    return run_console(args.width, before_call=before_call)


if __name__ == "__main__":
    raise SystemExit(main())
