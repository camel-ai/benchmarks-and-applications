"""
dummy.example.py

A safe environment checker for this use case.

- Loads .env (if present) using python-dotenv
- Validates required environment variables
- Prints masked secrets (never prints full API keys)
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, List, Optional

try:
    from dotenv import load_dotenv
except ImportError as exc:
    raise RuntimeError(
        "python-dotenv is not installed. Please run: pip install python-dotenv"
    ) from exc


def mask_secret(value: Optional[str], keep: int = 4) -> str:
    """Mask secrets for safe printing."""
    if not value:
        return "<NOT SET>"
    if len(value) <= keep * 2:
        return "*" * len(value)
    return f"{value[:keep]}{'*' * (len(value) - keep * 2)}{value[-keep:]}"


def find_env_file() -> Optional[Path]:
    """Find .env in current directory (or return None)."""
    p = Path(".env")
    return p if p.exists() else None


def main() -> None:
    env_file = find_env_file()
    load_dotenv(dotenv_path=str(env_file) if env_file else None)

    required_keys = [
        "CHAT_MODEL_NAME",
        "CHAT_API_KEY",
        "CHAT_BASE_URL",
        "GENERATION_API_KEY",
        "GENERATION_BASE_URL",
    ]

    optional_keys = [
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "CLIP_SIM_THRESHOLD",
    ]

    missing: List[str] = [k for k in required_keys if not os.getenv(k)]
    if missing:
        print("❌ Missing required environment variables:")
        for k in missing:
            print(f"  - {k}")
        print("\nFix:")
        print("  1) Copy .env.example to .env")
        print("  2) Fill in the required values")
        raise SystemExit(1)

    print("✅ All required environment variables are set.\n")

    def dump(keys: List[str], title: str) -> None:
        print(f"[{title}]")
        for k in keys:
            v = os.getenv(k)
            if "KEY" in k or "TOKEN" in k or "SECRET" in k:
                print(f"  {k} = {mask_secret(v)}")
            else:
                print(f"  {k} = {v if v else '<NOT SET>'}")
        print()

    dump(required_keys, "REQUIRED")
    dump(optional_keys, "OPTIONAL")

    print("Next step:")
    print("  Run the main pipeline script after you have a valid bench JSON input.")


if __name__ == "__main__":
    main()