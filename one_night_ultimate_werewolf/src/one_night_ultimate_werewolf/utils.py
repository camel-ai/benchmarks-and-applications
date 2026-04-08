from __future__ import annotations

import json
import os
import random
from typing import Any, Dict, Iterable, List


def seed_everything(seed: int) -> None:
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import numpy as np  # pylint: disable=import-error

        np.random.seed(seed)
    except Exception:
        pass


def merge_unique(base: List[str], new_items: Iterable[str]) -> List[str]:
    seen = set(base)
    merged = list(base)
    for item in new_items:
        if item not in seen:
            merged.append(item)
            seen.add(item)
    return merged


def safe_json_dumps(data: Dict[str, Any]) -> str:
    return json.dumps(data, ensure_ascii=True, separators=(",", ":"))
