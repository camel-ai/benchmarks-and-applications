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

"""SWE-bench benchmark integration for CAMEL-AI.

This module mirrors the official ``swebench.inference.run_api`` workflow while
replacing its model invocation stack with CAMEL's ``ChatAgent``. It produces a
prediction file that is directly compatible with the official
``swebench.harness.run_evaluation`` script.
"""

from __future__ import annotations

import json
import logging
import random
from pathlib import Path
from typing import Any, Dict, Literal, Optional, Set, Tuple

import numpy as np
from datasets import load_dataset, load_from_disk
from tqdm import tqdm

from camel.agents import ChatAgent
from camel.benchmarks.base import BaseBenchmark
from camel.messages import BaseMessage
from swebench.inference.make_datasets.utils import extract_diff

logger = logging.getLogger(__name__)


def _split_prompt(text: str) -> Tuple[str, str]:
    r"""Split a SWE-bench prompt into (system, user) parts.

    The oracle dataset packs the system and user turns into a single string;
    the original ``run_api.py`` sends the first line as system prompt and the
    remainder as the user message. We follow the same behavior for parity.
    """
    if "\n" not in text:
        return text.strip(), ""
    system, user = text.split("\n", 1)
    return system.strip(), user.strip()


class SWEbenchBenchmark(BaseBenchmark):
    r"""SWE-bench inference benchmark.

    Args:
        dataset_name_or_path (str): HF dataset name or local dataset path.
            Typically ``princeton-nlp/SWE-bench_oracle``.
        split (str): Dataset split to run on. (default: :obj:`"test"`)
        save_to (str): Path to the prediction jsonl file.
        shard_id (Optional[int]): Current shard id (0-indexed). (default:
            :obj:`None`)
        num_shards (Optional[int]): Total shard count. (default: :obj:`None`)
        processes (int): Kept for API symmetry; not used directly.
    """

    def __init__(
        self,
        dataset_name_or_path: str,
        split: str,
        save_to: str,
        data_dir: str = ".cache/swebench",
        shard_id: Optional[int] = None,
        num_shards: Optional[int] = None,
        processes: int = 1,
    ) -> None:
        super().__init__("swebench", data_dir, save_to, processes)
        self.dataset_name_or_path = dataset_name_or_path
        self.split = split
        self.shard_id = shard_id
        self.num_shards = num_shards
        self.output_path = Path(save_to)
        self.output_path.parent.mkdir(parents=True, exist_ok=True)

    def download(self) -> "SWEbenchBenchmark":
        r"""Download the dataset to the cache directory."""
        # ``load`` already downloads when missing; keep this for API symmetry.
        self.load(force_download=True)
        return self

    def load(self, force_download: bool = False) -> "SWEbenchBenchmark":
        if force_download:
            logger.info("Force downloading SWE-bench dataset...")
        if Path(self.dataset_name_or_path).exists():
            dataset = load_from_disk(self.dataset_name_or_path)
        else:
            dataset = load_dataset(
                self.dataset_name_or_path,
                cache_dir=str(self.data_dir),
                download_mode=(
                    "force_redownload" if force_download else "reuse_dataset_if_exists"
                ),
            )

        if self.split not in dataset:
            raise ValueError(
                f"Invalid split {self.split} for dataset "
                f"{self.dataset_name_or_path}"
            )

        split_ds = dataset[self.split]
        lengths = np.array(list(map(len, split_ds["text"])))
        split_ds = split_ds.select(np.argsort(lengths))

        if self.shard_id is not None and self.num_shards is not None:
            split_ds = split_ds.shard(
                num_shards=self.num_shards,
                index=self.shard_id,
                contiguous=True,
            )

        self._data[self.split] = split_ds
        return self

    def _prepare_subset(
        self,
        data,
        randomize: bool,
        subset: Optional[int],
    ):
        items = list(data)
        if randomize:
            random.shuffle(items)
        if subset:
            items = items[:subset]
        return items

    def _existing_predictions(self) -> Set[str]:
        if not self.output_path.exists():
            return set()
        ids: Set[str] = set()
        with open(self.output_path, "r", encoding="utf-8") as reader:
            for line in reader:
                try:
                    payload = json.loads(line)
                except json.JSONDecodeError:
                    continue
                inst_id = payload.get("instance_id")
                if inst_id:
                    ids.add(inst_id)
                    self._results.append(payload)
        if ids:
            logger.info("Found %d existing predictions. Resuming...", len(ids))
        return ids

    def _build_agent(self, template_agent: ChatAgent, system_prompt: str) -> ChatAgent:
        r"""Clone the template agent with a per-instance system prompt."""
        return ChatAgent(
            system_message=system_prompt,
            model=template_agent.model_backend,
        )

    def run(  # type: ignore[override]
        self,
        agent: ChatAgent,
        on: Literal["train", "valid", "test", "dev", "validation"] = "test",
        randomize: bool = False,
        subset: Optional[int] = None,
        *args,
        **kwargs,
    ) -> Dict[str, Any]:
        if on != self.split:
            raise ValueError(
                f"SWE-bench benchmark configured for split '{self.split}' "
                f"but received '{on}'."
            )

        if self.split not in self._data:
            self.load()

        data = self._prepare_subset(self._data[self.split], randomize, subset)
        existing_ids = self._existing_predictions()
        to_run = [item for item in data if item["instance_id"] not in existing_ids]
        self.output_path.parent.mkdir(parents=True, exist_ok=True)

        logger.info(
            "Starting SWE-bench inference: %d total, %d remaining after resume.",
            len(data),
            len(to_run),
        )

        with open(self.output_path, "a", encoding="utf-8") as writer:
            for datum in tqdm(to_run, desc="SWE-bench inference"):
                instance_id = datum["instance_id"]
                system_prompt, user_prompt = _split_prompt(datum["text"])
                local_agent = self._build_agent(agent, system_prompt)

                try:
                    response = local_agent.step(
                        BaseMessage.make_user_message(
                            role_name="User", content=user_prompt
                        )
                    )
                    content = response.msgs[0].content if response.msgs else ""
                    prediction = {
                        "instance_id": instance_id,
                        "model_name_or_path": agent.model_type.value,
                        "text": f"{datum['text']}\n\n",
                        "full_output": content,
                        "model_patch": extract_diff(content),
                    }
                    writer.write(json.dumps(prediction, ensure_ascii=False) + "\n")
                    writer.flush()
                    self._results.append(prediction)
                except Exception as exc:  # pragma: no cover - best effort logging
                    logger.warning(
                        "Failed to process instance %s: %s", instance_id, exc
                    )
                    error_payload = {
                        "instance_id": instance_id,
                        "model_name_or_path": agent.model_type.value,
                        "text": f"{datum['text']}\n\n",
                        "full_output": "",
                        "model_patch": "",
                        "error": str(exc),
                    }
                    writer.write(json.dumps(error_payload, ensure_ascii=False) + "\n")
                    writer.flush()
                    self._results.append(error_payload)

        summary = {
            "total": len(data),
            "completed": len(self._results),
            "output_path": str(self.output_path),
        }
        logger.info(
            "Finished SWE-bench inference. Completed %d / %d instances.",
            summary["completed"],
            summary["total"],
        )
        return summary
