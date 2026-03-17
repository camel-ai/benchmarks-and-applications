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
"""
Memory module to store and retrieve historical judgments.

Provides persistence for judgment history to enable:
- Historical context in evaluations
- Learning from past decisions
- Audit trail of judgments
"""

import os
import json
import logging
from pathlib import Path
from typing import Dict, List, Optional, Any
from datetime import datetime


logger = logging.getLogger(__name__)


class Memory:
    """
    Store and retrieve historical judgments.

    Maintains an in-memory list of judgments that can be persisted
    to JSON files for later retrieval.
    """

    def __init__(self, memory_file: Optional[Path] = None):
        """
        Initialize memory storage.

        Args:
            memory_file: Optional path to JSON file for persistence
        """
        self.judgments: List[Dict[str, Any]] = []
        self.memory_file = Path(memory_file) if memory_file else None

    def add_judgment(
        self,
        criteria: str,
        satisfied: bool,
        reason: List[str],
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        """
        Add a new judgment to memory.

        Args:
            criteria: The requirement/criteria that was evaluated
            satisfied: Whether the criteria was satisfied
            reason: List of reasons for the judgment
            metadata: Optional additional metadata (e.g., timestamps, model info)
        """
        new_judgment = {
            "criteria": criteria,
            "satisfied": satisfied,
            "reason": reason,
            "timestamp": datetime.now().isoformat(),
        }

        if metadata:
            new_judgment["metadata"] = metadata

        self.judgments.append(new_judgment)
        logger.debug(
            f"Added new judgment for criteria: '{criteria[:50]}...', Satisfied: {satisfied}"
        )

    def save_to_file(self) -> bool:
        """
        Save judgments to file.

        Returns:
            True if save successful, False otherwise
        """
        if not self.memory_file:
            logger.error("No memory file provided.")
            return False

        try:
            # Ensure parent directory exists
            self.memory_file.parent.mkdir(parents=True, exist_ok=True)

            with open(self.memory_file, "w") as file:
                json.dump(
                    {
                        "judge_stats": self.judgments,
                        "saved_at": datetime.now().isoformat(),
                        "total_judgments": len(self.judgments),
                    },
                    file,
                    indent=2,
                )
            logger.info(
                f"Saved {len(self.judgments)} judgments to file '{self.memory_file}'."
            )
            return True
        except Exception as e:
            logger.error(f"Failed to save judgments to file '{self.memory_file}': {e}")
            return False

    def load_from_file(self) -> bool:
        """
        Load judgments from file.

        Returns:
            True if load successful, False otherwise
        """
        if not self.memory_file or not self.memory_file.exists():
            logger.warning(f"Memory file '{self.memory_file}' not found.")
            return False

        try:
            with open(self.memory_file, "r") as file:
                data = json.load(file)
                self.judgments = data.get("judge_stats", [])
            logger.info(
                f"Loaded {len(self.judgments)} judgments from file '{self.memory_file}'."
            )
            return True
        except Exception as e:
            logger.error(
                f"Failed to load judgments from file '{self.memory_file}': {e}"
            )
            return False

    def get_historical_evidence(self) -> str:
        """
        Get formatted historical judgments as evidence.

        Returns:
            Formatted string of all historical judgments
        """
        # Try to load from file if judgments are empty
        if not self.judgments and self.memory_file:
            if not os.path.exists(self.memory_file):
                logger.warning(f"File '{self.memory_file}' not found.")
                return "No historical judgments available."

            self.load_from_file()

        if not self.judgments:
            logger.warning("No historical judgments available.")
            return "No historical judgments available."

        historical_evidence = "\n".join(
            self._format_judgment(i, judgment)
            for i, judgment in enumerate(self.judgments, 1)
        )
        logger.info(f"Retrieved {len(self.judgments)} historical judgments.")
        return historical_evidence

    def get_judgment_by_criteria(self, criteria: str) -> Optional[Dict[str, Any]]:
        """
        Find a previous judgment by criteria.

        Args:
            criteria: The criteria to search for

        Returns:
            The judgment dict if found, None otherwise
        """
        for judgment in self.judgments:
            if judgment.get("criteria") == criteria:
                return judgment
        return None

    def get_satisfaction_rate(self) -> float:
        """
        Calculate the rate of satisfied judgments.

        Returns:
            Percentage of satisfied judgments (0.0 to 1.0)
        """
        if not self.judgments:
            return 0.0

        satisfied_count = sum(1 for j in self.judgments if j.get("satisfied"))
        return satisfied_count / len(self.judgments)

    def get_summary(self) -> Dict[str, Any]:
        """
        Get a summary of all judgments.

        Returns:
            Dictionary with judgment statistics
        """
        total = len(self.judgments)
        satisfied = sum(1 for j in self.judgments if j.get("satisfied"))

        return {
            "total_judgments": total,
            "satisfied": satisfied,
            "unsatisfied": total - satisfied,
            "satisfaction_rate": self.get_satisfaction_rate(),
        }

    def clear(self) -> None:
        """Clear all judgments from memory."""
        self.judgments = []
        logger.info("Cleared all judgments from memory.")

    @staticmethod
    def _format_judgment(index: int, judgment: Dict[str, Any]) -> str:
        """
        Format a single judgment for display.

        Args:
            index: The judgment index (1-based)
            judgment: The judgment dictionary

        Returns:
            Formatted string representation
        """
        criteria = judgment.get("criteria", "No criteria available")
        satisfied = "Yes" if judgment.get("satisfied") else "No"

        # Handle both direct reason field and nested llm_stats.reason
        reasons = judgment.get("reason", [])
        if not reasons:
            llm_stats = judgment.get("llm_stats", {})
            reasons = llm_stats.get("reason", [])

        if isinstance(reasons, list):
            formatted_reasons = (
                "\n      ".join(reasons) if reasons else "No reasoning provided"
            )
        else:
            formatted_reasons = reasons if reasons else "No reasoning provided"

        timestamp = judgment.get("timestamp", "Unknown time")

        output = (
            f"\n{'='*60}"
            f"\nRequirement {index}:"
            f"\n{'-'*60}"
            f"\nCriteria   : {criteria}"
            f"\nSatisfied  : {satisfied}"
            f"\nTimestamp  : {timestamp}"
            f"\nReason     :\n      {formatted_reasons}"
            f"\n{'='*60}\n"
        )

        return output

    def __len__(self) -> int:
        """Return the number of judgments in memory."""
        return len(self.judgments)

    def __repr__(self) -> str:
        """String representation of memory."""
        return f"Memory(judgments={len(self.judgments)}, file={self.memory_file})"
