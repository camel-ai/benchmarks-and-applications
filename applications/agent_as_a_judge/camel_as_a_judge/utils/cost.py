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
Cost tracking module for CAMEL-based Agent-as-a-Judge.

Tracks LLM inference costs across all operations.
"""

from typing import Dict, Any, List


class Cost:
    """
    Track LLM costs across operations.

    Maintains both accumulated total cost and a list of individual costs
    for detailed cost analysis.
    """

    def __init__(self) -> None:
        """Initialize cost tracking with zero values."""
        self._accumulated_cost: float = 0.0
        self._costs: List[float] = []
        self._token_counts: Dict[str, int] = {
            "input_tokens": 0,
            "output_tokens": 0,
        }
        self._inference_times: List[float] = []

    @property
    def accumulated_cost(self) -> float:
        """Get the total accumulated cost."""
        return self._accumulated_cost

    @accumulated_cost.setter
    def accumulated_cost(self, value: float) -> None:
        """Set the accumulated cost with validation."""
        if value < 0:
            raise ValueError("Total cost cannot be negative.")
        self._accumulated_cost = value

    @property
    def costs(self) -> List[float]:
        """Get the list of individual costs."""
        return self._costs

    @property
    def total_input_tokens(self) -> int:
        """Get total input tokens used."""
        return self._token_counts["input_tokens"]

    @property
    def total_output_tokens(self) -> int:
        """Get total output tokens generated."""
        return self._token_counts["output_tokens"]

    @property
    def total_inference_time(self) -> float:
        """Get total inference time in seconds."""
        return sum(self._inference_times)

    def add_cost(self, value: float) -> None:
        """
        Add a cost entry.

        Args:
            value: Cost value to add (must be non-negative)

        Raises:
            ValueError: If value is negative
        """
        if value < 0:
            raise ValueError("Added cost cannot be negative.")
        self._accumulated_cost += value
        self._costs.append(value)

    def add_tokens(self, input_tokens: int = 0, output_tokens: int = 0) -> None:
        """
        Add token counts.

        Args:
            input_tokens: Number of input tokens used
            output_tokens: Number of output tokens generated
        """
        self._token_counts["input_tokens"] += input_tokens
        self._token_counts["output_tokens"] += output_tokens

    def add_inference_time(self, time_seconds: float) -> None:
        """
        Add inference time.

        Args:
            time_seconds: Inference time in seconds
        """
        if time_seconds >= 0:
            self._inference_times.append(time_seconds)

    def add_usage(
        self,
        cost: float = 0.0,
        input_tokens: int = 0,
        output_tokens: int = 0,
        inference_time: float = 0.0,
    ) -> None:
        """
        Add complete usage statistics from an LLM call.

        Args:
            cost: Cost of the call
            input_tokens: Number of input tokens
            output_tokens: Number of output tokens
            inference_time: Time taken for inference
        """
        if cost > 0:
            self.add_cost(cost)
        self.add_tokens(input_tokens, output_tokens)
        if inference_time > 0:
            self.add_inference_time(inference_time)

    def get(self) -> Dict[str, Any]:
        """
        Get all cost statistics as a dictionary.

        Returns:
            Dictionary containing accumulated_cost, costs list, token counts,
            and inference times
        """
        return {
            "accumulated_cost": self._accumulated_cost,
            "costs": self._costs,
            "input_tokens": self._token_counts["input_tokens"],
            "output_tokens": self._token_counts["output_tokens"],
            "total_tokens": self._token_counts["input_tokens"]
            + self._token_counts["output_tokens"],
            "inference_times": self._inference_times,
            "total_inference_time": self.total_inference_time,
            "num_calls": len(self._costs),
        }

    def log(self) -> str:
        """
        Get a formatted log string of cost statistics.

        Returns:
            Formatted string with cost details
        """
        stats = self.get()
        lines = [
            f"Accumulated Cost: ${stats['accumulated_cost']:.6f}",
            f"Number of Calls: {stats['num_calls']}",
            f"Input Tokens: {stats['input_tokens']:,}",
            f"Output Tokens: {stats['output_tokens']:,}",
            f"Total Tokens: {stats['total_tokens']:,}",
            f"Total Inference Time: {stats['total_inference_time']:.2f}s",
        ]
        return "\n".join(lines)

    def reset(self) -> None:
        """Reset all cost tracking to initial state."""
        self._accumulated_cost = 0.0
        self._costs = []
        self._token_counts = {"input_tokens": 0, "output_tokens": 0}
        self._inference_times = []

    def __repr__(self) -> str:
        """String representation of cost tracker."""
        return f"Cost(total=${self._accumulated_cost:.6f}, calls={len(self._costs)})"
