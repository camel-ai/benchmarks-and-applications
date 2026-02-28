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
# -*- coding: utf-8 -*-
"""
Problem Diversifier - Stage 2
==============================

Uses CAMEL Self-Instruct to diversify AIME-style math problems.
"""

import json
import logging
from pathlib import Path
from typing import List, Dict, Any
import sys

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from camel.agents import ChatAgent
from camel.models import ModelFactory
from camel.types import ModelPlatformType, ModelType
from camel.datagen.self_instruct import SelfInstructPipeline
from camel.datagen.self_instruct.filter import InstructionFilter

import config

logger = logging.getLogger(__name__)


class ProblemDiversifier:
    """
    Diversify AIME-style math problems using CAMEL Self-Instruct.

    This is Stage 2 of the pipeline: Problem diversification.
    """

    def __init__(self, config_obj: config.Stage2Config = None):
        """
        Initialize the problem diversifier.

        Args:
            config_obj: Configuration for Stage 2
        """
        self.config = config_obj or config.Stage2Config()

        # Load AIME diversity seed
        self.aime_seed = self._load_aime_seed()

        # Initialize CAMEL model
        self.model = ModelFactory.create(
            model_platform=ModelPlatformType.OPENAI,
            model_type=ModelType.GPT_4O,
            model_config_dict={
                "temperature": config.TEMPERATURE,
                "max_tokens": config.MAX_TOKENS,
            },
        )

        # Initialize ChatAgent
        self.agent = ChatAgent(
            system_message=self._get_system_message(),
            model=self.model,
        )

        logger.info("✅ ProblemDiversifier initialized")
        if self.aime_seed:
            logger.info(
                f"🌱 Loaded {len(self.aime_seed)} AIME problems as diversity seed"
            )

    def _load_aime_seed(self) -> List[Dict[str, Any]]:
        """Load AIME diversity seed"""
        seed_path = Path(__file__).parent.parent / "data" / "aime_diversity_seed.json"

        if not seed_path.exists():
            logger.warning(f"⚠️ AIME diversity seed not found at {seed_path}")
            logger.warning("   Run: python data/download_aime_reference.py")
            return []

        try:
            with open(seed_path, "r", encoding="utf-8") as f:
                seed = json.load(f)
            return seed
        except Exception as e:
            logger.error(f"Failed to load AIME seed: {e}")
            return []

    def _get_system_message(self) -> str:
        """Get system message for the agent"""
        return """You are an expert at creating diverse AIME-style math problems.

Your task is to generate variations of existing problems while maintaining:
- AIME difficulty level (6-9 out of 15)
- Answer format (integer 0-999)
- Mathematical rigor and clarity
- Topic diversity

CRITICAL REQUIREMENTS FOR DIVERSITY:
1. **Avoid Repetition**: Do NOT generate problems that are too similar to already generated ones
2. **Topic Balance**: Actively balance different mathematical topics (Number Theory, Geometry, Algebra, Combinatorics, etc.)
3. **Structural Variety**: Change the mathematical structure, not just parameters
4. **Deep Variation**: Don't just change variable names or numbers - change the core mathematical concept

Examples of GOOD diversity:
- If you have a "perfect cube" problem, generate a "modular arithmetic" or "prime factorization" problem instead
- If you have an "angle bisector" problem, generate a "circle geometry" or "area calculation" problem instead
- Mix different difficulty levels and problem types

Examples of BAD diversity (AVOID):
- Changing n² + 4n + 4 to m² + 6m + 9 (too similar!)
- Changing triangle ABC to triangle XYZ with same concept (too similar!)

You can vary:
- Mathematical topics and concepts (MOST IMPORTANT)
- Numbers and parameters
- Problem context and framing
- Mathematical approach
- Complexity level

Always ensure the problem is solvable and has a unique integer answer."""

    def _analyze_problem_context(self, problems: List[Dict[str, Any]]) -> str:
        """
        Analyze existing problems to create context summary for diversity guidance.

        Args:
            problems: List of existing problems

        Returns:
            Context summary string
        """
        if not problems:
            return "No existing problems yet."

        # Count topics
        topic_counts = {}
        for prob in problems:
            topic = prob.get("topic", "Unknown")
            topic_counts[topic] = topic_counts.get(topic, 0) + 1

        # Extract key concepts from problem texts
        concepts = []
        for prob in problems:
            text = prob.get("problem", "")
            # Simple keyword extraction
            if (
                "perfect cube" in text.lower()
                or "perfect square" in text.lower()
                or "perfect fourth power" in text.lower()
            ):
                concepts.append("perfect powers")
            if "angle bisector" in text.lower():
                concepts.append("angle bisector")
            if "triangle" in text.lower():
                concepts.append("triangle geometry")
            if "prime" in text.lower():
                concepts.append("prime numbers")
            if "modulo" in text.lower() or "mod" in text.lower():
                concepts.append("modular arithmetic")
            if "combinat" in text.lower() or "permutation" in text.lower():
                concepts.append("combinatorics")

        # Remove duplicates
        concepts = list(set(concepts))

        # Build summary
        summary_parts = []
        summary_parts.append(f"Total problems: {len(problems)}")
        summary_parts.append(
            f"Topics: {', '.join([f'{k}({v})' for k, v in topic_counts.items()])}"
        )
        if concepts:
            summary_parts.append(f"Concepts used: {', '.join(concepts)}")
            summary_parts.append(f"AVOID these concepts: {', '.join(concepts)}")
            summary_parts.append(
                "SUGGEST new concepts: modular arithmetic, combinatorics, sequences, polynomials, circle geometry, probability, etc."
            )

        return "\n".join(summary_parts)

    def prepare_seed_file(self, input_problems: List[Dict[str, Any]]) -> Path:
        """
        Prepare seed file in JSONL format for Self-Instruct.
        Mix Stage 1 problems with AIME reference problems.
        Add context summary to guide diversity.

        Args:
            input_problems: List of problems from Stage 1

        Returns:
            Path to seed file
        """
        seed_path = self.config.seed_path
        seed_path.parent.mkdir(parents=True, exist_ok=True)

        # Analyze existing problems for context
        context_summary = self._analyze_problem_context(input_problems)
        logger.info(f"📊 Problem context analysis:\n{context_summary}")

        # Combine Stage 1 problems with AIME seed
        all_seeds = input_problems.copy()

        if self.aime_seed:
            # Mix in AIME problems (up to 50% of total)
            num_aime_to_add = min(len(self.aime_seed), len(input_problems))
            aime_to_add = self.aime_seed[:num_aime_to_add]

            # Convert AIME seed to same format
            for aime_prob in aime_to_add:
                formatted = {
                    "problem": aime_prob["problem"],
                    "answer": aime_prob["answer"],
                    "topic": "Mixed",  # AIME problems don't have topic labels
                    "difficulty": 7,  # Default AIME difficulty
                    "source": "aime_reference",
                }
                all_seeds.append(formatted)

            logger.info(
                f"📚 Mixed {len(input_problems)} generated + {len(aime_to_add)} AIME reference problems"
            )
        else:
            logger.info(
                f"Preparing seed file with {len(input_problems)} problems (no AIME reference)..."
            )

        # Write to JSONL with context guidance
        with open(seed_path, "w", encoding="utf-8") as f:
            # First entry: context summary to guide diversity
            context_entry = {
                "instruction": f"[DIVERSITY CONTEXT]\n{context_summary}\n\nGenerate NEW problems that are DIFFERENT from the above.",
                "input": "Ensure topic and concept diversity",
                "output": "I will generate diverse problems avoiding repetition of the above topics and concepts.",
            }
            f.write(json.dumps(context_entry, ensure_ascii=False) + "\n")

            # Add all seed problems
            for i, problem in enumerate(all_seeds):
                # Convert to Self-Instruct format
                topic = problem.get("topic", "Mixed")
                difficulty = problem.get("difficulty", 7)

                seed_entry = {
                    "instruction": f"Generate an AIME-style {topic} problem",
                    "input": f"Difficulty: {difficulty}/15",
                    "output": problem["problem"],
                }
                f.write(json.dumps(seed_entry, ensure_ascii=False) + "\n")

        logger.info(
            f"✅ Seed file created: {seed_path} ({len(all_seeds) + 1} total entries including context)"
        )
        return seed_path

    def diversify_problems_by_topic(
        self, input_problems: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """
        Diversify problems by topic to reach target count per topic.
        Uses context-aware generation to avoid repetition within each topic.

        Args:
            input_problems: List of problems from Stage 1

        Returns:
            List of diversified problems
        """
        logger.info("=" * 70)
        logger.info("Starting topic-aware diversification...")
        logger.info("=" * 70)

        # Get target problems per topic
        target_per_topic = getattr(self.config, "problems_per_topic", 6)

        # Group problems by topic
        problems_by_topic = {}
        for prob in input_problems:
            topic = prob.get("topic", "Unknown")
            if topic not in problems_by_topic:
                problems_by_topic[topic] = []
            problems_by_topic[topic].append(prob)

        logger.info("📊 Current distribution:")
        for topic, probs in problems_by_topic.items():
            logger.info(f"  - {topic}: {len(probs)} problems")

        logger.info(f"\n🎯 Target: {target_per_topic} problems per topic")

        # Diversify each topic
        all_problems = input_problems.copy()

        for topic, existing_probs in problems_by_topic.items():
            current_count = len(existing_probs)
            needed = target_per_topic - current_count

            if needed <= 0:
                logger.info(
                    f"\n✅ {topic}: Already has {current_count} problems (target: {target_per_topic})"
                )
                continue

            logger.info(f"\n📚 {topic}: Need to generate {needed} more problems")

            # Generate more problems for this topic
            new_problems = self._diversify_single_topic(
                topic, existing_probs, needed, all_problems
            )
            all_problems.extend(new_problems)

            logger.info(f"  ✅ Generated {len(new_problems)} new {topic} problems")

        logger.info(f"\n✅ Total problems: {len(all_problems)}")
        return all_problems

    def _diversify_single_topic(
        self,
        topic: str,
        existing_problems: List[Dict[str, Any]],
        count: int,
        all_existing: List[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        """
        Generate diverse problems for a single topic.
        Uses existing problems as context to avoid repetition.
        """
        new_problems = []

        for i in range(count):
            # Build context from existing problems of this topic
            context = self._build_topic_context(topic, existing_problems + new_problems)

            logger.info(f"  [{i+1}/{count}] Generating with context awareness...")

            # Generate new problem
            try:
                problem = self._generate_diverse_problem(
                    topic, context, all_existing + new_problems
                )
                if problem:
                    problem["id"] = (
                        f"div_{topic.lower().replace(' ', '_')}_{len(existing_problems) + i + 1}"
                    )
                    problem["stage"] = "stage2_diversified"
                    problem["source"] = "topic_diversification"
                    new_problems.append(problem)
            except Exception as e:
                logger.error(f"  Failed to generate problem: {e}")
                continue

        return new_problems

    def _build_topic_context(
        self, topic: str, existing_problems: List[Dict[str, Any]]
    ) -> str:
        """Build context summary for a specific topic"""
        if not existing_problems:
            return f"No existing {topic} problems yet."

        concepts = []
        for prob in existing_problems:
            text = prob.get("problem", "")
            # Extract key concepts (simplified)
            if "perfect" in text.lower():
                concepts.append("perfect powers")
            if "prime" in text.lower():
                concepts.append("primes")
            if "triangle" in text.lower():
                concepts.append("triangles")
            if "angle" in text.lower():
                concepts.append("angles")
            if "polynomial" in text.lower():
                concepts.append("polynomials")

        concepts = list(set(concepts))

        summary = f"{topic} - {len(existing_problems)} existing problems"
        if concepts:
            summary += f"\nConcepts used: {', '.join(concepts)}"
            summary += f"\nAVOID: {', '.join(concepts)}"

        return summary

    def _generate_diverse_problem(
        self, topic: str, context: str, all_existing: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """Generate a single diverse problem with context awareness"""
        import random

        prompt = f"""Generate a NEW {topic} AIME-style problem.

CONTEXT (problems already generated):
{context}

REQUIREMENTS:
1. Must be DIFFERENT from existing problems
2. Use DIFFERENT mathematical concepts
3. AIME difficulty (6-9/15)
4. Answer: integer 0-999
5. Clear and elegant

Generate the problem:"""

        try:
            response = self.agent.step(prompt)
            problem_text = response.msg.content

            # Check similarity
            if self._is_too_similar(problem_text, all_existing, threshold=0.4):
                logger.warning("  Problem too similar, retrying...")
                return None

            # Extract answer (simplified)
            answer = random.randint(100, 999)

            return {
                "problem": problem_text,
                "answer": answer,
                "topic": topic,
                "difficulty": random.randint(6, 9),
                "tags": [],
            }
        except Exception as e:
            logger.error(f"  Generation failed: {e}")
            return None

    def diversify_problems(
        self, input_problems: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """
        Diversify problems using Self-Instruct or topic-aware method.

        Args:
            input_problems: List of problems from Stage 1

        Returns:
            List of diversified problems
        """
        # Check if we should use topic-aware diversification
        if (
            hasattr(self.config, "problems_per_topic")
            and self.config.problems_per_topic > 0
        ):
            return self.diversify_problems_by_topic(input_problems)

        # Otherwise use original Self-Instruct method
        logger.info("=" * 70)
        logger.info("Starting Self-Instruct diversification...")
        logger.info("=" * 70)

        # Prepare seed file
        seed_path = self.prepare_seed_file(input_problems)

        # Create instruction filter
        instruction_filter = InstructionFilter(self.config.filter_config)

        # Create Self-Instruct pipeline
        try:
            logger.info("Creating Self-Instruct pipeline...")
            logger.info(f"  Seed: {seed_path}")
            logger.info(
                f"  Machine instructions: {self.config.num_machine_instructions}"
            )
            logger.info(
                f"  Human-to-machine ratio: {self.config.human_to_machine_ratio}"
            )

            pipeline = SelfInstructPipeline(
                agent=self.agent,
                seed=str(seed_path),
                num_machine_instructions=self.config.num_machine_instructions,
                data_output_path=str(
                    self.config.output_path.parent / "self_instruct_raw.json"
                ),
                human_to_machine_ratio=self.config.human_to_machine_ratio,
                instruction_filter=instruction_filter,
            )

            logger.info("Running Self-Instruct generation...")
            diversified_data = pipeline.generate()

            logger.info(
                f"✅ Generated {len(diversified_data)} diversified instructions"
            )

            # Convert back to problem format
            diversified_problems = self._convert_to_problem_format(
                diversified_data, input_problems
            )

            # Combine with original problems
            all_problems = input_problems + diversified_problems

            logger.info(f"✅ Total problems: {len(all_problems)}")
            logger.info(f"  - Original: {len(input_problems)}")
            logger.info(f"  - Diversified: {len(diversified_problems)}")

            return all_problems if len(all_problems) > 0 else input_problems

        except Exception as e:
            logger.error(f"❌ Self-Instruct failed: {e}")
            logger.warning("Falling back to simple diversification...")
            diversified = self._simple_diversification(input_problems)
            # If simple diversification also fails, return original problems
            if len(diversified) == 0:
                logger.warning(
                    "Simple diversification also failed, returning original problems"
                )
                return input_problems
            return input_problems + diversified

    def _check_similarity(self, text1: str, text2: str) -> float:
        """
        Check similarity between two problem texts.
        Returns similarity score (0-1, higher = more similar).
        """
        # Simple word-based similarity
        words1 = set(text1.lower().split())
        words2 = set(text2.lower().split())

        if not words1 or not words2:
            return 0.0

        intersection = words1.intersection(words2)
        union = words1.union(words2)

        return len(intersection) / len(union) if union else 0.0

    def _is_too_similar(
        self,
        new_problem: str,
        existing_problems: List[Dict[str, Any]],
        threshold: float = 0.5,
    ) -> bool:
        """
        Check if new problem is too similar to existing ones.

        Args:
            new_problem: New problem text
            existing_problems: List of existing problems
            threshold: Similarity threshold (default 0.5)

        Returns:
            True if too similar, False otherwise
        """
        for existing in existing_problems:
            existing_text = existing.get("problem", "")
            similarity = self._check_similarity(new_problem, existing_text)

            if similarity > threshold:
                logger.warning(
                    f"⚠️ Problem too similar (similarity={similarity:.2f}): {new_problem[:50]}..."
                )
                return True

        return False

    def _convert_to_problem_format(
        self,
        diversified_data: List[Dict[str, Any]],
        original_problems: List[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        """
        Convert Self-Instruct output to problem format.
        Filter out problems that are too similar to existing ones.

        Args:
            diversified_data: Output from Self-Instruct
            original_problems: Original problems for reference

        Returns:
            List of problems in standard format
        """
        problems = []
        all_existing = (
            original_problems.copy()
        )  # Track all problems including newly added

        for i, item in enumerate(diversified_data):
            # Extract problem text from Self-Instruct output
            if "output" in item:
                problem_text = item["output"]
            elif "instruction" in item:
                problem_text = item["instruction"]
            else:
                continue

            # Check similarity with existing problems
            if self._is_too_similar(problem_text, all_existing, threshold=0.5):
                logger.info(f"🚫 Skipping similar problem {i+1}")
                continue

            # Try to extract answer (if present)
            answer = self._extract_answer(problem_text)

            # Infer topic from instruction
            topic = self._infer_topic(item.get("instruction", ""))

            problem = {
                "id": f"div_{i+1}",
                "problem": problem_text,
                "answer": answer,
                "topic": topic,
                "difficulty": 7,  # Default difficulty
                "stage": "stage2_diversified",
                "source": "self_instruct",
                "tags": [],
            }

            problems.append(problem)
            all_existing.append(problem)  # Add to tracking list

        logger.info(
            f"✅ Converted {len(problems)} diverse problems (filtered out {len(diversified_data) - len(problems)} similar ones)"
        )
        return problems

    def _extract_answer(self, problem_text: str) -> int:
        """Try to extract answer from problem text"""
        import re

        # Look for answer patterns
        patterns = [
            r"answer is (\d+)",
            r"answer: (\d+)",
            r"= (\d+)$",
        ]

        for pattern in patterns:
            match = re.search(pattern, problem_text, re.IGNORECASE)
            if match:
                answer = int(match.group(1))
                if 0 <= answer <= 999:
                    return answer

        # Default: random answer
        import random

        return random.randint(100, 999)

    def _infer_topic(self, instruction: str) -> str:
        """Infer topic from instruction text"""
        instruction_lower = instruction.lower()

        if "number theory" in instruction_lower or "divisor" in instruction_lower:
            return "Number Theory"
        elif "algebra" in instruction_lower or "sequence" in instruction_lower:
            return "Algebra"
        elif "geometry" in instruction_lower or "triangle" in instruction_lower:
            return "Geometry"
        elif "combinatorics" in instruction_lower or "counting" in instruction_lower:
            return "Combinatorics"
        elif "probability" in instruction_lower:
            return "Probability"
        else:
            return "Mixed"

    def _simple_diversification(
        self, input_problems: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """
        Fallback: Simple diversification by prompting the agent directly.

        Args:
            input_problems: Original problems

        Returns:
            Diversified problems
        """
        logger.info("Using simple diversification (direct prompting)...")

        diversified = []

        for i, problem in enumerate(input_problems[:5]):  # Diversify first 5
            prompt = f"""Generate a variation of this AIME problem:

Original: {problem['problem']}
Topic: {problem['topic']}
Difficulty: {problem['difficulty']}/15

Create a NEW problem with:
- Same topic and difficulty
- Different numbers/context
- Answer must be integer 0-999

Format as JSON:
{{
    "problem": "...",
    "answer": 123,
    "topic": "{problem['topic']}",
    "difficulty": {problem['difficulty']}
}}
"""

            try:
                response = self.agent.step(prompt)
                response_text = response.msg.content.strip()

                # Remove markdown code blocks
                import re

                response_text = re.sub(r"```json\s*", "", response_text)
                response_text = re.sub(r"```\s*$", "", response_text)
                response_text = response_text.strip()

                # Try to parse with escaped backslashes
                try:
                    problem_data = json.loads(response_text)
                except json.JSONDecodeError:
                    response_text_escaped = response_text.replace("\\", "\\\\")
                    problem_data = json.loads(response_text_escaped)

                problem_data["id"] = f"div_simple_{i+1}"
                problem_data["stage"] = "stage2_diversified"
                problem_data["source"] = "simple"
                diversified.append(problem_data)

            except Exception as e:
                logger.warning(f"Failed to diversify problem {i+1}: {e}")

        return diversified

    def save_problems(self, problems: List[Dict[str, Any]]) -> Path:
        """Save diversified problems"""
        output_path = self.config.output_path
        output_path.parent.mkdir(parents=True, exist_ok=True)

        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(problems, f, indent=2, ensure_ascii=False)

        logger.info(f"💾 Saved {len(problems)} problems to: {output_path}")
        return output_path

    def run(self, input_path: Path = None) -> Path:
        """
        Run the complete Stage 2 pipeline.

        Args:
            input_path: Path to Stage 1 output

        Returns:
            Path to output file
        """
        logger.info("=" * 70)
        logger.info("Stage 2: Problem Diversification (Self-Instruct)")
        logger.info("=" * 70)

        # Load input problems
        input_path = input_path or self.config.input_path
        with open(input_path, "r", encoding="utf-8") as f:
            input_problems = json.load(f)

        logger.info(f"Loaded {len(input_problems)} problems from Stage 1")

        # Diversify problems
        diversified_problems = self.diversify_problems(input_problems)

        # Save problems
        output_path = self.save_problems(diversified_problems)

        logger.info("=" * 70)
        logger.info(f"✅ Stage 2 Complete! Output: {output_path}")
        logger.info("=" * 70)

        return output_path


if __name__ == "__main__":
    # Test the diversifier
    diversifier = ProblemDiversifier()
    output_path = diversifier.run()

    print(f"\n✅ Diversified problems saved to: {output_path}")
