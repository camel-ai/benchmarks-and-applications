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
Quick Start Script for AIME Data Synthesis
===========================================

Interactive script to run the complete AIME problem generation workflow.
"""

import os
import sys
from pathlib import Path


def print_banner():
    """Print welcome banner"""
    print("\n" + "=" * 70)
    print("AIME Data Synthesis - Quick Start")
    print("=" * 70)
    print("\nGenerate AIME-style mathematical problems using CAMEL framework")
    print("=" * 70 + "\n")


def check_environment():
    """Check if environment is properly configured"""
    print("🔍 Checking Environment...\n")

    # Check API key
    from dotenv import load_dotenv

    load_dotenv()

    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        print("❌ OPENAI_API_KEY not found!")
        print("\n📝 Please set your API key:")
        print("   1. Copy .env.example to .env")
        print("   2. Edit .env and add your OpenAI API key")
        print("   3. Run this script again\n")
        return False

    print(f"✅ API Key found: {api_key[:10]}...")

    # Check data files
    data_dir = Path(__file__).parent / "data"
    required_files = [
        "aime_few_shot_examples.json",
        "aime_2024.json",
        "aime_2025.json",
    ]

    missing_files = []
    for file in required_files:
        file_path = data_dir / file
        if file_path.exists():
            print(f"✅ Found: {file}")
        else:
            print(f"⚠️  Missing: {file}")
            missing_files.append(file)

    if missing_files:
        print(f"\n⚠️  Warning: {len(missing_files)} data file(s) missing")
        print("   The pipeline will still work but may have reduced quality")

    print("\n✅ Environment check passed!\n")
    return True


def run_quick_demo():
    """Run a quick demo with 5 problems"""
    print("\n" + "=" * 70)
    print("🚀 Quick Demo: Generate 5 AIME Problems")
    print("=" * 70)
    print("\nThis will:")
    print("  • Generate 5 AIME-style problems (Stage 1-4)")
    print("  • Evaluate quality with LLM Judge")
    print("\n⏱️  Estimated time: 10-15 minutes")
    print("💰 Estimated cost: ~$2-3 (OpenAI API)")
    print("=" * 70)

    response = input("\n▶️  Continue? (y/n): ").strip().lower()
    if response != "y":
        print("❌ Cancelled.\n")
        return

    # Stage 1-4: Generate problems
    print("\n" + "=" * 70)
    print("📝 Step 1/2: Generating Problems (Stage 1-4)")
    print("=" * 70)
    os.system("python run_full_pipeline.py --num_problems 5")

    # Evaluate quality
    print("\n" + "=" * 70)
    print("📊 Step 2/2: Evaluating Quality (LLM Judge)")
    print("=" * 70)
    output_file = Path("output/stage4_improved/improved_problems.json")
    if output_file.exists():
        os.system(f"python evaluation/llm_judge.py --input {output_file}")
    else:
        print("⚠️  Output file not found, skipping evaluation")

    print("\n" + "=" * 70)
    print("✅ Quick Demo Complete!")
    print("=" * 70)
    print("\n📁 Generated files:")
    print("   • output/stage4_improved/improved_problems.json")
    print("   • evaluation/llm_judge_results.json")
    print("\n📖 Next steps:")
    print("   1. Review generated problems in output/")
    print("   2. Run full evaluation: python evaluate_pass_at_k.py")
    print("   3. Generate charts: python analyze_four_models_fixed.py\n")


def run_full_workflow():
    """Run the complete workflow with 30 problems"""
    print("\n" + "=" * 70)
    print("🚀 Full Workflow: Generate 30 AIME Problems")
    print("=" * 70)
    print("\nThis will:")
    print("  • Generate 30 AIME-style problems (Stage 1-4)")
    print("  • Evaluate quality with LLM Judge")
    print("  • Test with GPT-4o (Pass@10)")
    print("  • Generate comparison charts")
    print("\n⏱️  Estimated time: 2-3 hours")
    print("💰 Estimated cost: ~$20-30 (OpenAI API)")
    print("=" * 70)

    response = input("\n▶️  Continue? (y/n): ").strip().lower()
    if response != "y":
        print("❌ Cancelled.\n")
        return

    # Stage 1-4: Generate problems
    print("\n" + "=" * 70)
    print("📝 Step 1/4: Generating Problems (Stage 1-4)")
    print("=" * 70)
    os.system("python run_full_pipeline.py --num_problems 30")

    # Evaluate quality
    print("\n" + "=" * 70)
    print("📊 Step 2/4: Evaluating Quality (LLM Judge)")
    print("=" * 70)
    output_file = Path("output/stage4_improved/improved_problems.json")
    if output_file.exists():
        os.system(f"python evaluation/llm_judge.py --input {output_file}")

    # Pass@k evaluation
    print("\n" + "=" * 70)
    print("🧪 Step 3/4: Testing Model Performance (Pass@10)")
    print("=" * 70)
    os.system("python evaluate_pass_at_k.py --model gpt-4o --samples 10")

    # Generate charts
    print("\n" + "=" * 70)
    print("📈 Step 4/4: Generating Comparison Charts")
    print("=" * 70)
    os.system("python analyze_four_models_fixed.py")

    print("\n" + "=" * 70)
    print("✅ Full Workflow Complete!")
    print("=" * 70)
    print("\n📁 Generated files:")
    print("   • output/stage4_improved/improved_problems.json")
    print("   • evaluation/llm_judge_results.json")
    print("   • GPT-4o_pass_at_k_results.json")
    print("   • imgs/dataGeneration/four_models_pass_at_k.pdf\n")


def main():
    """Main entry point"""
    print_banner()

    # Check environment
    if not check_environment():
        sys.exit(1)

    # Show menu
    print("=" * 70)
    print("Select an option:")
    print("=" * 70)
    print("  1. 🚀 Quick Demo (5 problems, ~15 min, ~$2-3)")
    print("  2. 🎯 Full Workflow (30 problems, ~2-3 hours, ~$20-30)")
    print("  3. 📖 View README")
    print("  4. ❌ Exit")
    print("=" * 70)

    choice = input("\n▶️  Your choice (1/2/3/4): ").strip()

    if choice == "1":
        run_quick_demo()
    elif choice == "2":
        run_full_workflow()
    elif choice == "3":
        readme_path = Path(__file__).parent / "README.md"
        if readme_path.exists():
            print("\n" + "=" * 70)
            print("📖 README.md")
            print("=" * 70 + "\n")
            with open(readme_path, "r", encoding="utf-8") as f:
                print(f.read())
        else:
            print("\n❌ README.md not found\n")
    elif choice == "4":
        print("\n👋 Goodbye!\n")
    else:
        print("\n❌ Invalid choice. Please run again.\n")


if __name__ == "__main__":
    main()
