#!/bin/bash
# Script to run CAMEL vs FastChat judge comparison across multiple models

# Default settings
JUDGE_MODEL="ollama/gpt-oss:120b"
MODE="single"
NUM_SAMPLES=20  # Set to smaller number for quick testing

# Models to evaluate (from available MT-Bench model answers)
MODELS=(
    "vicuna-7b-v1.3"
    "vicuna-13b-v1.3"
    "gpt-3.5-turbo"
    "alpaca-13b"
    "claude-v1"
)

echo "================================================"
echo "CAMEL vs FastChat Judge Benchmark"
echo "================================================"
echo "Judge Model: $JUDGE_MODEL"
echo "Mode: $MODE"
echo "Samples per model: $NUM_SAMPLES"
echo "================================================"
echo ""

# Run comparison for each model
for MODEL in "${MODELS[@]}"; do
    echo "Evaluating model: $MODEL"
    echo "----------------------------------------"

    python compare_judges.py \
        --judge-model "$JUDGE_MODEL" \
        --model-id "$MODEL" \
        --mode "$MODE" \
        --num-samples "$NUM_SAMPLES" \
        --output-dir "data/mt_bench/comparison_results"

    if [ $? -eq 0 ]; then
        echo "✓ Completed: $MODEL"
    else
        echo "✗ Failed: $MODEL"
    fi
    echo ""
done

echo "================================================"
echo "Benchmark complete!"
echo "Results saved in: data/mt_bench/comparison_results/"
echo "================================================"
