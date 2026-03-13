#!/bin/bash

# names from the models.yaml file
test_model="gpt-4o-mini"
judge_model="gpt-4o"

# main evaluation code
python rp_evaluation.py \
    --config ./configs/models.yaml \
    --test_model ${test_model} \
    --judge_model ${judge_model} \
    --dataset ./datasets/furinabench_zh.json \
    --output ./results/${test_model}-zh.json \
    --summary ./results/summary-zh.json \
    --concurrency 1
