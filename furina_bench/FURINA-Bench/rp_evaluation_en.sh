#!/bin/bash

# names from the models.yaml file
test_model="gpt-4o-mini"
judge_model="gpt-4o"

# main evaluation code
python rp_evaluation.py \
    --config ./configs/models.yaml \
  --test_model ${test_model} \
    --judge_model ${judge_model} \
    --dataset ./datasets/furinabench_en.json \
    --output ./results/${test_model}-en.json \
    --summary ./results/summary-en.json \
    --concurrency 1
