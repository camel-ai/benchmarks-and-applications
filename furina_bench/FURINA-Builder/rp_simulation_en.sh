#!/bin/bash

python rp_simulation.py \
  --input_character_profile "./configs/charactor_config_en.json" \
  --output_file "./results/en_builder_eval.json" \
  --script_dir_selection "en" \
  --min_n 10 \
  --dimension './configs/criteria_config.yaml' \
  --test_ratio 0.3 \
  --config "./configs/model_config.json" \
  --max_turns 20
