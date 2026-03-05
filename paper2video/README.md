# Paper2Video Benchmark

This is the benchmark implementation of **Paper2Video** in the CAMEL framework.  The benchmark evaluates the capability of multi-agent systems to **automatically generate academic presentation videos from scientific papers**. Paper2Video studies the problem of converting **scientific papers into presentation videos**, including slides, narration, subtitles, cursor grounding, and talking-head presenters.

---

## Overview

### 1. Automatic Presentation Generation

PaperTalker generates a complete presentation video from a paper, including:

- Slide generation
- Speech synthesis
- Subtitles
- Cursor grounding
- Talking-head video rendering

### 2. Presentation Video Evaluation

Paper2Video introduces a benchmark to evaluate presentation quality using specialized metrics designed for scientific communication.

---

# Installation

Prepare the environment:

```bash
cd src
git clone https://github.com/camel-ai/benchmarks_and_applications.git
cd paper2video

conda create -n p2v python=3.10
conda activate p2v

pip install -r requirements.txt
conda install -c conda-forge tectonic
```

(Optional) If you want **talking-head generation**, install Hallo2:

```bash
git clone https://github.com/fudan-generative-vision/hallo2.git

cd hallo2

conda create -n hallo python=3.10
conda activate hallo

pip install -r requirements.txt
```

---

# Usage

## Configure LLM APIs

Export your API credentials:

```bash
export GEMINI_API_KEY="your_gemini_key_here"
export OPENAI_API_KEY="your_openai_key_here"
```

Recommended models:

- GPT-4.1
- Gemini-2.5-Pro

---

## Fast Generation (Without Talking Head)

```bash
python pipeline_light.py \
    --model_name_t gpt-4.1 \
    --model_name_v gpt-4.1 \
    --result_dir /path/to/output \
    --paper_latex_root /path/to/latex_proj \
    --ref_img /path/to/ref_img.png \
    --ref_audio /path/to/ref_audio.wav \
    --gpu_list [0,1,2,3,4,5,6,7]
```

---

## Full Generation (With Talking Head)

```bash
python pipeline.py \
    --model_name_t gpt-4.1 \
    --model_name_v gpt-4.1 \
    --model_name_talking hallo2 \
    --result_dir /path/to/output \
    --paper_latex_root /path/to/latex_proj \
    --ref_img /path/to/ref_img.png \
    --ref_audio /path/to/ref_audio.wav \
    --talking_head_env /path/to/hallo2_env \
    --gpu_list [0,1,2,3,4,5,6,7]
```

# Evaluation

Paper2Video benchmark evaluates generated presentation videos using metrics designed for **academic communication**.

Metrics include:

- **Meta Similarity**
- **PresentArena**
- **PresentQuiz**
- **IP Memory**

Prepare evaluation environment:

```bash
cd src/evaluation

conda create -n p2v_e python=3.10
conda activate p2v_e

pip install -r requirements.txt
```

Example:

```bash
python MetaSim_audio.py --r result_dir --g gt_dir --s save_dir
python MetaSim_content.py --r result_dir --g gt_dir --s save_dir
```

---

# Dataset

The Paper2Video benchmark dataset is available at: https://huggingface.co/datasets/ZaynZhu/Paper2Video

---

# Citation

If you find this work useful, please cite:

```bibtex
@misc{paper2video,
      title={Paper2Video: Automatic Video Generation from Scientific Papers},
      author={Zeyu Zhu and Kevin Qinghong Lin and Mike Zheng Shou},
      year={2025},
      eprint={2510.05096},
      archivePrefix={arXiv},
      primaryClass={cs.CV}
}
```

---

# Acknowledgements

We thank the following projects for their open-source contributions:

- CAMEL
- Hallo2
- Paper2Poster
