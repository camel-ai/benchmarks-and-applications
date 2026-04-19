# Genetic Perturbation Analysis

PerturbAgent is an agentic system using CAMEL-AI for analyzing single-cell or pseudobulk CRISPR perturbation experiments.
It integrates large language models, biological data analysis and pretrained perturbation models to assist with automated analysis, prediction, and interpretation of genetic perturbation effects, informing automated scientific discovery. The agent unites planning, tool execution, coding, and report generation into a single end-to-end workflow.

The system supports adding optional pretrained perturbation prediction models. If the pretrained model checkpoints were not added, you could use agents to analyse the datasets without requiring pretrained models; otherwise, it would be able to run both analysis and prediction pipelines.

## Overview

PerturbAgent enables automated reasoning and analysis of genetic perturbation experiments.

The workflow typically consists of the following components:

1. Data Loading

e.g. Perturb-seq data (K562 / RPE1), scRNAseq data, etc.

2. Analysis or Perturbation Prediction

Analysis: Call relevant software or tools, write and execute code to perform biomedical analysis, generate relevant intermediate data or visualisations.

Prediction: Infer within-cell-line or cross-cell-line predictions, or evaluate the model.

3. Reporting

Generate structured report for downstream biological interpretation.

## Installation

Since the full repository may be large, you can clone only this application using sparse checkout.

```{Bash}
git clone --filter=blob:none --no-checkout https://github.com/your-repo/benchmarks_and_applications.git
cd benchmarks_and_applications

git sparse-checkout init --cone
git sparse-checkout set applications/genetic_perturbation_analysis
git checkout main
```

```{Bash}
cd genetic_perturbation_analysis
```

### Prerequisites
- Specifies in `pyproject.toml`
- Python 3.12+
- GPU recommended for model inference
- `uv` package manager (recommended if need STATE model) or `pip`

### Install dependencies

Using uv:
```{Bash}
uv pip install -e .
```
or using pip:
```{Bash}
pip install -e .
```

## Sample Datasets

PerturbAgent provides sample Perturb-seq datasets, specifically K562 and RPE1 cell lines (Replogle et al., 2022).

To run the example, you must download them manually due to size.

### Replogle K562 Dataset

Available from [figshare](https://plus.figshare.com/ndownloader/files/35773075).

### Replogle RPE1 Dataset

Available from [figshare](https://plus.figshare.com/ndownloader/files/35775554).


## Optional Sample Models

PerturbAgent supports optional pretrained perturbation models. The project repository provide codes to invoke HistPert model and STATE model as the examples of within-cell-line and cross-cell-line predictions. To test either context, you will need to clone their repository, pretrain and save the model.

### HistPert

HistPert (Ramakrishnan et al., 2025) provides a way to predict gene expression distributions rather than only mean expression levels, and enables generalisation to unseen perturbations through LLM-informed embeddings.

Repository:

[https://github.com/Kalyan0821/LLMHistPert.git](https://github.com/Kalyan0821/LLMHistPert.git)


### STATE

STATE (A. K. Adduri et al., 2025) model repository:

[https://github.com/ArcInstitute/state.git](https://github.com/ArcInstitute/state.git)


## Usage

The agent requires two inputs: a configuration file and a user query.

The agent will load the configuration, register available tools and resources, and execute the query.

### 1. Prepare a Configuration File

Create a JSON configuration file specifying the available data or model checkpoint paths, software, tools and their descriptions.

The config file example:

```json
{
  "data": {
    "path/to/data": "XYZ cell line adata path",
    "path/to/model/checkpoint": "ABC model trained on XYZ cell line"
    // ...
  },
  "software": {
    "scanpy": "Single-cell analysis in Python"
    // ...
  },
  "tools": {
    "ABC_model_infer": {
      "path": "tools.ABC_model_tools:ABC_model_infer",
      "enabled": true
    }
    // ...
  }
}
```

The paths to the data or model checkpoints should be in the format of `module_path:function_name`.

Example:

`tools.predict_HistPert:get_pred_mean_dict`

which corresponds to:

`from tools.predict_HistPert import get_pred_mean_dict`

### 2. Prepare an OPENAI API key in .env

See .env.example

### 3. Specify the Query and Run the Agent

Execute the agent using the command line.

For example, using `config_example.json` as example configuration file, and execute the following:

```{Bash}
python perturbagent.py \
  --config config.json \
  --query "Analyse the relationship between the number of differentially expressed genes (DEGs) for a genetic perturbation in K562 cells at day 8 versus day 6 post-transduction. DEGs were determined using a two-sample Anderson-Darling test comparing against non-targeting guides (show number of common genetic perturbations and Spearman’s rho)."
```


## Citation

If you use PerturbAgent in your research, please cite:
```
@inproceedings{pei2026perturbagent,
title={PerturbAgent: An Agentic {AI} system for Analysis and Prediction of Genetic Perturbations},
author={Kanglu Pei and Sisi Qu and Philip Torr and Jonathan G. Hedley and Christian Schroeder de Witt},
booktitle={Second Workshop on XAI4Science: From Understanding Model Behavior to Discovering New Scientific Knowledge},
year={2025},
url={https://openreview.net/forum?id=FfHATDCkCQ}
}
```

## Contact
For any question about the project, feel free to contact via email at christinepei579 at gmail dot com
