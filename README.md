<p align="center">
  <img src="./figures/TraceDet.png" width="800">
</p>

<p align="center">
  <em>
  Figure 1: Overview of TraceDet. The framework detects hallucinations
  in D-LLMs via generation traces and entropy-based analysis or Risk-based analysis.
  </em>
</p>


# TraceDet_risk: Tracing Hallucination Detection in Large Language Models

This repository contains the implementation of **TraceDet** and **TraceDet with risk calculation (inplace of entropy)**, a comprehensive framework for detecting and analyzing hallucinations in diffusion Large Language Models (D-LLMs) through generation trace and entropy-based analysis.

we have two mode of Tracedet :
1. entropy ( default Tracedet)
2. risk    (Tracedet with risk calculation)


## Project Overview

TraceDet focuses on:
- **Evaluating factuality** on benchmarks like TriviaQA, hotpotQA and CommensenseQA
- **Training classifiers** to predict hallucination probability at different stages
- **Detecting hallucinations** in LLM generation through hidden state analysis

---

## Directory Structure

```
.
├── DLM_generate
│   ├── data_generator.py
│   ├── data_loader.py
│   ├── dream_entropy.py
│   ├── generate_interoutput.py
│   ├── generate.py
│   ├── generate_risk_interoutput.py
│   ├── metric_qwen.py
│   ├── metric_qwen_risk.py
│   ├── process_data
│   │   ├── eval
│   │   │   ├── triviaqa_test_resultlist.json
│   │   │   ├── triviaqa_train_resultlist.json
│   │   │   └── triviaqa_val_resultlist.json
│   │   ├── triviaqa_Instruct_128_entropy
│   │   │   ├── split=1.pt
│   │   │   ├── triviaqa_ent_labellist_split.pt
│   │   │   ├── triviaqa_test_labellist.pt
│   │   │   ├── triviaqa_test.pt
│   │   │   ├── triviaqa_test_resultlist.json
│   │   │   ├── triviaqa_train_labellist.pt
│   │   │   ├── triviaqa_train.pt
│   │   │   ├── triviaqa_train_resultlist.json
│   │   │   ├── triviaqa_val_labellist.pt
│   │   │   ├── triviaqa_val.pt
│   │   │   └── triviaqa_val_resultlist.json
│   │   └── triviaqa_Instruct_128_risk
│   ├── pt_data_generator_bertscore.py
│   ├── pt_data_generator_with_answer.py
│   └── __pycache__
│       ├── data_loader.cpython-310.pyc
│       ├── generate_interoutput.cpython-310.pyc
│       ├── generate_interoutput.cpython-39.pyc
│       └── generate_risk_interoutput.cpython-310.pyc
├── download_dataset.sh
├── figures
│   └── TraceDet.png
├── files_to_update_path.txt
├── LICENSE
├── logs
│   ├── full_pipeline_output.log
│   ├── proxy.log
│   ├── qwen_eval.log
│   ├── triviaqa_test_ent.log
│   ├── triviaqa_train_ent.log
│   └── triviaqa_val_ent.log
├── logs_risk
│   ├── full_pipeline.log
│   ├── proxy.log
│   ├── qwen_eval.log
│   ├── run_data_risk.log
│   ├── triviaqa_test_risk_ent.log
│   ├── triviaqa_train_risk_ent.log
│   └── triviaqa_val_risk_ent.log
├── main_pipeline_risk.sh
├── main_pipeline.sh
├── make_split.py
├── make_split_risk.py
├── model_cache
│   ├── llada_model_Instruct
│   │   └── models--GSAI-ML--LLaDA-8B-Instruct
│   │       ├── blobs
│   │       ├── refs
│   │       └── snapshots
│   └── qwen_8B
│       └── models--Qwen--Qwen3-8B
│           ├── blobs
│           ├── refs
│           └── snapshots
├── models
│   ├── bc_model4.py
│   ├── encoders
│   │   ├── positional_enc.py
│   │   ├── __pycache__
│   │   │   ├── positional_enc.cpython-310.pyc
│   │   │   ├── simple.cpython-310.pyc
│   │   │   └── transformer_simple.cpython-310.pyc
│   │   ├── simple.py
│   │   └── transformer_simple.py
│   ├── __init__.py
│   ├── layers.py
│   ├── mlp.py
│   ├── __pycache__
│   │   ├── __init__.cpython-310.pyc
│   │   ├── layers.cpython-310.pyc
│   │   ├── mlp.cpython-310.pyc
│   │   ├── run_model_utils.cpython-310.pyc
│   │   └── TimeHalu.cpython-310.pyc
│   ├── run_model_utils.py
│   ├── Scomb_transformer_split=1.pt
│   └── TimeHalu.py
├── my_requirements.sh
├── qwen_eval_risk.sh
├── qwen_eval.sh
├── README.md
├── run_data_risk.sh
├── run_data.sh
├── ShenxuC
│   └── LLaDa-hallu
│       └── datasets
│           └── TriviaQA
├── step_entropy_ave.py
├── tracedet_working_env.yml
├── trainers
│   ├── __init__.py
│   ├── train_TimeHalu.py
│   └── train_transformer.py
├── train_lstm_baseline.py
├── train_main_interprete.py
├── train_main.py
├── train_main_risk.py
├── train_transformer_baseline.py
├── train_tuning.py
├── triviaqa_test_resultlist_mask.json
├── tuning.sh
├── utils
│   ├── attention.py
│   ├── cl.py
│   ├── concepts.py
│   ├── constants.py
│   ├── data
│   │   ├── datasets.py
│   │   ├── __init__.py
│   │   ├── preprocess.py
│   │   ├── __pycache__
│   │   │   ├── __init__.cpython-310.pyc
│   │   │   ├── preprocess.cpython-310.pyc
│   │   │   ├── synth.cpython-310.pyc
│   │   │   └── utils_phy12.cpython-310.pyc
│   │   ├── synth.py
│   │   └── utils_phy12.py
│   ├── evaluation.py
│   ├── __init__.py
│   ├── predictors
│   │   ├── eval.py
│   │   ├── __init__.py
│   │   ├── loss.py
│   │   ├── __pycache__
│   │   │   ├── eval.cpython-310.pyc
│   │   │   ├── __init__.cpython-310.pyc
│   │   │   ├── loss.cpython-310.pyc
│   │   │   └── select_models.cpython-310.pyc
│   │   └── select_models.py
│   └── __pycache__
│       ├── evaluation.cpython-310.pyc
│       └── __init__.cpython-310.pyc
└── weights
    └── timehalu_triviaqa_entropy.pt
```

---

## Setup & Installation

### Prerequisites
- Python 3.10

### Environment Setup

```bash
# Create conda environment
conda env create -f tracedet_working_env.yml
conda activate Tracedet
bash my_requirements.sh
```

```bash
# download dataset

bash download_dataset.sh

```
```bash
# make directory for model to load
mkdir model_cache   # directly in Tracedet folder

```
### after all this, change for name of project directory to TraceDet-  
### ( previously it was Tracedet_risk)


## Reproducibility Pipeline

All experiments in the paper follow a **three-step pipeline**.
Just run a executable file.
```bash
# run one of the main pipeline based on mode.
bash mainpipeline.sh   #  for entropy mode
bash mainpipeline_risk.sh  # for risk mode

```

## Citation

If you use TraceDet in your research, please cite:

```bibtex
@article{chang2025tracedet,
  title={TraceDet: Hallucination Detection from the Decoding Trace of Diffusion Large Language Models},
  author={Chang, Shenxu and Yu, Junchi and Wang, Weixing and Chen, Yongqiang and Yu, Jialin and Torr, Philip and Gu, Jindong},
  journal={arXiv preprint arXiv:2510.01274},
  year={2025}
}
```
---
## Acknowledgements

This project is inspired by and builds upon prior open-source research efforts.
We sincerely thank the authors and contributors of TimeX++ and LLaDa for making their codebases publicly available, which greatly facilitated the development of this work.

---

## License

This project is provided as-is for research purposes.

---

## Contact

For questions or collaborations, please reach out to the project maintainers. For bug reports and feature requests, please open an issue or contact the maintainers.
