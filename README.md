# MergeMIA Artifact

This repository contains the code and experimental artifacts for our paper: **Membership Inference Attacks in Merged LLMs: Measurement, Explanation, and Mitigation**.

The artifact includes the MergeMIA evaluation framework and the implementation of PSD-Merge.

## Repository Structure

### `data/`
Contains dataset preprocessing and similarity-analysis code.  
`prepare_dataset.ipynb` prepares evaluation splits, while `data_process_sim.ipynb` and `dataset_semantic_similarity.ipynb` are used for the dataset-similarity experiments.

### `finetune/`
Contains source-model fine-tuning code.  
`finetune.ipynb` performs standard fine-tuning, and `finetune_dp.ipynb` is used for the differentially private baseline.

### `merge/`

Contains standard model-merging and PSD-Merge implementations.

- `merging.ipynb`: Standard model-merging methods.
- `merging_privacy.ipynb`: PSD-Merge implementation.
- `merging_privacy_main_selection.ipynb`: Component selection and uniform scaling ablations.
- `merging_privacy_main_shrinkage.ipynb`: Shrinkage parameter ablations.

### `evaluation/`
Contains privacy, utility, and spectral evaluation code.

- `mia_evaluation.ipynb`: Membership inference attack evaluation.
- `adaptive_attack_auc.py`: Adaptive score-ensemble MIA evaluation.
- `ppl.ipynb`: Held-out perplexity evaluation.
- `merging_spectral_analysis.ipynb`: Spectral analysis.
- `dual_domain_eval.ipynb`: Dual-domain evaluation.
- `psd_diagnostic.ipynb`: PSD-Merge diagnostic experiments.
- `random_rot_diagnostic.ipynb`: Random rotation analysis.
- `merging_privacy_main_random.ipynb`: Random component ablation.
- `source_dominance.ipynb`: Source dominance analysis.
- `spectral_alignment_analysis.ipynb`: Spectral alignment analysis.

## Base Models

We use the following five pre-trained LLMs in our experiments. All base models are available on Hugging Face.

| Model | Hugging Face Repository |
|---|---|
| Llama-3.1-8B | [meta-llama/Llama-3.1-8B-Instruct](https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct) |
| Mistral-7B | [mistralai/Mistral-7B-Instruct-v0.3](https://huggingface.co/mistralai/Mistral-7B-Instruct-v0.3) |
| Gemma-3-12B | [google/gemma-3-12b-it](https://huggingface.co/google/gemma-3-12b-it) |
| Phi-4 | [microsoft/phi-4](https://huggingface.co/microsoft/phi-4) |
| Qwen3-4B | [Qwen/Qwen3-4B](https://huggingface.co/Qwen/Qwen3-4B) |

The base model weights are not included in this repository.
They can be downloaded directly from the corresponding
Hugging Face repositories, subject to their respective licenses
and access requirements.

## Datasets

Our experiments use the following publicly available datasets.
Medical Meadow Wikidoc and Finance Alpaca are used in the main experiments, while additional medical datasets are used in the dataset-similarity experiments.

- **Medical Meadow Wikidoc**  
  [medalpaca/medical_meadow_wikidoc](https://huggingface.co/datasets/medalpaca/medical_meadow_wikidoc)

- **Finance Alpaca**  
  [gbharti/finance-alpaca](https://huggingface.co/datasets/gbharti/finance-alpaca)

- **AlpaCare-MedInstruct-52k**  
  [lavita/AlpaCare-MedInstruct-52k](https://huggingface.co/datasets/lavita/AlpaCare-MedInstruct-52k)

- **Meadow Wikidoc Patient Information**  
  [medalpaca/medical_meadow_wikidoc_patient_information](https://huggingface.co/datasets/medalpaca/medical_meadow_wikidoc_patient_information)

The preprocessing code under `data/` constructs the member/non-member splits and dataset variants used in the experiments.
The prepared member and non-member evaluation datasets are provided under `data/mia_eval_data/`.

## Experimental Workflow

1. Prepare datasets using the notebooks under `data/`.
2. Fine-tune source models using `finetune/`.
3. Merge source models using `merge/`.
4. Evaluate privacy, perplexity, and spectral properties using `evaluation/`.

## Installation

Install the required Python dependencies using:

```bash
pip install -r requirements.txt
```

The experiments require a CUDA-compatible GPU environment.
Before running the notebooks, configure the local dataset, base model, and checkpoint paths accordingly.

## PSD-Merge Settings

Unless otherwise specified, PSD-Merge uses:

- rank fraction: `r = 0.5`
- shrink fraction: `rho = 0.2`
- shrinkage factor: `gamma = 0.5`
- shared-basis iterations: `T = 5`

## Hardware

Our experiments are conducted on NVIDIA A100 80GB GPUs.  
For a 7B model, PSD-Merge takes approximately 2.5 hours on one A100, compared with about 2 hours for TSV-Merge.

## Model Checkpoints

The complete collection of fine-tuned and merged model checkpoints occupies nearly 3 TB, substantially exceeding Zenodo's default storage quota of 50 GB per record.
Due to these storage and distribution constraints, we release selected fine-tuned LoRA adapters and merged model checkpoints from the main experiments.
The artifact provides the complete experimental code, data preparation procedures, and configurations for regenerating the remaining model checkpoints.

## Reproducibility

The notebooks follow the main experimental stages described in the paper.  
Reported experiments are averaged over three random seeds unless otherwise specified.

## Open Science

This artifact provides the implementation of MergeMIA and PSD-Merge, together with code for source-model fine-tuning, model merging, dataset-similarity analysis, membership inference attacks, perplexity evaluation, spectral analysis, and ablation experiments.

The artifact also includes dataset preparation procedures, experimental configurations, and selected model checkpoints. The remaining checkpoints can be regenerated using the provided code and configurations.

The artifact is permanently archived on Zenodo at: https://doi.org/10.5281/zenodo.24977481.
