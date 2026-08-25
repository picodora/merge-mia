# MergeMIA Artifact

This repository contains the code and experimental artifacts for our study of membership inference attacks in merged large language models, together with the implementation of PSD-Merge.

## Repository Structure

### `data/`
Contains dataset preprocessing and similarity-analysis code.  
`prepare_dataset.ipynb` prepares evaluation splits, while `data_process_sim.ipynb` and `dataset_semantic_similarity.ipynb` are used for the dataset-similarity experiments.

### `finetune/`
Contains source-model fine-tuning code.  
`finetune.ipynb` performs standard fine-tuning, and `finetune_dp.ipynb` is used for the differentially private baseline.

### `merge/`
Contains standard model-merging and PSD-Merge implementations.  
The additional notebooks provide ablations on component selection and shrinkage strategies.

### `evaluation/`
Contains privacy, utility, and spectral evaluation code.  
This includes MIA evaluation, held-out perplexity, spectral analysis, and PSD-Merge diagnostic experiments.

## Datasets

Our main experiments use two publicly available datasets.

- **Medical Meadow Wikidoc**  
  `medalpaca/medical_meadow_wikidoc`  
  https://huggingface.co/datasets/medalpaca/medical_meadow_wikidoc

- **Finance Alpaca**  
  `gbharti/finance-alpaca`  
  https://huggingface.co/datasets/gbharti/finance-alpaca

The preprocessing code under `data/` constructs the member/non-member splits and dataset variants used in the experiments.

## Experimental Workflow

1. Prepare datasets using the notebooks under `data/`.
2. Fine-tune source models using `finetune/`.
3. Merge source models using `merge/`.
4. Evaluate privacy, perplexity, and spectral properties using `evaluation/`.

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

The submission artifact contains the code, preprocessing pipeline, and evaluation procedures.  
Due to artifact size and the anonymous review process, model checkpoints are not included at submission time.

All source fine-tuned and merged model checkpoints used in the paper will be publicly released after paper acceptance.

## Reproducibility

The notebooks follow the main experimental stages described in the paper.  
Reported experiments are averaged over three random seeds unless otherwise specified.

## Open Science

This artifact provides the implementation of our MIA evaluation framework and PSD-Merge, together with code for fine-tuning, model merging, dataset-similarity analysis, privacy evaluation, perplexity evaluation, and spectral analysis.

The main datasets are publicly available, and the corresponding model checkpoints will be released after acceptance.
