# DAMIC

This repository contains the implementation of **DAMIC: Dual-perspective Alignment for Multimodal Molecular Representation Learning under Incomplete Cellular Responses**.

DAMIC integrates molecular structural views and incomplete cellular responses through cross-modal molecular feature reconstruction, neighbor-derived modality augmentation, and dual-perspective multimodal alignment.

<p align="center">
  <img src="figures/framework.png" alt="Overview of the DAMIC framework" width="100%">
</p>

The DAMIC framework consists of three components: multimodal molecular representation learning through cross-modal molecular feature reconstruction, incomplete cellular response representation learning with neighbor-derived modality augmentation, and dual-perspective multimodal alignment combining context graph-based local alignment and Gramian volume-based global alignment.

## Data preparation

Download the molecular and cellular-response data from Zenodo:

[Download the dataset from Zenodo](https://zenodo.org/records/17303120)

Place the required data under the `raw_data/` directory. The pre-training dataset should be organized under `raw_data/pretrain/`, and downstream datasets should be placed in their corresponding directories under `raw_data/`.

The pre-training pipeline also requires precomputed Uni-Mol 3D features.

For details of the underlying data resources, see the [InfoAlign project](https://github.com/liugangcode/InfoAlign).

## Requirements

We use two separate environments:

- **DAMIC environment:** pre-training and downstream fine-tuning.
- **KPGT environment:** extraction of 2D molecular features.

The following DAMIC environment uses Python 3.10 and PyTorch 2.0.1 with CUDA 11.8.

### DAMIC environment

```bash
conda create -n damic python=3.10 -y
conda activate damic

pip install torch==2.0.1+cu118 torchvision==0.15.2+cu118 \
  --index-url https://download.pytorch.org/whl/cu118

pip install torch-scatter==2.1.1 \
  torch-sparse==0.6.17 \
  torch-cluster==1.6.3 \
  torch-spline-conv==1.2.2 \
  -f https://data.pyg.org/whl/torch-2.0.1+cu118.html

pip install torch_geometric==2.5.2
pip install -r requirements.txt
```

### KPGT environment

Create a separate environment for KPGT feature extraction:

```bash
conda env create -f third_party/KPGT/environment.yml
conda activate KPGT
pip install -r requirements_kpgt.txt
```

The provided KPGT environment file includes Linux-specific packages and may require adjustment on other operating systems.

## KPGT feature extraction

Download the pretrained KPGT Base model from the [official KPGT repository](https://github.com/lihan97/KPGT) and place the weight file at:

```text
pretrained/pretrained/base/base.pth
```

Activate the KPGT environment before extracting features:

```bash
conda activate KPGT
```

Extract features for the pre-training dataset:

```bash
python tools/extract_kpgt_features.py \
  --dataset pretrain \
  --model-path pretrained/pretrained/base/base.pth \
  --batch-size 16 \
  --device cuda
```

For a downstream dataset, for example Biogen3K:

```bash
python tools/extract_kpgt_features.py \
  --dataset finetune-biogenadme \
  --model-path pretrained/pretrained/base/base.pth \
  --batch-size 16 \
  --device cuda
```

The extracted features are saved as `kpgt_base.npz` in the corresponding dataset directory. Generate the features for each dataset before pre-training or fine-tuning.

After feature extraction, switch back to the DAMIC environment:

```bash
conda deactivate
conda activate damic
```

## Pre-training

The following example uses the global alignment weight for ChEMBL2K:

```bash
python pretrain.py \
  --model-path DAMIC \
  --epochs 100 \
  --batch-size 3072 \
  --lr 1e-4 \
  --lambda-align 2.0 \
  --lambda_1d_cross 1.0 \
  --lambda_3d_cross 1.0
```

The pretrained model is saved as `ckpt/DAMIC.pt`.

The two reconstruction weights are set to 1. The augmentation and local alignment losses each have a coefficient of 1. The global alignment weight `--lambda-align` varies by downstream dataset, as listed below.

## Dataset-specific hyperparameters

The following table combines the MLP training hyperparameters reported in the paper with the global alignment weight used during pre-training for each downstream dataset.

| Dataset | Learning rate | Batch size | Hidden dimension | Dropout | Patience | Max. epochs | `--lambda-align` |
| --- | --- | --- | --- | --- | --- | --- | --- |
| ChEMBL2K | 1e-3 | 5120 | 1200 | 0.90 | 30 | 300 | 2.0 |
| ToxCast | 1e-2 | 5120 | 1800 | 0.80 | 50 | 300 | 1.0 |
| BACE | 1e-5 | 16 | 1800 | 0.40 | 20 | 300 | 1.5 |
| HIV | 1e-4 | 10240 | 1200 | 0.60 | 10 | 300 | 2.0 |
| ClinTox | 1e-5 | 5120 | 1200 | 0.40 | 20 | 300 | 2.0 |
| SIDER | 1e-4 | 5120 | 1200 | 0.20 | 20 | 100 | 1.0 |
| Biogen3K | 2e-3 | 5120 | 1200 | 0.85 | 70 | 300 | 1.0 |
| Lipo | 1e-3 | 5120 | 1200 | 0.80 | 50 | 400 | 2.0 |
| QM9 | 5e-4 | 10240 | 1200 | 0.60 | 50 | 300 | 2.0 |

`--lambda-align` is a **pre-training** parameter; the other columns specify **fine-tuning** settings. The MLP hidden dimension is `300 × --hidden`: use `--hidden 4` for 1200 and `--hidden 6` for 1800. Set the training limit with `--epochs` and use a weight decay of `1e-5` for all nine datasets.

## Downstream fine-tuning

We evaluate DAMIC on six classification and three regression datasets. During fine-tuning, the three pre-trained molecular projectors are frozen, and only a task-specific MLP prediction head is trained.

Prepare the downstream dataset and its KPGT features, and use the checkpoint trained with the corresponding `--lambda-align` value. Replace `DAMIC.pt` below if the checkpoint in `ckpt/` has a different name.

### Biogen3K example

For Biogen3K, first run pre-training with `--lambda-align 1.0`, then fine-tune the resulting checkpoint:

```bash
python finetune.py \
  --model-path DAMIC.pt \
  --dataset finetune-biogenadme \
  --lr 2e-3 \
  --hidden 4 \
  --batch-size 5120 \
  --task_dropout 0.85 \
  --patience 70 \
  --epochs 300
```

Here, `--hidden 4` corresponds to a hidden dimension of `300 × 4 = 1200`.

Fine-tuning results are saved under:

```text
output/<dataset>/<pretrained_model>/
```

For other downstream datasets, change `--dataset`, the checkpoint, and the hyperparameters according to the table above. The dataset arguments are:

- ChEMBL2K: `finetune-chembl2k`
- ToxCast: `finetune-moltoxcast`
- BACE: `finetune-molbace`
- HIV: `finetune-molhiv`
- ClinTox: `finetune-molclintox`
- SIDER: `finetune-molsider`
- Biogen3K: `finetune-biogenadme`
- Lipo: `finetune-mollipo`
- QM9: `finetune-qm9`

The file `configures/finetune.yaml` records an example configuration. The current training scripts read parameters from the command line.

## Repository structure

```text
DAMIC/
├── figures/             # Framework figure
├── configures/          # Command-line arguments and example configuration
├── dataset/             # Dataset preparation and loading
├── models/              # Pre-training and fine-tuning models
├── tools/               # KPGT feature extraction
├── third_party/KPGT/    # KPGT code and environment
├── utils/               # Training and evaluation utilities
├── pretrain.py          # Pre-training entry point
├── finetune.py          # Fine-tuning entry point
├── requirements.txt
└── requirements_kpgt.txt
```
