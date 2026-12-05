# CorrCast

## Introduction

CorrCast is a spatio-temporal predictive learning model for weather forecasting tasks. This repository contains the official implementation of CorrCast.

## Installation

### Environment Setup

Run the following commands from the project root:

```shell
conda env create -f environment.yml
conda activate CorrCast
python -m pip install -e .
```

### Necessary File

[dataset & work_dirs(checkpoint)](https://pan.baidu.com/s/1Tip01I0QAoHtlJDu-jWHvA?pwd=stpa)

Setting Position 📂:
```shell
CorrCast/
  ├── data/        # ⬅️ dataset
  ├── work_dirs/   # ⬅️ checkpoint
  ├── tools/
  ├── configs/
  └── ...
```

## Usage


### Testing

Test instructions at a 5.625 resolution :
```shell
python tools/test.py -d weather_tp_5_625 --data_root data -c configs/CorrCast.py -ex CorrCast_5_625_tp -b 32 -vb 32 --gpus 0 --test
```

Test instructions at a 2.8125 resolution :
```shell
python tools/test.py -d weather_tp_2_8125 --data_root data -c configs/CorrCast.py -ex CorrCast_2_8125_tp -b 32 -vb 32 --gpus 0 --test
```
Test instructions at a 1.40625 resolution :
```shell
python tools/test.py -d weather_tp_1_40625 --data_root data -c configs/CorrCast.py -ex CorrCast_1_40625_tp -b 32 -vb 32 --gpus 0 --test
```

### Pretrained Checkpoint Compatibility

The uploaded archives may still contain `work_dirs/STPANet_*` directories. You do not need to rename or re-upload them: the commands above first look for `work_dirs/CorrCast_*/checkpoints/best.ckpt`, then automatically fall back to the matching directory from the previous release. Test outputs are saved under the new CorrCast experiment name. The dataset paths and cloud-download link are unchanged.

To use a checkpoint in another location, add `--ckpt_path /path/to/best.ckpt` to the test command.

## Notice
If there is a problem with the numpy version, please execute the following command:
```shell
conda install numpy==1.26
```
