# HiGFA: Hierarchical Guidance for Fine-grained Data Augmentation with Diffusion Models

This repository contains the official code for **HiGFA: Hierarchical Guidance for Fine-grained Data Augmentation with Diffusion Models**, accepted by **AAAI 2026**.

HiGFA generates fine-grained data augmentations with diffusion models and evaluates the generated images on FGVC classification tasks.

## Requirements

The code is tested with PyTorch and CUDA-enabled GPUs. The main dependencies include:

```bash
torch
torchvision
diffusers
transformers
controlnet_aux
salesforce-lavis
tqdm
numpy
pandas
scipy
Pillow
```

## Data Preparation

Please place datasets under the `data/` directory. Supported datasets include:

* FGVC-Aircraft
* Stanford Cars
* CUB-200-2011
* DTD
* CompCars Parts
* Stanford Dogs

The dataset split files used in our experiments are provided in `fgvc/datasets_files/`.

## Generate Augmented Images

Run the augmentation script with the target dataset:

```bash
CUDA_VISIBLE_DEVICES=0 python run_aug/run_aug_ours.py --dataset planes --cg 20.0
```

The generated images and the corresponding `aug.json` file will be saved under the dataset's `aug_data/` directory.

## Train

Train the FGVC classifier with generated augmentations:

```bash
CUDA_VISIBLE_DEVICES=0 python fgvc/train.py \
    --seed 1 \
    --dataset planes \
    --net resnet50 \
    --logdir logs/planes/higfa-resnet50 \
    --special_aug classic \
    --aug_json path/to/aug.json \
    --aug_sample_ratio 0.4 \
    --limit_aug_per_image 2
```

Example training scripts are provided in `fgvc/trainings_scripts/`, including few-shot settings.

## References and Acknowledgements
This repository is based on the following repos:
* [SaSPA](https://github.com/EyalMichaeli/SaSPA-Aug)

