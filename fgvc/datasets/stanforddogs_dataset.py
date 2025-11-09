import json
import logging
import os
from pathlib import Path
import random
import scipy.io as sio
from PIL import Image
import numpy as np
from torch.utils.data import Dataset
from typing import Callable, Optional

from fgvc.datasets.aug_wrapper_dataset import AugWrapperDataset

ROOT = Path("").parent.parent / "data/stanford_dogs"

class StanfordDogs(AugWrapperDataset, Dataset):
    """
    # Description:
    Stanford Dogs Dataset
    http://vision.stanford.edu/aditya86/ImageNetDogs/
    """

    def __init__(self, root: str = ROOT, split: str = "train", 
                 transform: Optional[Callable] = None, target_transform: Optional[Callable] = None, download: bool = False,
                 train_sample_ratio: float = 1.0, aug_json: str = None, aug_sample_ratio: float = None, 
                 limit_aug_per_image: int = None, print_func=logging.info, few_shot=None, create_val_split=False):
        
        self.root = root
        self.split = split  # val is treated same as train/test
        self._image_files = []
        self._labels = []
        self.num_classes = 120
        self.dataset_name = "stanford_dogs"
        self.is_train = "train" in split

        images_dir = Path(root) / "Images"
        split_file = Path(root) / ("train_list.mat" if split in ['train', 'val'] else "test_list.mat")

        split_file_ = sio.loadmat(split_file, squeeze_me=True)

        for idx in range(len(split_file_['annotation_list'])):
            path = split_file_['file_list'][idx]
            labels = split_file_['labels'][idx]
            self._image_files.append(str(images_dir / path))
            self._labels.append(labels - 1)
        # if split is val, load the val txt file: 
        if split in ['train', 'val']:
            file_path = os.path.join(str(Path(__file__).parent.parent), 'datasets_files', 'dogs_val.txt')
            with open(file_path, 'r') as f:
                val_image_files = [line.strip() for line in f.readlines()]
            
            new_image_files = []
            new_labels = []
            for image_file, label in zip(self._image_files, self._labels):
                if (split == "val" and '/'.join(image_file.split('/')[-2:]) in val_image_files) or (split == "train" and '/'.join(image_file.split('/')[-2:]) not in val_image_files):
                    new_image_files.append(image_file)
                    new_labels.append(label)
                self._image_files = new_image_files
                self._labels = new_labels
    
        self.total_num_images_train = len(self._image_files)
        self.all_image_files = self._image_files.copy()

        # Initialize AugWrapperDataset
        AugWrapperDataset.__init__(self, root=root, split=split, transform=transform, target_transform=target_transform,
                                   train_sample_ratio=train_sample_ratio, aug_json=aug_json, aug_sample_ratio=aug_sample_ratio,
                                   limit_aug_per_image=limit_aug_per_image, print_func=print_func, create_val_split=create_val_split, few_shot=few_shot)

    def __getitem__(self, index):
        image_path = self._image_files[index]
        label = self._labels[index]

        image = Image.open(image_path).convert("RGB")
        if self.transform:
            image = self.transform(image)
        if self.target_transform:
            label = self.target_transform(label)
        return image, label

    def __len__(self):
        return len(self._image_files)

if __name__ == '__main__':
    # small test
    from fgvc.util import get_transform
    transform = get_transform(resize=(224, 224), phase='val')

    ds = StanfordDogs(split='val', transform=transform)
    print(len(ds))
    for i in range(0, 10):
        image, label = ds[i]
        print(image.shape, label)
