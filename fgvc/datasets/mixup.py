import numpy as np
import random
from torch.utils.data.dataset import Dataset
import torch
from torch.nn import Module
from cutmix.utils import onehot, cross_entropy

class MixUp(Dataset):
    def __init__(self, dataset, num_class, alpha=1.0, prob=1.0):
        self.dataset = dataset
        self.num_class = num_class
        self.alpha = alpha
        self.prob = prob

    def __getitem__(self, index):
        img1, lb1 = self.dataset[index]
        lb1_onehot = onehot(self.num_class, lb1)

        if np.random.rand() < self.prob:
            # MixUp with another image
            lam = np.random.beta(self.alpha, self.alpha)
            rand_index = random.choice(range(len(self.dataset)))

            img2, lb2 = self.dataset[rand_index]
            lb2_onehot = onehot(self.num_class, lb2)

            img = lam * img1 + (1 - lam) * img2
            lb = lam * lb1_onehot + (1 - lam) * lb2_onehot
        else:
            img = img1
            lb = lb1_onehot

        return img, lb

    def __len__(self):
        return len(self.dataset)

class MixUpCrossEntropyLoss(Module):
    def __init__(self, size_average=True):
        super().__init__()
        self.size_average = size_average

    def forward(self, input, target):
        if len(target.size()) == 1:
            target = torch.nn.functional.one_hot(target, num_classes=input.size(-1)).float().cuda()
        return cross_entropy(input, target, self.size_average)