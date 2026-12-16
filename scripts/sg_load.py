import os

import numpy as np
import torch

import graphxai.datasets.shape_graph as sg

sg.ShapeGraph = sg.ShapeGGen  # B10: rename öncesi pickle'lar için alias

DATA_DIR = "/data/ShapeGraph"
NAMES = ["SG-Base.pt", "SG-Heterophilic.pt"]
SPLIT_GROUPS = ("train", "valid", "test")


def load_sg(name):
    dataset = torch.load(os.path.join(DATA_DIR, name))
    return dataset, dataset.get_graph(use_fixed_split=True)


def load_split_masks(path, num_nodes):
    """
    Split dosyasındaki her grup için bool mask döndürür. 
    """

    masks = {}
    with np.load(path) as split_file:
        for group in SPLIT_GROUPS:
            mask = torch.zeros(num_nodes, dtype=torch.bool)
            mask[torch.from_numpy(split_file[group])] = True
            masks[group] = mask
    return masks

def clean_test_mask(masks):
    """Test grubunda olup ne train'de ne valid'de olan node'lar."""
    return masks["test"] & ~masks["train"] & ~masks["valid"]
