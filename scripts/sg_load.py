import os
import numpy as np
import torch
import graphxai.datasets.shape_graph as sg

sg.ShapeGraph = sg.ShapeGGen  # B10: rename öncesi pickle'lar için alias

DATA_DIR = "/data/ShapeGraph"
NAMES = ["SG-Base.pt", "SG-Heterophilic.pt"]

def load_sg(name):
    obj = torch.load(os.path.join(DATA_DIR, name))
    return obj, obj.get_graph(use_fixed_split=True)


def load_split_masks(path, n=13150):
    """.npz split dosyasından train/valid/test (+ varsa clean_test) bool mask'leri döndürür."""
    masks = {}
    with np.load(path) as f:
        for key in ("train", "valid", "test", "clean_test"):
            if key in f.files:
                mask = torch.zeros(n, dtype=torch.bool)
                mask[torch.from_numpy(f[key])] = True
                masks[key] = mask
    return masks