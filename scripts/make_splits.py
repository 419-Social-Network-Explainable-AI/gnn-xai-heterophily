"""
Step 1.3.2: disjoint ve fixed split dosyalarını üretir ve kontrol eder.
Çalıştırma: cd /scripts && python make_splits.py
"""
import os
import numpy as np
import torch
from sklearn.model_selection import train_test_split
from sg_load import load_sg, load_split_masks


def mask_to_indices(mask):
    """Bool mask'te True olan node'ların numaralarını döndürür."""
    return np.flatnonzero(mask.numpy())


def disjoint_split(graph):
    """Node'ları %70 train, %5 valid, %25 test olarak böler."""
    
    SEED = 42
    labels = graph.y.numpy()
    node_indices = np.arange(len(labels))

    train, valid_and_test = train_test_split(
        node_indices,
        test_size=0.30,
        random_state=SEED,
        stratify=labels,
    )

    valid, test = train_test_split(
        valid_and_test,
        test_size=25 / 30,
        random_state=SEED,
        stratify=labels[valid_and_test],
    )

    return {"train": train, "valid": valid, "test": test}


def fixed_split(graph):
    return {
        "train": mask_to_indices(graph.train_mask),
        "valid": mask_to_indices(graph.valid_mask),
        "test": mask_to_indices(graph.test_mask),
    }


def save_split(split, split_name):

    os.makedirs("/splits", exist_ok=True)
    np.savez("/splits" + f"/{split_name}.npz", 
            train=split["train"], 
            valid=split["valid"], 
            test=split["test"])

def check_fixed_roundtrip(graph):

    masks = load_split_masks("/splits/fixed.npz", graph.num_nodes)
    for group in ("train", "valid", "test"):
        original_mask = getattr(graph, f"{group}_mask")
        assert torch.equal(masks[group], original_mask)

def main():
    _, graph = load_sg("SG-Base.pt") # İki grafın label'ları aynı olduğu için split'ler tek graftan üretilir.

    save_split(disjoint_split(graph), "disjoint")
    save_split(fixed_split(graph), "fixed")

    #Simple test
    check_fixed_roundtrip(graph)

if __name__ == "__main__":
    main()