"""
Step 1.3.3: tek bir modeli eğitir. Model ayarları configs/models.yaml'dan okunur.

    cd /scripts
    python train.py --graph SG-Base --model gin --split disjoint --seed 3

Çıktı: runs/<graf>/<model>/<split>/seed<N>/ (docs/run-format.md)
"""
import argparse
import copy
import os
import random
import time

import numpy as np
import torch
import yaml

from graphxai.gnn_models.node_classification.testing import train, val
from run_io import build_model, run_dir, save_run
from sg_load import clean_test_mask, load_sg, load_split_masks


def set_seeds(seed):
    torch.set_num_threads(1)  # thread sayısı değişince sonuç da değişiyor (1.3.1)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_data(graph, split):
    _, data = load_sg(graph + ".pt")
    masks = load_split_masks(f"/splits/{split}.npz", data.num_nodes)
    if split == "fixed":
        masks["clean_test"] = clean_test_mask(masks)  # B11
    data.train_mask, data.valid_mask, data.test_mask = masks["train"], masks["valid"], masks["test"]
    return data, masks


def train_model(model, data, config):
    optimizer = getattr(torch.optim, config["optimizer"])(
        model.parameters(), lr=config["lr"], weight_decay=config["weight_decay"])
    criterion = torch.nn.CrossEntropyLoss()
    history, best_f1, best_epoch, best_weights = [], -1.0, None, None

    for epoch in range(1, config["epochs"] + 1):
        loss = float(train(model, optimizer, criterion, data))
        val_f1 = float(val(model, data, get_auc=True)[0])
        history.append({"epoch": epoch, "loss": loss, "val_f1": val_f1})
        if val_f1 > best_f1:
            best_f1, best_epoch, best_weights = val_f1, epoch, copy.deepcopy(model.state_dict())

    if config["selection"] == "best_val_f1":
        model.load_state_dict(best_weights)
        return best_epoch, history
    return config["epochs"], history


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--graph", required=True, choices=["SG-Base", "SG-Heterophilic"])
    parser.add_argument("--model", required=True, choices=["gin", "gcn"])
    parser.add_argument("--split", required=True, choices=["disjoint", "fixed"])
    parser.add_argument("--seed", required=True, type=int)
    args = parser.parse_args()

    # Sıra değişmesin (seed, veri, model): aynı seed iki grafta aynı başlangıç ağırlıklarını versin (check_init_weights.py)
    set_seeds(args.seed)
    data, masks = load_data(args.graph, args.split)
    with open("/configs/models.yaml") as f:
        config = yaml.safe_load(f)[args.model]

    model = build_model(config)
    start = time.perf_counter()
    selected_epoch, history = train_model(model, data, config)
    train_seconds = time.perf_counter() - start

    model.eval()
    with torch.no_grad():
        probs = model(data.x, data.edge_index).softmax(dim=1)
    pred = probs.argmax(dim=1)
    accuracy = {group: float((pred[mask] == data.y[mask]).float().mean()) for group, mask in masks.items()}

    meta = {"graph": args.graph, "model": args.model, "split": args.split, "seed": args.seed,
            "config": config, "selected_epoch": selected_epoch, "accuracy": accuracy,
            "train_seconds": train_seconds}
    path = save_run(run_dir(args.graph, args.model, args.split, args.seed),
                    model, meta, probs, data.y, history)

    print(f"kaydedildi: {path}  (seçilen epoch {selected_epoch})")
    for group, acc in accuracy.items():
        print(f"{group:>10s} accuracy {acc:.4f}")


if __name__ == "__main__":
    main()
