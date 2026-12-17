"""
Step 1.3.3: tek bir modeli (bir graf, bir model türü, bir split, bir seed) eğitir.

Çalıştırma (container içinde):
    cd /scripts
    python train.py --graph SG-Base --model gin --split disjoint --seed 3

Adımlar:
    1. Seed'leri ayarla           5. Modeli eğit
    2. Grafı yükle                6. Seçilen epoch'un modelini al
    3. Split dosyasını yükle      7. Accuracy'leri hesapla
    4. Ayarları oku               8. Modeli ve sonuçları kaydet (run_io.save_run)

Bütün model ayarları configs/models.yaml'dan okunur, burada hiçbir hiperparametre yazılı değil.
Çıktı: runs/<graf>/<model>/<split>/seed<N>/ (format: docs/run-format.md)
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
from run_io import RUNS_DIR, build_model, run_dir, save_run
from sg_load import clean_test_mask, load_sg, load_split_masks

GRAPHS = ("SG-Base", "SG-Heterophilic")
MODELS = ("gin", "gcn")
SPLITS = ("disjoint", "fixed")
SELECTIONS = ("best_val_f1", "last")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Tek bir GNN modelini eğitir (Step 1.3.3).")
    parser.add_argument("--graph", required=True, choices=GRAPHS)
    parser.add_argument("--model", required=True, choices=MODELS)
    parser.add_argument("--split", required=True, choices=SPLITS)
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--config", default="/configs/models.yaml")
    parser.add_argument("--splits-dir", default="/splits")
    parser.add_argument("--runs-dir", default=RUNS_DIR)
    return parser.parse_args(argv)


# 1. Seed'ler -----------------------------------------------------------------

def set_seeds(seed):
    """Python, NumPy ve PyTorch'un üreteçleri ayrı; üçü de ayarlanmazsa aynı seed farklı sonuç verebilir."""
    torch.set_num_threads(1)  # thread sayısı değişince CPU'da toplama sırası ve sonuç da değişiyor (1.3.1)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# 2-4. Graf, split, ayarlar ---------------------------------------------------

def load_data(graph, split, splits_dir):
    """Grafı yükler, train/valid/test mask'lerini split dosyasından ayarlar. Mask'leri de döndürür."""
    _, data = load_sg(graph + ".pt")
    masks = load_split_masks(os.path.join(splits_dir, split + ".npz"), data.num_nodes)
    if split == "fixed":
        # splits/fixed.npz, .pt içinde gelen mask'lerin kopyası olmalı (1.3.2).
        for group in ("train", "valid", "test"):
            assert torch.equal(masks[group], getattr(data, group + "_mask")), \
                f"splits/fixed.npz ile .pt içindeki {group}_mask farklı"
        masks["clean_test"] = clean_test_mask(masks)  # B11
    data.train_mask, data.valid_mask, data.test_mask = masks["train"], masks["valid"], masks["test"]
    return data, masks


def load_config(path, model):
    with open(path, encoding="utf-8") as config_file:
        config = yaml.safe_load(config_file)[model]
    if config.get("selection") not in SELECTIONS:
        raise ValueError(f"{path}: {model}.selection {SELECTIONS} içinden biri olmalı")
    return config


# 5-6. Eğitim ve epoch seçimi ------------------------------------------------

def train_model(model, data, config, log_every=100):
    """
    Model bütün grafı görür, loss yalnızca train node'larından hesaplanır (graphxai train()).
    Dönüş: (seçilen epoch, history). Model, dönüşte seçilen epoch'un ağırlıklarıyla bırakılır.
    """
    optimizer = getattr(torch.optim, config["optimizer"])(
        model.parameters(), lr=config["lr"], weight_decay=config["weight_decay"])
    criterion = torch.nn.CrossEntropyLoss()
    history = []
    best_f1, best_epoch, best_weights = -1.0, None, None

    for epoch in range(1, config["epochs"] + 1):
        loss = float(train(model, optimizer, criterion, data))
        val_f1, val_acc = val(model, data, get_auc=True)[:2]  # sıra: f1, acc, ... (C8)
        history.append({"epoch": epoch, "loss": loss, "val_f1": float(val_f1), "val_acc": float(val_acc)})

        if val_f1 > best_f1:  # yazarlar gibi: yalnızca kesin iyileşmede güncellenir
            best_f1, best_epoch = float(val_f1), epoch
            best_weights = copy.deepcopy(model.state_dict())

        if log_every and (epoch == 1 or epoch % log_every == 0):
            print(f"epoch {epoch:4d}  loss {loss:.4f}  val_f1 {val_f1:.4f}  "
                  f"best {best_f1:.4f} @{best_epoch}", flush=True)

    if config["selection"] == "best_val_f1":
        model.load_state_dict(best_weights)
        return best_epoch, history
    return config["epochs"], history


# 7. Accuracy -----------------------------------------------------------------

def f1_binary(pred, y):
    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    return 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0.0


@torch.no_grad()
def evaluate(model, data, masks):
    """Tek forward pass; her grup için accuracy, F1 ve node sayısı. Olasılıkları da döndürür."""
    model.eval()
    probs = model(data.x, data.edge_index).softmax(dim=1)
    pred = probs.argmax(dim=1)
    accuracy, f1, counts = {}, {}, {}
    for group, mask in masks.items():
        accuracy[group] = float((pred[mask] == data.y[mask]).float().mean())
        f1[group] = f1_binary(pred[mask], data.y[mask])
        counts[group] = int(mask.sum())
    return probs, accuracy, f1, counts


def majority_baseline(y):
    return float(max((y == c).float().mean() for c in y.unique()))


# Ana akış --------------------------------------------------------------------

def run(args):
    set_seeds(args.seed)                                              # 1
    data, masks = load_data(args.graph, args.split, args.splits_dir)  # 2, 3
    config = load_config(args.config, args.model)                     # 4

    model = build_model(config)
    start = time.perf_counter()
    selected_epoch, history = train_model(model, data, config)        # 5, 6
    train_seconds = time.perf_counter() - start

    probs, accuracy, f1, counts = evaluate(model, data, masks)        # 7

    meta = {                                                          # 8
        "graph": args.graph,
        "model": args.model,
        "split": args.split,
        "seed": args.seed,
        "config": config,
        "selection": config["selection"],
        "selected_epoch": selected_epoch,
        "accuracy": accuracy,
        "f1": f1,
        "n_nodes": counts,
        "majority_baseline_test": majority_baseline(data.y[masks["test"]]),
        "train_seconds": train_seconds,
    }
    path = save_run(run_dir(args.graph, args.model, args.split, args.seed, args.runs_dir),
                    model, meta, probs, data.y, history)
    return path, meta


def main():
    path, meta = run(parse_args())
    print(f"\nkaydedildi: {path}")
    print(f"seçilen epoch: {meta['selected_epoch']} ({meta['selection']})")
    for group, acc in meta["accuracy"].items():
        print(f"{group:>10s} accuracy {acc:.4f}  (n={meta['n_nodes'][group]})")


if __name__ == "__main__":
    main()
