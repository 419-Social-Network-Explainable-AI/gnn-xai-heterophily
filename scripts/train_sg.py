"""
Step 1.3.1 kontrol koşusu: GIN veya GCN'i fixed split ile bir kez eğitir.
Çalıştırma (container içinde): cd /scripts && python train_sg.py --model gin --seed 123123
"""
import argparse
import copy
import json
import os
import platform
import random
import time
import numpy as np
import torch
import yaml

from graphxai.gnn_models.node_classification.testing import (
    GCN_3layer_basic, GIN_3layer_basic, test, train, val)
from sg_load import load_sg

MODEL_CLASSES = {
    "GIN_3layer_basic": GIN_3layer_basic,
    "GCN_3layer_basic": GCN_3layer_basic,
}


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, choices=["gin", "gcn"])
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--data", default="SG-Base.pt")
    parser.add_argument("--config", default="/configs/models.yaml")
    parser.add_argument("--out", default="/results/step-1.3")
    return parser.parse_args()


def load_model_config(path, model_name):
    with open(path, encoding="utf-8") as config_file:
        return yaml.safe_load(config_file)[model_name]


def make_deterministic(seed):
    # Seed tek başına yetmiyor: thread sayısı değişince sonuç da değişiyor.
    torch.set_num_threads(1)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def build_model(config):
    model_class = MODEL_CLASSES[config["class"]]
    return model_class(config["hidden"], input_feat=config["input_feat"], classes=config["classes"])


def train_model(model, data, config):
    """Modeli eğitir, validation F1'i en yüksek olan epoch'un ağırlıklarını döndürür."""
    optimizer_class = getattr(torch.optim, config["optimizer"])
    optimizer = optimizer_class(model.parameters(), lr=config["lr"], weight_decay=config["weight_decay"])
    criterion = torch.nn.CrossEntropyLoss()
    best = {"f1": -1.0}

    for epoch in range(1, config["epochs"] + 1):
        loss = train(model, optimizer, criterion, data)
        f1 = val(model, data, get_auc=True)[0]

        if f1 > best["f1"]:
            best = {"f1": float(f1), "epoch": epoch, "weights": copy.deepcopy(model.state_dict())}

        if epoch == 1 or epoch % 100 == 0:
            print(f"epoch {epoch:4d}  loss {loss:.4f}  val_f1 {f1:.4f}  "
                  f"best_val_f1 {best['f1']:.4f} @{best['epoch']}", flush=True)

    return best


def evaluate(model, data):
    f1, accuracy, _, _, auprc, auroc = test(model, data, get_auc=True)

    return {
        "test_acc": float(accuracy),
        "test_f1": float(f1),
        "test_auroc": float(auroc),
        "test_auprc": float(auprc),
        "n_test": int(data.test_mask.sum()),
    }

def environment():
    return {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "torch_threads": torch.get_num_threads(),
        "cpu_count": os.cpu_count(),
        "machine": platform.machine(),
    }


def save_outputs(args, result):
    os.makedirs(args.out, exist_ok=True)
    data_name = os.path.splitext(args.data)[0]
    path = os.path.join(args.out, f"{args.model}_{data_name}")

    with open(path + ".json", "w") as result_file:
        json.dump(result, result_file, indent=2)


def main():
    args = parse_args()
    config = load_model_config(args.config, args.model)
    make_deterministic(args.seed)
    _, data = load_sg(args.data)
    model = build_model(config)
    start = time.perf_counter()
    best = train_model(model, data, config)
    train_seconds = time.perf_counter() - start
    model.load_state_dict(best["weights"])
    best_epoch_scores = evaluate(model, data)

    result = {
        "model": args.model,
        "data": args.data,
        "seed": args.seed,
        "config": config,
        "train_seconds": train_seconds,
        "best_val_epoch": best["epoch"],
        "best_val_f1": best["f1"],
        "test_at_best_val_checkpoint": best_epoch_scores,
        "env": environment(),
    }
    save_outputs(args, result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
