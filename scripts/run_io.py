"""
Step 1.3.4: eğitilmiş bir modelin kaydedilmesi ve geri yüklenmesi. Format: docs/run-format.md
"""
import csv
import json
import os

import numpy as np
import torch

from graphxai.gnn_models.node_classification.testing import GCN_3layer_basic, GIN_3layer_basic

RUNS_DIR = "/runs"
MODEL_CLASSES = {"GIN_3layer_basic": GIN_3layer_basic, "GCN_3layer_basic": GCN_3layer_basic}


def run_dir(graph, model, split, seed, root=RUNS_DIR):
    return os.path.join(root, graph, model, split, f"seed{seed}")


def build_model(config):
    model_class = MODEL_CLASSES[config["class"]]
    return model_class(config["hidden"], input_feat=config["input_feat"], classes=config["classes"])


def save_run(path, model, meta, probs, y, history):
    os.makedirs(path, exist_ok=True)
    torch.save(model.state_dict(), os.path.join(path, "model.pt"))
    np.savez_compressed(os.path.join(path, "predictions.npz"),
                        probs=probs.detach().cpu().numpy(), y=y.cpu().numpy())
    with open(os.path.join(path, "history.csv"), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)
    # meta.json en son yazılır: varsa koşu tamamlanmıştır (1.3.5 buna bakar).
    tmp = os.path.join(path, "meta.json.tmp")
    with open(tmp, "w") as f:
        json.dump(meta, f, indent=2)
    os.replace(tmp, os.path.join(path, "meta.json"))  # yarıda kalırsa meta.json hiç oluşmaz
    return path


def load_run(path):
    """Dönüş: (eval modunda model, meta, {"probs", "pred", "y"})."""
    with open(os.path.join(path, "meta.json")) as f:
        meta = json.load(f)
    model = build_model(meta["config"])
    model.load_state_dict(torch.load(os.path.join(path, "model.pt"), map_location="cpu"))
    model.eval()
    with np.load(os.path.join(path, "predictions.npz")) as f:
        probs, y = torch.from_numpy(f["probs"]), torch.from_numpy(f["y"])
    return model, meta, {"probs": probs, "pred": probs.argmax(dim=1), "y": y}
