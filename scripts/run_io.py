"""
Step 1.3.4: eğitilmiş bir modelin kaydedilmesi ve geri yüklenmesi.

Format: docs/run-format.md. Koşu klasörlerini yalnızca bu iki fonksiyon okur ve yazar:

    save_run(...)   1.3.3'teki train.py çağırır
    load_run(path)  1.4, 1.5 ve 1.6 çağırır

Format değişirse yalnızca bu dosya değişir.
"""
import csv
import json
import os
import platform
import subprocess

import numpy as np
import torch

from graphxai.gnn_models.node_classification.testing import GCN_3layer_basic, GIN_3layer_basic

FORMAT_VERSION = 1
RUNS_DIR = "/runs"
MODEL_CLASSES = {
    "GIN_3layer_basic": GIN_3layer_basic,
    "GCN_3layer_basic": GCN_3layer_basic,
}
FILES = ("model.pt", "meta.json", "predictions.npz", "history.csv")


def run_dir(graph, model, split, seed, root=RUNS_DIR):
    """runs/<graf>/<model türü>/<split>/seed<N>/"""
    return os.path.join(root, graph, model, split, f"seed{seed}")


def build_model(config):
    """configs/models.yaml'daki bir model bölümünden boş model kurar."""
    model_class = MODEL_CLASSES[config["class"]]
    return model_class(config["hidden"], input_feat=config["input_feat"], classes=config["classes"])


def git_commit():
    """
    Container'da repo'nun yalnızca bazı klasörleri bağlı olduğu için git çoğu zaman görülmez.
    Bu yüzden önce GIT_COMMIT ortam değişkenine bakılır (docker run -e GIT_COMMIT=...).
    """
    if os.environ.get("GIT_COMMIT"):
        return os.environ["GIT_COMMIT"]
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=os.path.dirname(os.path.abspath(__file__)),
                             capture_output=True, text=True, timeout=10)
        return out.stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


def environment():
    try:
        import torch_geometric
        pyg = torch_geometric.__version__
    except ImportError:
        pyg = None
    return {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "torch_geometric": pyg,
        "torch_threads": torch.get_num_threads(),
        "machine": platform.machine(),
    }


def save_run(path, model, meta, probs, y, history):
    """
    Bir eğitimin çıktılarını path klasörüne yazar ve path'i döndürür.

    model:   eğitilmiş model (seçilen epoch'un ağırlıkları yüklü)
    meta:    graph, model, split, seed, config, selected_epoch, accuracy, train_seconds vb.
             format_version, git_commit ve env burada eklenir.
    probs:   [N, C] softmax olasılıkları, bütün node'lar için
    y:       [N] gerçek etiketler
    history: [{"epoch": ..., "loss": ..., ...}, ...]

    meta.json en son yazılır: 1.3.5 bir koşunun bittiğini bu dosyanın varlığına bakarak anlar,
    yarıda kesilen bir kayıt tamamlanmış gibi görünmesin.
    """
    os.makedirs(path, exist_ok=True)
    meta_path = os.path.join(path, "meta.json")
    if os.path.exists(meta_path):
        os.remove(meta_path)  # üzerine yazılırken eski meta, yeni dosyalarla karışmasın

    torch.save(model.state_dict(), os.path.join(path, "model.pt"))

    probs = torch.as_tensor(probs).detach().cpu().float()
    np.savez_compressed(os.path.join(path, "predictions.npz"),
                        pred=probs.argmax(dim=1).numpy().astype(np.int64),
                        probs=probs.numpy().astype(np.float32),
                        y=torch.as_tensor(y).cpu().numpy().astype(np.int64))

    with open(os.path.join(path, "history.csv"), "w", newline="") as history_file:
        fields = list(history[0].keys()) if history else ["epoch"]
        writer = csv.DictWriter(history_file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(history)

    full_meta = dict(meta)
    full_meta["format_version"] = FORMAT_VERSION
    full_meta["git_commit"] = git_commit()
    full_meta["env"] = environment()
    with open(meta_path + ".tmp", "w", encoding="utf-8") as meta_file:
        json.dump(full_meta, meta_file, indent=2, ensure_ascii=False)
    os.replace(meta_path + ".tmp", meta_path)
    return path


def is_complete(path):
    return os.path.exists(os.path.join(path, "meta.json"))


def load_run(path, device="cpu"):
    """
    Bir koşu klasörünü yükler. Dönüş: (model, meta, predictions)
    model:       meta'daki ayarla kurulmuş, ağırlıkları yüklenmiş, eval modunda
    meta:        meta.json içeriği (dict)
    predictions: {"pred": [N], "probs": [N, C], "y": [N]} torch tensorları
    """
    if not is_complete(path):
        raise FileNotFoundError(f"{path} içinde meta.json yok, koşu tamamlanmamış olabilir")
    with open(os.path.join(path, "meta.json"), encoding="utf-8") as meta_file:
        meta = json.load(meta_file)
    if meta.get("format_version") != FORMAT_VERSION:
        raise ValueError(f"{path}: format_version {meta.get('format_version')}, beklenen {FORMAT_VERSION}")

    model = build_model(meta["config"])
    model.load_state_dict(torch.load(os.path.join(path, "model.pt"), map_location=device))
    model.to(device).eval()

    with np.load(os.path.join(path, "predictions.npz")) as pred_file:
        predictions = {key: torch.from_numpy(pred_file[key]) for key in ("pred", "probs", "y")}
    return model, meta, predictions


def load_history(path):
    with open(os.path.join(path, "history.csv"), newline="") as history_file:
        return [{k: float(v) for k, v in row.items()} for row in csv.DictReader(history_file)]
