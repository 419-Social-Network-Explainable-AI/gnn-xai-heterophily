"""Step 1.3 -> 1.3.3: SG grafı üzerinde makale ayarlarıyla GIN/GCN eğitimi.

Ayarlar configs/train_sg_paper.json'dan okunur (kaynaklar: docs/step-1.3.md).
README'deki container düzeninde (/app, /data, /scripts, /configs, /results):

    cd /scripts
    python train_sg.py --model gin

Çıktı: /results/step-1.3/<model>_<data>.json (+ en iyi val checkpoint'i .pth).
CPU zorunlu: graphxai'deki test()/val() .numpy() çağırıyor.
"""
import argparse
import json
import os
import platform
import random
import sys
import time

import numpy as np
import torch
from sklearn.metrics import accuracy_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sg_load import load_sg  # B10 alias + get_graph(use_fixed_split=True)
from graphxai.gnn_models.node_classification.testing import (
    GIN_3layer_basic, GCN_3layer_basic, train, val, test)

CLASSES = {"GIN_3layer_basic": GIN_3layer_basic,
           "GCN_3layer_basic": GCN_3layer_basic}


def evaluate(model, data):
    """Test metrikleri + test düğümlerinin train'de olmayan alt kümesi (B11)."""
    f1, acc, prec, rec, auprc, auroc = test(model, data, get_auc=True)
    model.eval()
    with torch.no_grad():
        pred = model(data.x, data.edge_index).argmax(dim=1)
    clean = data.test_mask & ~data.train_mask
    acc_clean = None
    if int(clean.sum()) > 0:
        acc_clean = accuracy_score(data.y[clean].tolist(), pred[clean].tolist())
    return {
        "test_acc": float(acc), "test_f1": float(f1),
        "test_auroc": float(auroc), "test_auprc": float(auprc),
        "n_test": int(data.test_mask.sum()),
        "n_test_not_in_train": int(clean.sum()),
        "test_acc_not_in_train": None if acc_clean is None else float(acc_clean),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["gin", "gcn"])
    ap.add_argument("--data", default="SG-Base.pt")
    ap.add_argument("--config", default="/configs/train_sg_paper.json")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--out", default="/results/step-1.3")
    args = ap.parse_args()

    cfg = json.load(open(args.config))
    mcfg = cfg["models"][args.model]
    seed = cfg["seed"] if args.seed is None else args.seed
    if mcfg["status"] != "paper_explicit":
        print("UYARI: bu model için ayarlar makaleden varsayım "
              "(status=%s), bkz. docs/step-1.3.md C1" % mcfg["status"])

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    obj, data = load_sg(args.data)
    assert cfg["split"]["use_fixed_split"] is True  # load_sg bunu zaten böyle çağırıyor

    model = CLASSES[mcfg["class"]](mcfg["hidden"], input_feat=mcfg["input_feat"],
                                   classes=mcfg["classes"])
    opt = torch.optim.Adam(model.parameters(), lr=mcfg["lr"],
                           weight_decay=mcfg["weight_decay"])
    crit = torch.nn.CrossEntropyLoss()

    best = {"f1": 0.0, "epoch": 0, "state": None}  # yazarlarla aynı: best_f1=0, strict '>'
    t0 = time.perf_counter()
    for epoch in range(1, mcfg["epochs"] + 1):
        loss = train(model, opt, crit, data)
        f1, acc, prec, rec, auprc, auroc = val(model, data, get_auc=True)
        if f1 > best["f1"]:
            best = {"f1": float(f1), "epoch": epoch,
                    "state": {k: v.clone() for k, v in model.state_dict().items()}}
        if epoch % 100 == 0 or epoch == 1:
            print("epoch %4d  loss %.4f  val_f1 %.4f  best_val_f1 %.4f @%d" %
                  (epoch, float(loss), f1, best["f1"], best["epoch"]), flush=True)
    train_s = time.perf_counter() - t0

    last = evaluate(model, data)
    if best["state"] is None:  # val F1 hiç 0'ı geçmediyse
        print("UYARI: val F1 hiç > 0 olmadı, en iyi checkpoint = son epoch")
        best["state"] = {k: v.clone() for k, v in model.state_dict().items()}
        best["epoch"] = mcfg["epochs"]
    model.load_state_dict(best["state"])
    best_eval = evaluate(model, data)

    os.makedirs(args.out, exist_ok=True)
    stem = "%s_%s" % (args.model, os.path.splitext(args.data)[0])
    torch.save(best["state"], os.path.join(args.out, stem + ".pth"))
    result = {
        "model": args.model, "data": args.data, "seed": seed, "config": mcfg,
        "split_sizes": {"train": int(data.train_mask.sum()),
                        "valid": int(data.valid_mask.sum()),
                        "test": int(data.test_mask.sum())},
        "train_seconds": train_s,
        "seconds_per_epoch": train_s / mcfg["epochs"],
        "best_val_epoch": best["epoch"], "best_val_f1": best["f1"],
        "test_at_best_val_checkpoint": best_eval,
        "test_at_last_epoch": last,
        "env": {"python": platform.python_version(), "torch": torch.__version__,
                "torch_threads": torch.get_num_threads(), "cpu_count": os.cpu_count(),
                "machine": platform.machine()},
    }
    with open(os.path.join(args.out, stem + ".json"), "w") as f:
        json.dump(result, f, indent=2)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
