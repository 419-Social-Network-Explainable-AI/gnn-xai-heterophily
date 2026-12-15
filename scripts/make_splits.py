"""
Step 1.3.2: disjoint ve fixed split dosyalarını üretir ve kontrol eder.
Çalıştırma (container içinde): cd /scripts && python make_splits.py
"""
import os
import random
import numpy as np
import torch
from sklearn.model_selection import train_test_split
from sg_load import load_sg, load_split_masks, NAMES

SPLIT_DIR = "/splits"
SEED = 42  # disjoint split için; GraphXAI'nin 1234'ünden bilerek farklı
GROUPS = ("train", "valid", "test")


def to_index(mask):
    return np.flatnonzero(mask.numpy()).astype(np.int64)


def fixed_split(d):
    """.pt içindeki grupları olduğu gibi alır, temiz testi ekler."""
    split = {g: to_index(d[g + "_mask"]) for g in GROUPS}
    split["clean_test"] = to_index(d.test_mask & ~d.train_mask)
    return split


def disjoint_split(y, seed=SEED):
    """Stratified 70/5/25: önce %70 train, sonra kalanı 5:25 oranında valid/test."""
    y = y.numpy()
    train, rest = train_test_split(
        np.arange(len(y)), test_size=0.30, random_state=seed, stratify=y)
    valid, test = train_test_split(
        rest, test_size=25 / 30, random_state=seed, stratify=y[rest])
    return {"train": np.sort(train), "valid": np.sort(valid), "test": np.sort(test)}


def reproduces_graphxai(d):
    """shape_graph.py:220-223'ü tekrar çalıştırıp .pt'deki mask'lerle karşılaştırır (B11)."""
    nodes = list(range(d.num_nodes))
    random.seed(1234)
    # Örnekleme sırası orijinal kodla aynı olmalı: train, test, valid
    for group, ratio in (("train", 0.7), ("test", 0.25), ("valid", 0.05)):
        chosen = set(random.sample(nodes, int(d.num_nodes * ratio)))
        mask = torch.tensor([i in chosen for i in nodes], dtype=torch.bool)
        if not torch.equal(mask, d[group + "_mask"]):
            return False
    return True


def check(ok, message):
    print("[{}] {}".format("OK" if ok else "HATA", message))
    if not ok:
        raise SystemExit("Kontrol başarısız: " + message)


def main():
    graphs = {name: load_sg(name)[1] for name in NAMES}
    base, het = graphs[NAMES[0]], graphs[NAMES[1]]
    n = base.num_nodes

    # Tek split dosyası iki grafta da kullanılabilir mi?
    same = torch.equal(base.y, het.y) and all(
        torch.equal(base[g + "_mask"], het[g + "_mask"]) for g in GROUPS)
    check(same, "SG-Base ve SG-Heterophilic'te y ve fixed mask'ler aynı")

    for name, d in graphs.items():
        check(reproduces_graphxai(d), "B11: GraphXAI split'i yeniden üretildi ({})".format(name))

    os.makedirs(SPLIT_DIR, exist_ok=True)
    fixed_path = os.path.join(SPLIT_DIR, "fixed.npz")
    disjoint_path = os.path.join(SPLIT_DIR, "disjoint.npz")
    np.savez(fixed_path, **fixed_split(base))
    np.savez(disjoint_path, seed=SEED, **disjoint_split(base.y))

    # Kontroller diske yazılan dosyalar üzerinden yapılır
    disjoint = load_split_masks(disjoint_path, n)
    fixed = load_split_masks(fixed_path, n)

    print("\nDisjoint (seed={})".format(SEED))
    membership = sum(disjoint[g].int() for g in GROUPS)
    check(bool((membership == 1).all()), "her node tam olarak bir grupta")
    overall = (base.y == 0).float().mean().item()
    print("  tüm graf: class 0 = {:.2%}".format(overall))
    for g in GROUPS:
        ratio = (base.y[disjoint[g]] == 0).float().mean().item()
        print("  {}: {} node, class 0 = {:.2%}".format(g, int(disjoint[g].sum()), ratio))
        check(abs(ratio - overall) <= 0.01, g + " class 0 oranı farkı en fazla 1 puan")

    print("\nFixed")
    for g in GROUPS:
        check(torch.equal(fixed[g], base[g + "_mask"]), g + " .pt ile birebir aynı")
        print("  {}: {} node".format(g, int(fixed[g].sum())))
    clean = fixed["clean_test"]
    print("  clean_test (test - train): {} node".format(int(clean.sum())))
    print("  clean_test içinde valid'de de olan: {} node".format(int((clean & fixed["valid"]).sum())))


if __name__ == "__main__":
    main()