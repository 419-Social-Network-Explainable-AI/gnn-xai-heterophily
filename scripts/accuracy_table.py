"""
Step 1.3.6: 80 koşunun accuracy'lerini özetler.

    cd /scripts
    python accuracy_table.py

Çıktı: /results/accuracy.csv ve /results/accuracy.md (tablolar docs/step-1.3.md'ye kopyalanır).
"""
import csv
import itertools
import os

import numpy as np
from scipy import stats

from run_io import load_run, run_dir
from sg_load import load_split_masks

GRAPHS, MODELS, SPLITS, SEEDS = ["SG-Base", "SG-Heterophilic"], ["gin", "gcn"], ["disjoint", "fixed"], range(10)
OUT = "/results"


def mean_ci(values):
    """Ortalama ve %95 güven aralığının yarı genişliği (t dağılımı)."""
    values = np.asarray(values, dtype=float)
    half = stats.t.ppf(0.975, df=len(values) - 1) * values.std(ddof=1) / np.sqrt(len(values))
    return values.mean(), half


def load_all():
    """{(graf, model, split): [meta, ...] (seed sırasıyla)}. Eksik koşu varsa hepsini sayıp hata verir."""
    missing = [run_dir(*key) for key in itertools.product(GRAPHS, MODELS, SPLITS, SEEDS)
               if not os.path.exists(os.path.join(run_dir(*key), "meta.json"))]
    if missing:
        raise SystemExit(f"{len(missing)} koşu eksik:\n" + "\n".join(missing))
    runs, baseline = {}, {}
    for graph, model, split in itertools.product(GRAPHS, MODELS, SPLITS):
        metas = []
        for seed in SEEDS:
            _, meta, predictions = load_run(run_dir(graph, model, split, seed))
            metas.append(meta)
        runs[graph, model, split] = metas
        # Çoğunluk tabanı: test grubunda en sık sınıfın oranı (etiketler ve split seed'den bağımsız).
        y = predictions["y"].numpy()
        test = load_split_masks(f"/splits/{split}.npz", len(y))["test"].numpy()
        baseline[graph, split] = max(np.mean(y[test] == c) for c in np.unique(y[test]))
    return runs, baseline


def summarize(runs, baseline):
    rows = []

    def add(table, graph, model, split, quantity, values, p=None, ties=None):
        mean, half = mean_ci(values)
        rows.append({"table": table, "graph": graph, "model": model, "split": split, "quantity": quantity,
                     "mean": mean, "ci_low": mean - half, "ci_high": mean + half,
                     "wilcoxon_p": p, "zero_diffs": ties})

    # 1. Her kombinasyon için accuracy
    for (graph, model, split), metas in runs.items():
        for group in ["train", "valid", "test"] + (["clean_test"] if split == "fixed" else []):
            add("accuracy", graph, model, split, group, [m["accuracy"][group] for m in metas])

    # 2. İki graf arasındaki fark, seed seed eşleştirilmiş (aynı seed iki grafta aynı başlangıç ağırlıkları)
    for model, split in itertools.product(MODELS, SPLITS):
        base = np.array([m["accuracy"]["test"] for m in runs["SG-Base", model, split]])
        het = np.array([m["accuracy"]["test"] for m in runs["SG-Heterophilic", model, split]])
        diff = het - base
        zeros = int(np.sum(diff == 0))
        p = 1.0 if zeros == len(diff) else stats.wilcoxon(diff).pvalue  # sıfır farklar testten düşer
        add("graph_diff", "Het-Base", model, split, "test", diff, p, zeros)

    # 3. Çakışmanın etkisi: aynı model, tüm test ile temiz test arasındaki fark
    for graph, model in itertools.product(GRAPHS, MODELS):
        metas = runs[graph, model, "fixed"]
        add("overlap", graph, model, "fixed", "test-clean_test",
            [m["accuracy"]["test"] - m["accuracy"]["clean_test"] for m in metas])

    # 4. Çoğunluk tabanı
    for (graph, split), value in baseline.items():
        rows.append({"table": "baseline", "graph": graph, "model": "", "split": split, "quantity": "test",
                     "mean": value, "ci_low": "", "ci_high": "", "wilcoxon_p": "", "zero_diffs": ""})
    return rows


def fmt(row, digits=3):
    return f"{row['mean']:.{digits}f} [{row['ci_low']:.{digits}f}, {row['ci_high']:.{digits}f}]"


def markdown(rows):
    pick = lambda **kw: [r for r in rows if all(r[k] == v for k, v in kw.items())]
    out = ["Accuracy: ortalama [%95 güven aralığı], 10 seed. Çoğunluk tabanı: test grubunda en sık sınıfın oranı.", "",
           "| Graf | Model | Split | Train | Valid | Test | Temiz test | Çoğunluk tabanı |", "|---|---|---|---|---|---|---|---|"]
    for graph, model, split in itertools.product(GRAPHS, MODELS, SPLITS):
        cells = {r["quantity"]: fmt(r) for r in pick(table="accuracy", graph=graph, model=model, split=split)}
        base = pick(table="baseline", graph=graph, split=split)[0]["mean"]
        out.append(f"| {graph} | {model.upper()} | {split} | {cells['train']} | {cells['valid']} | {cells['test']} | "
                   f"{cells.get('clean_test', '-')} | {base:.3f} |")
    out += ["", "İki graf arasındaki test accuracy farkı (SG-Heterophilic eksi SG-Base), seed seed eşleştirilmiş:", "",
            "| Model | Split | Fark [%95 GA] | Wilcoxon p | Farkı 0 olan seed |", "|---|---|---|---|---|"]
    for r in pick(table="graph_diff"):
        out.append(f"| {r['model'].upper()} | {r['split']} | {fmt(r, 4)} | {r['wilcoxon_p']:.3f} | {r['zero_diffs']}/10 |")
    out += ["", "Fixed split'te çakışmanın etkisi (tüm test eksi temiz test, aynı model):", "",
            "| Graf | Model | Fark [%95 GA] |", "|---|---|---|"]
    for r in pick(table="overlap"):
        out.append(f"| {r['graph']} | {r['model'].upper()} | {fmt(r, 4)} |")
    return "\n".join(out) + "\n"


def main():
    rows = summarize(*load_all())
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "accuracy.csv"), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    text = markdown(rows)
    with open(os.path.join(OUT, "accuracy.md"), "w", encoding="utf-8") as f:
        f.write(text)
    print(text)


if __name__ == "__main__":
    main()
