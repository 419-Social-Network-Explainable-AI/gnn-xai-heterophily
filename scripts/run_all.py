"""
Step 1.3.5: 80 eğitimin hepsini sırayla yapar (2 graf x 2 model x 2 split x 10 seed).
meta.json'ı olan koşuyu atlar, yarıda kalırsa tekrar çalıştırınca kaldığı yerden devam eder.

    cd /scripts
    python run_all.py
"""
import itertools
import os
import subprocess

from run_io import run_dir

for graph, model, split, seed in itertools.product(
        ["SG-Base", "SG-Heterophilic"], ["gin", "gcn"], ["disjoint", "fixed"], range(10)):
    if os.path.exists(os.path.join(run_dir(graph, model, split, seed), "meta.json")):
        continue
    print(f"--- {graph} {model} {split} seed{seed}", flush=True)
    subprocess.run(["python", "train.py", "--graph", graph, "--model", model,
                    "--split", split, "--seed", str(seed)], check=True)
