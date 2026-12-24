"""
Step 1.3.5: 80 eğitimin hepsini sırayla yapar (2 graf x 2 model x 2 split x 10 seed).
meta.json'ı olan koşuyu atlar, yarıda kalırsa tekrar çalıştırınca kaldığı yerden devam eder.
Hata veren eğitimde durmaz, en sonda özet yazar.

    cd /scripts
    python run_all.py
"""
import itertools
import os
import subprocess

from run_io import run_dir

done, skipped, failed = [], [], []

for graph, model, split, seed in itertools.product(
        ["SG-Base", "SG-Heterophilic"], ["gin", "gcn"], ["disjoint", "fixed"], range(10)):
    name = f"{graph} {model} {split} seed{seed}"
    if os.path.exists(os.path.join(run_dir(graph, model, split, seed), "meta.json")):
        skipped.append(name)
        continue
    print(f"--- {name}", flush=True)
    result = subprocess.run(["python", "train.py", "--graph", graph, "--model", model,
                             "--split", split, "--seed", str(seed)], stderr=subprocess.PIPE, text=True)
    if result.returncode == 0:
        done.append(name)
    else:
        print(result.stderr, flush=True)
        failed.append(f"{name}: {(result.stderr.strip() or 'mesaj yok').splitlines()[-1]}")

print(f"\nÖzet: {len(done)} başarılı, {len(skipped)} atlandı (önceden tamam), {len(failed)} hatalı")
for name in done:
    print("başarılı:", name)
for name in failed:
    print("HATALI:", name)
raise SystemExit(1 if failed else 0)
