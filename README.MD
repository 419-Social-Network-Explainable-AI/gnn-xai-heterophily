# GNN Explainer Faithfulness under Heterophily


Bu depo şu an **Step 1.2 (ortam)** aşamasında: makalenin hazır ShapeGGen grafları analiz edildi (1.2). Bulgular: [docs/step-1.2.md](docs/step-1.2.md)

## Gereksinimler

- Docker Desktop (Windows'ta WSL2 ile). Kontrol: `docker run --rm hello-world`
- x86_64 (amd64) işlemci. Apple Silicon (arm64) makinelerde bu imaj denenmedi, PyG wheel'leri uymayabilir.

## Kurulum

1. GraphXAI'yi proje köküne klonla:

   ```bash
   git clone https://github.com/mims-harvard/GraphXAI.git
   ```

2. İmajı build et (ilk seferde birkaç dakika sürer):

   ```bash
   docker build -t gnnxai:legacy .
   ```

3. Konteynere gir. GraphXAI klasörü `/app` olarak bağlanır.

   PowerShell (proje kökünden):

   ```powershell
   docker run --rm -it -v ${PWD}/GraphXAI:/app gnnxai:legacy bash
   ```

   Linux / macOS:

   ```bash
   docker run --rm -it -v "$(pwd)/GraphXAI":/app gnnxai:legacy bash
   ```

   Aşağıdaki testler **konteynerin içinde** (`root@...:/app#` satırında) çalıştırılır, Windows PowerShell'de çalışmaz.

## Test 1: Bağımlılıklar yükleniyor mu?

Konteynerin içinde yapıştır:

```bash
python - <<'EOF'
import importlib, traceback
mods = ["numpy","scipy","pandas","sklearn","matplotlib","networkx","torch",
        "torch_scatter","torch_sparse","torch_geometric","rdkit","pgmpy",
        "graphlime","ipdb"]
for m in mods:
    try:
        mod = importlib.import_module(m)
        print("OK  ", m, getattr(mod, "__version__", ""))
    except Exception:
        print("FAIL", m)
        traceback.print_exc()
EOF
```

Beklenen çıktı: 14 satırın hepsi `OK`.

```
OK   numpy 1.20.2
OK   scipy 1.6.3
OK   pandas 1.1.3
OK   sklearn 1.3.2
OK   matplotlib 3.3.2
OK   networkx 2.5
OK   torch 1.10.2+cpu
OK   torch_scatter 2.0.9
OK   torch_sparse 0.6.12
OK   torch_geometric 2.0.1
OK   rdkit 2021.03.3
OK   pgmpy 0.1.17
OK   graphlime 1.2.0
OK   ipdb
```

## Test 2: GraphXAI'nin bütün alt modülleri yükleniyor mu?

Konteynerin içinde yapıştır:

```bash
python - <<'EOF'
import importlib, pkgutil, graphxai
ok, fail = [], []
def on_err(name):
    fail.append((name, "paket import edilemedi"))
for m in pkgutil.walk_packages(graphxai.__path__, "graphxai.", onerror=on_err):
    try:
        importlib.import_module(m.name)
        ok.append(m.name)
    except Exception as e:
        fail.append((m.name, repr(e)))
print(len(ok), "OK,", len(fail), "FAIL")
for n, e in fail:
    print("FAIL", n, "->", e)
EOF
```

Beklenen çıktı: `83 OK, 0 FAIL`

Not: Bu test yalnızca `graphxai/` paketini kapsar. `formal/` ve `test_scripts/` altındaki betikler taranmaz.

## Test 3: Smoke Test, kod çalışıyor mu?
```bash
python - <<'EOF'
import json, platform, random, time, traceback
import numpy as np
import torch

SEED = 912
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
device = "cuda" if torch.cuda.is_available() else "cpu"


def step_import(ctx):
    from graphxai.datasets.shape_graph import ShapeGGen
    from graphxai.gnn_models.node_classification.testing import GIN_3layer_basic
    from graphxai.explainers import RandomExplainer, GNNExplainer
    ctx.update(ShapeGGen=ShapeGGen, GIN=GIN_3layer_basic,
            Random=RandomExplainer, GNNEx=GNNExplainer)


def step_make_graph(ctx):
    bah = ctx["ShapeGGen"](model_layers=3, shape="house", num_subgraphs=10, seed=SEED)
    data = bah.get_graph(use_fixed_split=True)
    n = data.x.shape[0]
    assert data.y.shape[0] == n, "x ve y dugum sayilari farkli"
    assert data.edge_index.shape[0] == 2, "edge_index sekli [2, m] degil"
    assert data.train_mask.sum() > 0 and data.test_mask.sum() > 0, "bos train/test maskesi"
    assert data.y.unique().numel() >= 2, "tek sinif var"
    assert len(bah.explanations) == n, "ground-truth aciklama sayisi dugum sayisina esit degil"
    ctx["bah"], ctx["data"] = bah, data
    ctx["info"]["graph"] = {
        "nodes": n, "edges": int(data.edge_index.shape[1]), "features": int(data.x.shape[1]),
        "class_counts": {int(c): int((data.y == c).sum()) for c in data.y.unique()},
        "train": int(data.train_mask.sum()), "test": int(data.test_mask.sum()),
    }


def step_train_model(ctx):
    data = ctx["data"]
    x, ei, y = data.x.to(device), data.edge_index.to(device), data.y.to(device)
    tr, te = data.train_mask.to(device), data.test_mask.to(device)
    model = ctx["GIN"](16, input_feat=x.shape[1], classes=int(y.unique().numel())).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    loss_fn = torch.nn.CrossEntropyLoss()
    model.train()
    for _ in range(200):
        opt.zero_grad()
        loss = loss_fn(model(x, ei)[tr], y[tr])
        loss.backward()
        opt.step()
    model.eval()
    with torch.no_grad():
        pred = model(x, ei).argmax(dim=1)
    acc = (pred[te] == y[te]).float().mean().item()
    majority = max(float((y[te] == c).float().mean()) for c in y.unique())
    assert 0.0 <= acc <= 1.0, "dogruluk 0-1 araligi disinda"
    ctx.update(model=model, pred=pred, x=x, ei=ei, y=y, te=te)
    ctx["info"]["model"] = {"test_acc": round(acc, 3), "majority_baseline": round(majority, 3)}


def _check_exp(exp):
    assert isinstance(exp.node_imp, torch.Tensor), "node_imp tensor degil"
    assert isinstance(exp.edge_imp, torch.Tensor), "edge_imp tensor degil"
    return {"node_imp": list(exp.node_imp.shape), "edge_imp": list(exp.edge_imp.shape),
            "feature_imp": None if exp.feature_imp is None else list(exp.feature_imp.shape)}


def step_explain_random(ctx):
    cand = (ctx["te"] & (ctx["pred"] == ctx["y"])).nonzero(as_tuple=True)[0]
    assert len(cand) > 0, "test kumesinde dogru siniflanan dugum yok"
    ctx["node_idx"] = int(cand[0])
    exp = ctx["Random"](ctx["model"]).get_explanation_node(
        node_idx=ctx["node_idx"], x=ctx["x"], edge_index=ctx["ei"])
    ctx["info"]["random"] = _check_exp(exp)


def step_explain_gnnexplainer(ctx):
    exp = ctx["GNNEx"](ctx["model"]).get_explanation_node(
        node_idx=ctx["node_idx"], x=ctx["x"], edge_index=ctx["ei"])
    ctx["info"]["gnnexplainer"] = _check_exp(exp)


STEPS = [("import", step_import), ("make_graph", step_make_graph),
        ("train_model", step_train_model), ("explain_random", step_explain_random),
        ("explain_gnnexplainer", step_explain_gnnexplainer)]

import torch_geometric
report = {"stack": {"python": platform.python_version(), "torch": torch.__version__,
                    "torch_geometric": torch_geometric.__version__, "device": device},
        "steps": []}
ctx = {"info": {}}
ok = True
for name, fn in STEPS:
    t0 = time.time()
    try:
        fn(ctx); status, detail = "PASS", ""
    except Exception:
        status, detail = "FAIL", traceback.format_exc()
    report["steps"].append({"step": name, "status": status,
                            "seconds": round(time.time() - t0, 2), "detail": detail})
    print(f"[{status}] {name}")
    if status == "FAIL":
        print(detail); ok = False
        break
report["info"] = ctx["info"]
print(json.dumps(report, indent=2))
print("SMOKE TEST:", "PASS" if ok else "FAIL")
EOF
```
Beklenen: beş satır [PASS], sonra bir JSON raporu (yığın sürümleri, graf boyutları, test doğruluğu, açıklama şekilleri), en sonda SMOKE TEST: PASS

PS: Henüz bu betiğin ne işe yaradığını tam anlamış değilim. Sizlerle erken paylaşmak adına ilerleyen sürece bırakıyorum. 

## Veri: hazır ShapeGGen grafları (Step 1.2)

Makalenin kullandığı grafları Harvard Dataverse'den indir: https://doi.org/10.7910/DVN/KULOS8

`SG-Base.pt` ve `SG-Heterophilic.pt` dosyalarını şuraya koy:

```
GraphXAI/data/ShapeGraph/SG-Base.pt
GraphXAI/data/ShapeGraph/SG-Heterophilic.pt
```

Veri dosyaları git'e girmez (`.gitignore`).

## Step 1.2 script'lerini çalıştırmak

Artık sadece GraphXAI klasörünü değil; çalıştırmak için scriptleri, bu scriptlerin erişebilmesi için GraphXAI içerisindeki data klasörünü ve oluşturulan tablo ve grafikleri içine kaydedebilmesi için de /docs klasörünü de konteynıra bağlıyoruz. Güncellenen docker komutu için PowerShell (proje kökünden):

```powershell
docker run --rm -it -v ${PWD}/GraphXAI:/app -v ${PWD}/GraphXAI/data:/data -v ${PWD}/scripts:/scripts -v ${PWD}/docs:/docs -e PYTHONPATH=/app gnnxai:legacy
```

Konteynerin içinde:

```bash
cd /scripts
python check_split.py
python check_sg.py
python label_homophily.py
python feature_homophily.py
```

Script'ler pickle'ları yüklemek için `sg_load.py`'yi kullanır (B10).

Verilerin bulunduğu klasöre konteynır içinde erişmek için:
```bash
cd /data
```

## Notlar

- **Lock dosyasını elle düzenleme.** `requirements/legacy.in.txt`'yi düzenleyip yeniden üret:

```bash
  uv pip compile requirements/legacy.in.txt --python-version 3.8 --python-platform linux --find-links https://data.pyg.org/whl/torch-1.10.0+cpu.html --extra-index-url https://download.pytorch.org/whl/cpu --index-strategy unsafe-best-match -o requirements/legacy.lock.txt
```
- Bulunan kırılmalar ve kanıtları: [docs/BREAKS.md](docs/BREAKS.md)

## Step 1.3 script'lerini çalıştırmak

Step 1.2 komutuna `/configs`, `/results` ve `/splits` bağlamaları eklenir (PowerShell, proje kökünden):

```powershell
docker run --rm -it -v ${PWD}/GraphXAI:/app -v ${PWD}/GraphXAI/data:/data -v ${PWD}/scripts:/scripts -v ${PWD}/configs:/configs -v ${PWD}/results:/results -v ${PWD}/docs:/docs -v ${PWD}/splits:/splits -e PYTHONPATH=/app gnnxai:legacy
```

Konteynerin içinde:

```bash
cd /scripts
python make_splits.py                      # splits/disjoint.npz ve splits/fixed.npz dosyalarını üretir, kontrol eder
python train_sg.py --model gin --seed 123123     # model ayarları: configs/models.yaml
```

Çıktı `results/step-1.3/gin_SG-Base.json` olarak yazılır (1.3.1'in kontrol koşusu). Ayarların kaynakları ve çelişkiler: `docs/step-1.3.md`.

### Tek bir modeli eğitmek (1.3.3)

Docker komutuna `-v ${PWD}/runs:/runs` eklenir. Konteynerin içinde:

```bash
cd /scripts
python train.py --graph SG-Base --model gin --split disjoint --seed 3   # graf: SG-Base / SG-Heterophilic, model: gin / gcn, split: disjoint / fixed
python -m unittest test_run_io -v                                        # kayıt formatının testi, veri gerektirmez
```

Çıktı `runs/SG-Base/gin/disjoint/seed3/` klasörüne yazılır ([docs/run-format.md](docs/run-format.md)). Deneme koşularını commit'leme, `runs/` yalnızca 1.3.5 bitince commit'lenir.

### Bütün modelleri eğitmek (1.3.5)

Docker komutu 1.3.3'teki gibi. Konteynerin içinde:

```bash
cd /scripts
python run_all.py              # 80 eğitim, yaklaşık 1,5 saat. Yarıda kalırsa tekrar çalıştır, bitenleri atlar
python check_init_weights.py   # aynı seed iki grafta aynı başlangıcı veriyor mu
python check_repro.py          # rastgele 4 eğitimi tekrarlayıp runs/'la karşılaştırır
```

Sonuçlar ve kontroller: `docs/step-1.3.md`.

### Accuracy tabloları (1.3.6)

Docker komutuna `-v ${PWD}/results:/results` eklenir. Konteynerin içinde:

```bash
cd /scripts
python accuracy_table.py              # results/accuracy.csv ve results/accuracy.md
python -m unittest test_accuracy_table -v
```

Tablolar ve yorumu: `docs/step-1.3.md`, 1.3.6 bölümü.
