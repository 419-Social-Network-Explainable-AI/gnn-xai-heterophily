# Kırılma Günlüğü (BREAKS)

### B1: `uv pip compile requirements.txt` "No solution found" veriyor.

**Kök neden:** pgmpy hem `==0.1.11` hem `==0.1.17` olarak pinlenmiş.

**Kanıt:**

```bash
>> uv pip compile requirements.txt
error: No solution found when resolving dependencies
cause: Because you require pgmpy==0.1.11 and pgmpy==0.1.17, we can conclude that your requirements are unsatisfiable.
```

**Doğrulama:** uv, Windows PowerShell, 19 Kasım 2026.

**Karar:** 0.1.17 tutuldu, 0.1.11 satırı silindi. Gerekçe: daha yeni bir sürüm olması ve dosyanın daha alt satırlarında yer alması.

---

### B2: `rdkit-pypi` ve `matplotlib` güncel Python sürümlerinde hata veriyor.

**Kök neden:** rdkit-pypi ve matplotlib==3.3.2'nin ortak çalışabildiği tek sürüm 3.8. O yüzden proje Python 3.8 ile yazılmalı.

**Kanıt:** matplotlib 3.3.2 Eylül 2020'de yayınlandı, Python 3.9'dan (Ekim 2020) bir ay önce. Bu yüzden 3.9'dan önceki sürümlerle çalışılmış olmalı.

```bash
>> uv pip compile requirements.txt
error: No solution found when resolving dependencies
  cause: Because rdkit-pypi==2021.3.3 has no wheels with a matching Python ABI tag (e.g., `cp314`) and you require
         rdkit-pypi==2021.3.3, we can conclude that your requirements are unsatisfiable.

hint: You require CPython 3.14 (`cp314`), but we only found wheels for `rdkit-pypi` (v2021.3.3) with the following Python ABI tags: `cp36m`, `cp37m`, `cp38`, `cp39`
```

**Doğrulama:** uv, Windows PowerShell.

**Karar:** Python sürümü 3.8 olarak sabitlendi.

---

### B3: `torch-cluster` pip ile yüklerken arıza çıkarıyor.

**Kök neden:** PyPI'da torch-cluster için wheel yok. sdist'i ise setup aşamasında arıza çıkarıyor.

**Kanıt:**

```bash
uv pip compile requirements.txt
```

**Karar:** Komutun sonuna `--find-links https://data.pyg.org/whl/torch-1.10.0+cpu.html` eklenerek wheel PyPI'da bulunmadığında doğrudan PyG'nin sayfasından çekilir.

---

### B4: `torch-cluster`, `torch-spline-conv`, `torch-geometric-temporal` kullanılmıyor.

**Kök neden:** Gereksiz yere requirements.txt'ye eklenmiş.

**Kanıt:** Repoda şu komutu çalıştırmak boş çıktı döndürüyor:

```bash
Get-ChildItem -Recurse -Include *.py | Select-String -Pattern "torch_cluster|torch_spline_conv|torch_geometric_temporal"
```

**Karar:** requirements.txt'den bu üç paket çıkarıldı.

---

### B5: `torch==1.10.2` PyPI'da CUDA'lı wheel'e çözülür.

**Kök neden:** PyPI'daki 1.10.2 varsayılan olarak CUDA 10.2 derlemesi, büyük ve GPU'suz makinede gereksiz.

**Kanıt:**

```bash
uv pip compile requirements/legacy.in.txt --python-version 3.8 --python-platform linux --find-links https://data.pyg.org/whl/torch-1.10.0+cpu.html --extra-index-url https://download.pytorch.org/whl/cpu --index-strategy unsafe-best-match -o requirements/legacy.lock.txt
```

**Karar:** CPU torch seçildi. Konteyner arkadaşlarla paylaşılacak, GPU'suz çalışsın, imaj küçük kalsın, Step 1 modelleri küçük.

---

### B6: `torch-geometric-temporal==0.29` ile `scipy==1.6.3` çelişir.

**Kök neden:** temporal 0.29 `scipy==1.5.4` ister, requirements ise `scipy==1.6.3` pinlemiş. requirements.txt düzgün yazılmamış.

**Kanıt:**

```bash
Because torch-geometric-temporal==0.29 depends on scipy==1.5.4 and you require scipy==1.6.3, we can conclude that your requirements and torch-geometric-temporal==0.29 are incompatible.
```

**Karar:** B4'teki silme kararıyla ortadan kalkması beklenir.

---

### B7: `sklearn==0.0` satırı requirements.txt'de gereksiz.

**Kök neden:** `sklearn==0.0`, PyPI'da scikit-learn'ün eski takma adı olan boş bir paket.

**Kanıt:** requirements.txt

**Karar:** `sklearn==0.0` kaldırıldı.

---

### B8: `tensorboardX` ve `torch` paketleri Docker içinde import edilemiyor.

**Kök neden:** matplotlib alt gereklilik olarak pillow'u, ipdb ise setuptools'u pinsiz istiyor. PyPI'dan çekilen en güncel sürümler sırasıyla tensorboardX ve torch'un import satırlarında arıza çıkarıyor.

**Kanıt:** Docker içinde şu betiği çalıştırın:

```bash
python - <<'EOF'
import importlib, traceback
mods = ["numpy","scipy","pandas","sklearn","matplotlib","networkx","torch",
        "torch_scatter","torch_sparse","torch_geometric","rdkit","pgmpy",
        "graphlime","tensorboardX","ipdb"]
for m in mods:
    try:
        mod = importlib.import_module(m)
        print("OK  ", m, getattr(mod, "__version__", ""))
    except Exception:
        print("FAIL", m)
        traceback.print_exc()
EOF
```

**Karar:** `legacy.in.txt`'nin sonuna şu iki kısıt eklendi:

```bash
setuptools<70
pillow<10
```

---

### B9: `tensorboardX` 2.3 ile protobuf 5 çalışmıyor.

**Kök neden:** Eski tensorboardX 2.3'ün önceden üretilmiş `_pb2.py` dosyaları protobuf 5.x ile çalışmıyor.

**Kanıt:** B8'deki betik.

**Karar:** tensorboardX zaten kullanılmadığı için çıkarıldı.

### B10: Hazır ShapeGGen dosyaları güncel `GraphXAI\data\ShapeGraph` yüklenmiyor (HarvardDataverse'den indirilenler dahil.)
**Kök neden** .pickle dosyaları kaydedildikten sonra, kaydedilen class'ın ismi ShapeGraph'tan ShapeGGen olarak değiştirilmiş. Bu sebeple torch içerisindeki loader ile okuyamıyor.

**Kanıt** `git log -S "class ShapeGraph"` → `09a57d09` adı değiştiren commit. Bkz: `scripts\b10_diagnose.py` ve `scripts\b10_load_test.py`

**Karar** Yüklemeden önce alias: `sg.ShapeGraph = sg.ShapeGGen`.

**Ayrıca** SG_small'da explanations None, sebebi bilinmiyor.

### B11: ShapeGGen'in sabit split'inde train, valid ve test çakışıyor (label leakage)
**Kök neden** `ShapeGGen.__init__` split'leri üç bağımsız `random.sample` çağrısıyla üretiyor. Train'e düşen node'lar test ve valid örneklemesinden çıkarılmıyor.

**Kanıt** `check_split.py` çıktısı. SG-Base ve SG-Heterophilic'te mask'ler birebir aynı, o yüzden sayılar iki graf için de geçerli (13.150 node):

- train ∩ test = 2.314
- train ∩ valid = 429
- test ∩ valid = 175
- hiçbir grupta olmayan = 2.800

Kök nedeni doğrulamak için GraphXAI'nin split kodu bir kez yeniden çalıştırıldı (`make_splits.py`'nin eski sürümü, commit `7f0e70d`, `reproduces_graphxai`): `random.seed(1234)`, ardından sırayla `train` (0.70), `test` (0.25) ve `valid` (0.05) örneklemesi. Sonuç `.pt` içindeki mask'lerle birebir eşleşti:

| Veri seti (`n = 13.150`) | `train_mask` | `test_mask` | `valid_mask` |
| --- | --- | --- | --- |
| `SG-Base.pt` | `True` | `True` | `True` |
| `SG-Heterophilic.pt` | `True` | `True` | `True` |

**Karar** İki split stratejisi `splits/` altında ayrı `.npz` dosyalarına kaydedilir (`scripts/make_splits.py`):
- **`splits/disjoint.npz`:** `seed=42` ile iki aşamalı stratified `train_test_split` (%70 train = 9.205, kalan %30'un 5:25'i valid = 657 / test = 3.288). Gruplar ayrık, tüm 13.150 node tek bir grupta ve sınıf 0 oranı ~%33,32–33,33 ile korunmuş durumda.
- **`splits/fixed.npz`:** `.pt` içindeki sabit maskeleri (`train`: 9.205, `valid`: 657, `test`: 3.287) olduğu gibi içerir.
- **Temiz test:** fixed split'te test grubunda olup ne train'de ne valid'de olan 917 node. Dosyada kayıtlı değil, `sg_load.py` içindeki `clean_test_mask` hesaplıyor. Valid de çıkarılıyor, çünkü saklanan model validation skoruna göre seçiliyor.

### Henüz çözülmemiş (ufak) hatalar

**I1** PyTorch 2.6'da torch.load'ın default'unu weights_only=True yaptı. bu da `GraphXAI\graphxai\datasets\load_synthetic.py` classında `torch_load`'un SG graflarını kabul etmemesi demek. Container torch 1.10.2 kullandığı için bizim repoda sorun yok, ancak 2.6 veya sonrasına geçilirse `weights_only=False` yapılmalı.

**I2** 