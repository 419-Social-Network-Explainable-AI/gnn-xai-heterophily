### B1: uv pip compile requirements.txt “No solution found” veriyor.
Kök neden: pgmpy hem ==0.1.11 hem ==0.1.17 olarak pinlenmiş.
Kanıt: 
``` bash
>> uv pip compile requirements.txt
error: No solution found when resolving dependencies
cause: Because you require pgmpy==0.1.11 and pgmpy==0.1.17, we can conclude that your requirements are unsatisfiable.
```

Doğrulama: “uv, Windows PowerShell’de 
Karar: 0.1.17'yi tuttum, 0.1.11 satırını sildim, gerekçe daha yeni bir versiyon olması ve dosyanın daha alt satırlarında yer alması.


### B2: `rdkit-pypi` ve `matplotlib` güncel python sürümlerinde hata veriyor.
Kök neden: rdkit-pypi ve matplotlib == 3.3.2'nin ortak çalışabildiği tek sürüm 3.8. O Yüzden proje python 3.8 ile yazılmalı.
Kanıt: matplotlib 3.3.2 Eylül 2020'da yayınlandı , Python 3.9'dan bir ay önce (Ekim 2020), o yüzden 3.9dan önceki modellerde çalışılmış olmalı.
``` bash
>> uv pip compile requirements.txt
error: No solution found when resolving dependencies
  cause: Because rdkit-pypi==2021.3.3 has no wheels with a matching Python ABI tag (e.g., `cp314`) and you require
         rdkit-pypi==2021.3.3, we can conclude that your requirements are unsatisfiable.

hint: You require CPython 3.14 (`cp314`), but we only found wheels for `rdkit-pypi` (v2021.3.3) with the following Python ABI tags: `cp36m`, `cp37m`, `cp38`, `cp39`
```

Doğrulama: “uv, Windows PowerShell’de” 
Karar: Python sürümünü 3.8 olarak sabitledim. Gelecek kütüphane iyileştirmelerinde

### B3: `torch-cluster` pip ile yüklerken arıza çıkarıyor,
Kök Neden, PyPI'da torch-cluster için wheel yok. sdist'i ise setup'ta arıza çıkarıyor.
Kanıt: uv pip compile requirements.txt
Karar: sonuna --find-links https://data.pyg.org/whl/torch-1.10.0+cpu.html ekleyerek wheel bulunmadığı zaman direkt torch'un sayfasında çekmek.

### B4: `torch-cluster, torch-spine, torch-geometric-temporal` kullanılmıyor.
Kök Neden: Gereksiz yere requirements.txt'ye eklenmiş
Kanıt: Repo'da 
``` bash
Get-ChildItem -Recurse -Include *.py | Select-String -Pattern "torch_cluster|torch_spline_conv|torch_geometric_temporal"
``` 
kodunu çalıştırmak boş döndürüyor.
Karar, requirements.txt'den bu üç gerekliliği çıkarmak.

### B5: `torch==1.10.2` PyPI'da CUDA'lı wheel'e çözülür
Kök Neden:  PyPI'daki 1.10.2 varsayılan olarak CUDA 10.2 derlemesi, büyük ve GPU'suz makinede gereksiz
Kanıt: 
```bash
uv pip compile requirements/legacy.in.txt --python-version 3.8 --python-platform linux --find-links https://data.pyg.org/whl/torch-1.10.0+cpu.html --extra-index-url https://download.pytorch.org/whl/cpu --index-strategy unsafe-best-match -o requirements/legacy.lock.txt
```
Karar: CPU torch seçildi: konteyner arkadaşlarla paylaşılacak, GPU'suz çalışsın, imaj küçük kalsın, Step 1 modelleri küçük.


### B6: `torch-geometric-temporal==0.29` ile `scipy==1.6.3` çelişir | temporal 0.29 `scipy==1.5.4` ister, requirements `scipy==1.6.3`
Kök Neden: requirements.txt'nin düzgün yazılmamış olması.
Kanıt: 
```bash
Because torch-geometric-temporal==0.29 depends on scipy==1.5.4 and you require scipy==1.6.3, we can conclude that your requirements and torch-geometric-temporal==0.29 are incompatible.
```
Karar: Bir önceki silme kararı  ile ortadan kalkması beklenir.

### B7: `sklearn==0.0` satırı requirements.txt'de gereksiz.
Kök Neden: sklearn==0.0, PyPI’da scikit-learn’in eski takma adı olan boş bir paket.
Kanıt: requirements.txt
Karar: sklearn==0.0 kaldırıldı.

### B8: `tensorboardX` ve `torch` paketleri docker içinde import edilemiyor.
Kök Neden: Matplotlib alt gereklilik olarak pillow'u, ipdb ise setuptools'u gerektiriyor ancak pinsiz istedikleri için PyPI'dan çekilen en güncel sürümleri sırasıyla tensorboardX ve torch'un import satırlarında arıza çıkarıyor
Kanıt: docker içinde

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
çalıştırın.

Karar: legacy.in.txt'nin sonuna 
```bash
setuptools<70
pillow<10
```
eklendi.

### B9: tensorboardX 2.3 + protobuf 5 çalışmıyor, tensorboardX kullanılmadığı için çıkarıldı.
Kök Neden: Eski tensorboardX 2.3'ün önceden üretilmiş _pb2.py dosyaları, protobuf 5.x ile çalışmıyor
Kanıt: Üstteki betik
Karar: tensorboardX zaten kullanılmadığı için çıkarıldı.