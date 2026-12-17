# Koşu formatı (run format)

Bir eğitimin (bir "koşunun") çıktıları burada anlatılan formatla kaydedilir. 1.3'teki eğitim bu formatta yazar; 1.4 (açıklayıcılar), 1.5 (metrikler), 1.6 (sonuç tablosu) ve Step 2 bu formattan okur.

**Kural:** kimse koşu dosyalarını doğrudan açmaz. Kaydetme `scripts/run_io.py` içindeki `save_run`, yükleme `load_run` ile yapılır. Format değişirse yalnızca bu dosya değişir.

```python
from run_io import load_run, run_dir

model, meta, predictions = load_run(run_dir("SG-Base", "gin", "disjoint", 3))
```

## Klasör yapısı

```
runs/<graf>/<model türü>/<split>/seed<N>/
    model.pt
    meta.json
    predictions.npz
    history.csv
```

Örnek: `runs/SG-Base/gin/disjoint/seed3/`.

| Parça | Değerler |
|---|---|
| graf | `SG-Base`, `SG-Heterophilic` |
| model türü | `gin`, `gcn` (`configs/models.yaml`'daki bölüm adları) |
| split | `disjoint`, `fixed` |
| seed | `0` ... `9` |

Aynı parametrelerle yeniden eğitim yapılırsa dosyalar eskilerinin üzerine yazılır.

Container içinde kök klasör `/runs`. `docker run` komutuna `-v ${PWD}/runs:/runs` eklenir.

## Dosyalar

### `model.pt`

Modelin yalnızca ağırlıkları (`state_dict`). Modelin tamamı kaydedilmez, çünkü bütün bir obje pickle ile kaydedilirse kütüphanede sınıfın adı değiştiğinde dosya yüklenemez (B10). `load_run`, modeli `meta.json`'daki `config` ile boş olarak kurar ve ağırlıkları yükler.

### `meta.json`

| Alan | Tür | Anlamı |
|---|---|---|
| `graph`, `model`, `split`, `seed` | str, str, str, int | Koşunun kimliği, klasör adıyla aynı |
| `config` | dict | `configs/models.yaml`'daki o model bölümünün eğitim anındaki kopyası. Yaml sonradan değişse de modelin hangi ayarla eğitildiği kaybolmaz |
| `selection` | str | Hangi epoch'un modelinin seçildiği kuralı (`best_val_f1` veya `last`) |
| `selected_epoch` | int | Seçilen epoch |
| `accuracy` | dict | `train`, `valid`, `test` ve fixed split'te `clean_test` accuracy'leri |
| `f1` | dict | Aynı gruplar için F1 (pozitif sınıf 1) |
| `n_nodes` | dict | Aynı grupların node sayıları |
| `majority_baseline_test` | float | Test grubunda çoğunluk sınıfının oranı (1.3.5'teki akla yatkınlık kontrolü için) |
| `train_seconds` | float | Eğitim süresi |
| `git_commit` | str veya null | Eğitim sırasındaki commit. Container'da git görünmediği için `docker run -e GIT_COMMIT=$(git rev-parse HEAD)` ile verilir, verilmezse `null` |
| `env` | dict | Python, PyTorch, PyTorch Geometric sürümleri, thread sayısı, makine |
| `format_version` | int | Bu formatın sürümü, şu an `1` |

`meta.json` en son yazılır. Bir klasörde `meta.json` varsa koşu tamamlanmıştır (1.3.5 yarıda kalan koşuları buna bakarak bulur).

### `predictions.npz`

NumPy'ın birden fazla diziyi tek dosyada sakladığı format. Grafın **bütün** node'ları için:

| Anahtar | Şekil | Anlamı |
|---|---|---|
| `pred` | `[N]` | Modelin tahmin ettiği sınıf |
| `probs` | `[N, C]` | Softmax olasılıkları |
| `y` | `[N]` | Gerçek etiket |

1.4, açıklanacak node'ları (test grubunda doğru sınıflananlar) bundan ve split dosyasından seçer: `test_mask & (pred == y)`. 1.5, GEF'te orijinal tahmini bu olasılıklarla karşılaştırabilir.

### `history.csv`

Eğitimin her epoch'u için bir satır: `epoch`, `loss`, `val_f1`, `val_acc`. Bir model beklenmedik sonuç verdiğinde nedenini anlamak için.

## Saklama kuralları

- Koşular repo'da `runs/` altında saklanır. Bir koşu klasörü birkaç yüz KB (çoğu `predictions.npz` ve `history.csv`), 80 koşu toplam birkaç on MB. 1.3.5'te ilk koşudan sonra gerçek boyut buraya yazılmalı.
- Her eğitim, deneme olsa bile, kendi klasörüne yazar. Ama `runs/` yalnızca toplu koşu (1.3.5) bittiğinde commit'lenir; deneme koşuları diskte kalabilir, `git add` ile eklenmez. Sebep: git commit'lenen her binary sürümü geçmişinde tam boyutuyla saklar.
- Bir koşu klasörü 1 MB'ı geçerse repo'ya değil, ortak dış depolamaya konur (Step 3'teki büyük graflar için).

## Test

```bash
cd /scripts
python -m unittest test_run_io -v
```

Rastgele küçük bir grafta model eğitir, kaydeder, geri yükler ve aynı girdiye aynı çıktının verildiğini kontrol eder. Veri dosyası gerektirmez.
