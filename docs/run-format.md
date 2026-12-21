# Koşu formatı

Her eğitim kendi klasörüne yazılır:

```
runs/<graf>/<model>/<split>/seed<N>/      örnek: runs/SG-Base/gin/disjoint/seed3/
    model.pt          modelin ağırlıkları (state_dict)
    meta.json         graf, model, split, seed, kullanılan ayarlar, seçilen epoch, accuracy'ler, eğitim süresi
    predictions.npz   her node için softmax olasılıkları (probs) ve gerçek etiket (y)
    history.csv       her epoch için loss ve validation F1
```

Kaydetme ve yükleme yalnızca `scripts/run_io.py` ile yapılır:

```python
from run_io import load_run, run_dir
model, meta, predictions = load_run(run_dir("SG-Base", "gin", "disjoint", 3))
```

`load_run` modeli `meta.json`'daki ayarla kurar, ağırlıkları yükler ve eval modunda döndürür. 1.4'te açıklanacak node'lar, split dosyasındaki test mask'i ile `predictions["pred"] == predictions["y"]` koşulundan seçilir.

- Yalnızca ağırlıklar kaydedilir, modelin tamamı değil (B10).
- `meta.json` en son yazılır, varsa koşu tamamlanmıştır.
- `runs/` yalnızca toplu koşu (1.3.5) bittiğinde commit'lenir. .gitignore'da olduğu için git add -f runs/ ile. Bir koşu klasörü 1 MB'ı geçerse dış depolamaya konur.

Test (veri gerektirmez): `cd /scripts && python -m unittest test_run_io -v`
