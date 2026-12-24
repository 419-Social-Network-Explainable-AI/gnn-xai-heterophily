# Step 1.3: Modeller

## Özet

Makale iki model kullanıyor: GIN ve GCN. GIN'in eğitim ayarları makalede açıkça yazıyor. GCN'in ayarları ise açık değil: makale aynı paragrafta "GNN models" için farklı değerler veriyor ama GCN'in adını anmıyor. Bu yüzden GCN'i GIN ile aynı ayarlarla eğitmeye karar verdik; böylece iki model arasındaki tek fark modelin kendisi oluyor. Her model 10 farklı seed ile eğitilecek ve ortalama alınacak. Makale, eğitimin hangi epoch'undaki ağırlıkların kullanıldığını söylemiyor; kod validation F1'in en yüksek olduğu epoch'u kaydediyor. GIN'i makalenin ayarlarıyla bir kez eğittik: yaklaşık 34 saniye sürdü, test accuracy 0,82.

## 1.3.1: Yazarların eğitim ayarları

### Eğitim ayarları

GIN'de makalenin açıkça verdiği değerleri, makalenin vermediklerinde yazarların kodunu kullanıyoruz. GCN'i GIN ile aynı ayarlarla eğitiyoruz (C1).

| Ayar | GIN | GCN |
|---|---|---|
| Katman | 3 | 3 (C10) |
| Hidden boyutu | 16 | 16 |
| Aktivasyon | ReLU | ReLU |
| Dropout | yok | yok (C10) |
| Optimizer | Adam | Adam |
| Learning rate | 0,01 | 0,01 (C1) |
| Weight decay | 0,00001 (C2) | 0,00001 (C1) |
| Epoch | 1000 (C3) | 1000 (C1) |
| Saklanan model | en iyi validation F1 | en iyi validation F1 |
| Seed | 0-9, ortalama alınır | 0-9, ortalama alınır |

**Graflar (iki model için de):** SG-Base ve SG-Heterophilic. Makale GCN sonucunu yalnızca SG-Base için veriyor (Table 2, s. 37). GCN'i SG-Heterophilic'te de eğitmek bizim eklememiz: iki graf arasındaki farkın model türüne göre değişip değişmediğini görmek istiyoruz.

**Split (iki model için de):** Step 1'de iki split kullanılacak. Ana split **disjoint**, **fixed** yalnızca karşılaştırma için (C4).

Terimler:
- **Weight decay:** ağırlıkların büyümesini cezalandıran eğitim ayarı.
- **Checkpoint:** eğitim sırasında kaydedilen model ağırlıkları.
- **Fixed split:** yazarların veri dosyasında hazır gelen train/validation/test grupları. Gruplar çakışıyor.
- **Disjoint split:** bizim ürettiğimiz, her node'un tek bir grupta olduğu split.

### Değerlerin kaynağı

Makale: [arXiv 2208.09339v2](2208.09339v2.pdf), s. 4, "Implementation details" paragrafı. Aşağıdaki "satır" numaraları bu paragrafın başından sayıldı.


**GIN**

- **Katman, 3:** makale satır 1-2;               `testing.py:138-145`
- **Hidden boyutu, 16:** makale satır 3-4;       `train_model_owen.py:39`
- **Aktivasyon, ReLU:** makale satır 2-3;        `testing.py:150,153`
- **Dropout, yok:** makalede yazmıyor;           `testing.py:135-155`
- **Optimizer, Adam:** makale satır 7;           `train_model_owen.py:42`
- **Learning rate, 0,01:** makale satır 7;       `train_model_owen.py:42`
- **Weight decay, 0,00001:** makale satır 7-8; kodda yok (C2)
- **Epoch, 1000:** makale satır 8;               `train_model_owen.py:46`
- **Saklanan model:** makalede yazmıyor;         `train_model_owen.py:49-51`

**GCN**

- **Katman, 3:** makalede yazmıyor; `testing.py:54-56` (C10)
- **Hidden boyutu, 16:** makalede GCN için ayrıca yazmıyor; `benchmark_train_model.py:32`
- **Aktivasyon, ReLU:** makalede yazmıyor; `testing.py:60,62`
- **Dropout, yok:** makalede yazmıyor; `testing.py:51-64` (C10)
- **Optimizer, learning rate, weight decay, epoch:** GIN ile aynı. Bu bizim kararımız, yazarların GCN için verdiği bir ayar değil (C1)
- **Saklanan model:** makalede yazmıyor; `benchmark_train_model.py:52-54`

**Seed (iki model)**

- Makale seed vermiyor. 10 farklı seed ile denendiğini koddan öğreniyorz: `benchmark_train_model.py:28,64`. Sonuçlar tekrar üretilebilsin diye biz 0-9'u sabitliyoruz.
- Kodda geçen diğer seed, 123123, küçük graflardaki 18 epoch'luk denemede (`train_model.py:31-34`);

Yazarların kodu GIN'i homophilic ve heterophilic grafta aynı ayarlarla eğitiyor (`train_model_owen.py:19-22,42,46`). Makale heterophilic graf için ayrı bir ayar vermiyor.

### Çakışmalar

#### Makale ile kod arasında

**C1: GCN'in ayarları için makale ve kod farklı şeyler söylüyor.** Karar: GCN'i GIN ile aynı ayarlarla eğitiyoruz (lr 0,01, weight decay 0,00001, 1000 epoch). Yazarların karşılaştırma script'i de bütün modelleri tek bir ayarla eğitiyor.
- Makale: lr 0,03, weight decay yok, 1500 epoch. "GNN models" diyor, GCN demiyor (satır 8-9).
- Kod: lr 0,01, weight decay yok, 1001 epoch. GCN'e özel değil, beş model için ortak 

**C2: GIN'in weight decay'i kodda yok.**
- Makale: 0,00001 (satır 7-8).
- Kod: üç eğitim script'i de kullanmıyor.

**C3: GIN'in epoch sayısı script'ten script'e değişiyor.**
- Makale: 1000 (satır 8).
- Kod: 1000 veya 1001  küçük graflar için 18 .

**C4: Fixed split'in grupları çakışıyor.** Ayrıntı: [BREAKS.md](BREAKS.md), B11.

İlgili dosyalar: `benchmark_train_model.py`, `train_model_owen.py` ve `train_model_owen.py`

#### Kodun kendi içinde

**C5: Ekrana yazılan test skoru, saklanan modelin skoru değil.** Saklanan model validation F1'i en yüksek olan, yazılan skor ise son epoch'unki.
- Kod: kayıt `train_model_owen.py:49-51`, test `:56`.

**C8: Bazı script'ler "AUROC" diye AUPRC yazıyor.** Fonksiyon önce AUPRC, sonra AUROC döndürüyor, script'ler ters sırada okuyor.
- Kod: dönüş `testing.py:291,316`; ters okuma `benchmark_train_model.py:51,59` ve `train_model.py:52`.

**C9: Hazır ağırlıklar script'lerin bugünkü halinden değil, eski sürümlerinden çıkmış görünüyor.** Deneylerde yüklenen `model_homophily.pth` adını bugünkü script'ler üretmiyor, Şubat 2022'deki sürümleri üretiyor. Tam olarak hangi sürümden çıktığı belli değil.
- Kod: yükleme `formal/exp_eval_homophily.py:117`. Bugün üretilen adlar `train_model_owen.py:51`, 

**C10: Repoda iki farklı GCN var.** Makale GCN'in kaç katmanlı olduğunu yazmıyor. 3 katmanlı olanı aldık, çünkü `formal/` altındaki ShapeGGen script'lerinden GCN kuranların hepsi onu kullanıyor.
- 3 katman, dropout yok: `testing.py:51-64`. Kullanım: `benchmark_train_model.py:32`, `eval_SG_accuracy.py:96`.
- 2 katman, dropout 0,5: `gcn.py:6-17` `formal/` altında hiç kurulmuyor, yalnızca `test_scripts/` altındaki denemelerde var 

#### Sonucu etkilemeyen farklar

**C6: Makale son katmanda Softmax var diyor, modelde yok.** Eğitimdeki loss fonksiyonu Softmax'ı kendisi uyguluyor.
- Makale: satır 3. Kod: `testing.py:154-155`.

**C7: GIN katmanları özgün GIN'den basit.** Özgün GIN'de her katman çok katmanlı bir ağ (MLP) içerir, yazarların kodunda tek `Linear` var. Makale bunu belirtmiyor. Koddaki hali kullanıyoruz.
- Kod: `testing.py:138-145`.

### Yazarların hazır ağırlıkları

`formal/` altındaki ShapeGGen ağırlıklarının (14 `.pth` dosyası) hepsi GIN. **GCN ağırlığı yok.** Bu yüzden makalenin GCN sonuçları (Table 2, s. 37) için GCN'i bizim eğitmemiz gerekiyor.

Yazarların deneylerde yüklediği iki dosyayı fixed split'in test grubunda çalıştırdık:

| Dosya (`formal/model_weights/`) | SG-Base accuracy | SG-Heterophilic accuracy |
|---|---|---|
| `model_homophily.pth` | 0,829 | 0,758 |
| `model_heterophily.pth` | 0,774 | 0,826 |

Her dosya kendi adındaki grafta daha iyi. Hangi ayarla eğitildikleri dosyalardan anlaşılmıyor.

### Kontrol koşusu

Tek koşu: GIN, SG-Base, fixed split, yukarıdaki GIN ayarları, CPU, tek thread

| | En iyi validation F1 (epoch 892) |
|---|---|
| Test accuracy | 0,817 |
| Test F1 | 0,871 |

Eğitim süresi 34 saniye. Ham çıktı: [gin_SG-Base.json](../results/step-1.3/gin_SG-Base.json)

## 1.3.5: Tüm modellerin eğitimi

80 model eğitildi: 2 graf × 2 model × 2 split × 10 seed. `scripts/run_all.py` her biri için 1.3.3'teki `train.py`'yi çalıştırdı. Çıktılar `runs/` altında ([run-format.md](run-format.md)).

Eğitim container'da (`gnnxai:legacy`), CPU'da, tek thread ile yapıldı. Toplam 94 dakika sürdü: bir eğitim ortalama 46 saniye, üstüne her seferinde grafın yüklenmesi yaklaşık 25 saniye.

### Kontroller

| Kontrol | Sonuç |
|---|---|
| 80 eğitimin hepsi bitti | 80/80 |
| Test accuracy çoğunluk tabanından (0,667-0,673) yüksek | 80/80, en düşük 0,755 |
| `check_repro.py`: her model ve split'ten rastgele bir eğitim baştan yapılıp kayıtla karşılaştırıldı | 4/4 birebir aynı |
| `check_init_weights.py`: veri yüklenirken rastgele sayı harcanıyor mu? Harcanmıyorsa aynı seed iki grafta aynı başlangıcı verir, 1.3.6'daki eşleştirme buna dayanıyor | 4/4 harcanmıyor |
| Koşu klasörü 1 MB'ın altında | en büyüğü 145 KB |

`check_repro.py`'nin tekrarladığı 4 eğitim: SG-Base/gin/disjoint/seed7, SG-Heterophilic/gin/fixed/seed8, SG-Base/gcn/disjoint/seed2, SG-Base/gcn/fixed/seed1.

Bu 80 eğitimi 1.3.3 ve 1.3.4 sadeleştirilmeden önceki kodla da bir kez yapmıştık. İki seferin tahminleri ve accuracy'leri 80/80 birebir aynı çıktı.

Accuracy sonuçları ve istatistikleri: 1.3.6.

## 1.3.6: Accuracy tabloları

`scripts/accuracy_table.py` 80 koşuyu okuyup dört şey hesaplıyor: her kombinasyonun ortalama accuracy'si ve %95 güven aralığı (t dağılımı, 10 seed), iki graf arasındaki seed seed eşleştirilmiş fark (güven aralığı ve Wilcoxon signed-rank p-değeri), fixed split'te tüm test ile temiz test arasındaki fark, ve çoğunluk tabanı. Ham sonuçlar: [results/accuracy.csv](../results/accuracy.csv).

Eşleştirme geçerli, çünkü aynı seed iki grafta aynı başlangıç ağırlıklarını veriyor (`check_init_weights.py`, 1.3.5).

Accuracy: ortalama [%95 güven aralığı], 10 seed. Çoğunluk tabanı: test grubunda en sık sınıfın oranı.

| Graf | Model | Split | Train | Valid | Test | Temiz test | Çoğunluk tabanı |
|---|---|---|---|---|---|---|---|
| SG-Base | GIN | disjoint | 0.821 [0.805, 0.836] | 0.800 [0.790, 0.809] | 0.800 [0.787, 0.814] | - | 0.667 |
| SG-Base | GIN | fixed | 0.824 [0.816, 0.832] | 0.815 [0.810, 0.820] | 0.820 [0.812, 0.828] | 0.818 [0.809, 0.827] | 0.673 |
| SG-Base | GCN | disjoint | 0.814 [0.808, 0.820] | 0.796 [0.790, 0.802] | 0.791 [0.787, 0.794] | - | 0.667 |
| SG-Base | GCN | fixed | 0.824 [0.820, 0.828] | 0.821 [0.815, 0.827] | 0.819 [0.816, 0.823] | 0.801 [0.793, 0.808] | 0.673 |
| SG-Heterophilic | GIN | disjoint | 0.828 [0.823, 0.833] | 0.800 [0.793, 0.807] | 0.800 [0.795, 0.806] | - | 0.667 |
| SG-Heterophilic | GIN | fixed | 0.830 [0.826, 0.835] | 0.825 [0.816, 0.833] | 0.826 [0.821, 0.831] | 0.816 [0.809, 0.823] | 0.673 |
| SG-Heterophilic | GCN | disjoint | 0.824 [0.821, 0.827] | 0.801 [0.796, 0.805] | 0.795 [0.791, 0.799] | - | 0.667 |
| SG-Heterophilic | GCN | fixed | 0.824 [0.819, 0.829] | 0.819 [0.814, 0.824] | 0.817 [0.813, 0.821] | 0.797 [0.789, 0.804] | 0.673 |

İki graf arasındaki test accuracy farkı (SG-Heterophilic eksi SG-Base), seed seed eşleştirilmiş:

| Model | Split | Fark [%95 GA] | Wilcoxon p | Farkı 0 olan seed |
|---|---|---|---|---|
| GIN | disjoint | -0.0002 [-0.0160, 0.0156] | 0.515 | 1/10 |
| GIN | fixed | 0.0059 [-0.0043, 0.0161] | 0.375 | 0/10 |
| GCN | disjoint | 0.0041 [-0.0013, 0.0096] | 0.131 | 0/10 |
| GCN | fixed | -0.0026 [-0.0090, 0.0039] | 0.432 | 0/10 |

Fixed split'te çakışmanın etkisi (tüm test eksi temiz test, aynı model):

| Graf | Model | Fark [%95 GA] |
|---|---|---|
| SG-Base | GIN | 0.0021 [-0.0017, 0.0060] |
| SG-Base | GCN | 0.0187 [0.0118, 0.0257] |
| SG-Heterophilic | GIN | 0.0100 [0.0038, 0.0161] |
| SG-Heterophilic | GCN | 0.0202 [0.0142, 0.0262] |

### Bulgular

- **İki graf arasında fark yok (E4).** Dört model ve split kombinasyonunun hepsinde farkın güven aralığı 0'ı içeriyor ve Wilcoxon p-değerleri 0,13'ün üstünde. Farklar en fazla 0,6 puan. Model SG-Heterophilic'te SG-Base'ten ne daha kötü ne daha iyi.
- **Seed'in etkisi küçük (E5).** Test accuracy'sinin güven aralıkları ±0,4 ile ±1,4 puan arasında. En geniş aralık SG-Base GIN disjoint'te (0,787-0,814), çünkü bir seed 0,755'te kalıyor.
- **Model ezberlemiyor.** Train accuracy'si test'ten en fazla 3 puan yüksek.
- **Bütün modeller çoğunluk tabanının yaklaşık 12-15 puan üstünde.** Taban disjoint'te 0,667, fixed'da 0,673.
- **Çakışma accuracy'yi biraz şişiriyor (B11).** Fixed split'te tüm test, temiz testten 0,2 ile 2 puan yüksek. GCN'de iki grafta da yaklaşık 2 puan ve güven aralığı 0'ı içermiyor. GIN'de SG-Heterophilic'te 1 puan, SG-Base'te anlamlı değil. Fixed split'in disjoint'ten yüksek görünmesinin bir kısmı buradan geliyor.

Kontrol: güven aralığı hesabı elle hesaplanmış bir örnekle karşılaştırıldı (`python -m unittest test_accuracy_table -v`).
