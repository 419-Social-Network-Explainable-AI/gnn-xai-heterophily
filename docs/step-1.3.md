# Step 1.3.1: Yazarların GNN Eğitim Ayarlarını Çıkarma

1.3.3'te yapılacak olan eğitimin **Agarwal et al. (2023), Scientific Data sürümü** ile uyumlu olması gerekiyor. Makale iki eğitim ayarı veriyor ama hangisinin hangi modele ait olduğu belli değil, hangi epoch'un modelinin kullanıldığını da söylemiyor (E4). Bu adım, ayarları makalenin metninden ve yazarların kodundan çıkarıp 1.3.3'ün girdisi (`configs/train_sg_paper.json`) haline getiriyor.

> GIN için makale açık: Adam, lr 1e-2, weight decay 1e-5, 1000 epoch. Makalenin ikinci cümlesi (lr 3e-2, weight decay yok, 1500 epoch, "GNN models") model adı vermiyor ve yazarların kodunda hiçbir karşılığı yok; GCN için çalışma varsayımı olarak alındı. Checkpoint seçimini makale söylemiyor, yazarların kodu **en iyi validation F1** epoch'unu kaydediyor. Makalenin weight decay'i (1e-5) yazarların ShapeGraph eğitim script'lerinde (`formal/`) yok: üçü de `weight_decay` kullanmıyor (`train_model_owen.py:42`, `benchmark_train_model.py:45`, `train_model.py:46`).

Makalenin Scientific Data sürümü ile arXiv v2 metni "Implementation details" paragrafında aynı iki cümleyi ve aynı değerleri içeriyor. Belirsizlik sürümler arasında değil, metnin kendisinde.

## Eğitim Ayarları

Kaynak kısaltmaları:

- **[M]**: Makale, Results → Experimental setup → Implementation details (Scientific Data, doi 10.1038/s41597-023-01974-x). Metin arXiv v2 ile aynı.
- **[M-T2]**: Makale Table 2 başlığı: "Base GNN is a GCN as opposed to Table 1 which is based on explaining a GIN model".
- Kod yolları `GraphXAI/` köküne göre (`sg_load.py` hariç). `testing.py` dosyasının yolu ise `graphxai/gnn_models/node_classification/testing.py`.

Eğitim ayarı iki cümleyle veriliyor:

1. "For training GIN models, we use an Adam optimizer with a learning rate of 1 × 10⁻², weight decay of 1 × 10⁻⁵, and the number of epochs to 1000." Modelin adı açıkça yazıyor.

2. İkinci cümle "GNN models" için: Adam, lr 3e-2, weight decay yok, 1500 epoch. Burada model adı yok. GCN olduğunu biz varsaydık, çünkü **Implementation details** bölümünün başında "We use a three-layer GIN model and a GCN model as GNN predictors for our experiments." deniyor. Makalede iki predictor var (GIN, GCN) ve ilk cümle GIN'i aldığına göre en makul okuma GCN = 3e-2 / yok / 1500, ama bu bir çıkarım.

### GIN

| Ayar | Değer | Kaynak |
|---|---|---|
| Sınıf | `GIN_3layer_basic(16, input_feat=11, classes=2)` | `testing.py:135-155`; çağrılar: `formal/train_model_owen.py:39`, `formal/benchmark_train_model.py:34`, `formal/ShapeGraph/train_models/trainer.py:13` |
| Katman | 3 `GINConv`; her birinin `nn`'i tek `Linear` (11→16, 16→16, 16→2). Son `GINConv` doğrudan 2 sınıfa gidiyor | `testing.py:138-145`; **[M]**: "three GIN convolution layers" (MLP derinliğini söylemiyor, bkz. **C7**) |
| Hidden | 16 | `testing.py:138-144`; **[M]**: "hidden dimensionality ... 16"|
| Aktivasyon | ReLU, 1. ve 2. katmandan sonra. Son katmanda yok (logit çıkıyor) | `testing.py:150,153`; **[M]**: "Softmax activation for the final layer" (bkz. **C6**) |
| Dropout | Yok | `testing.py:135-155` (dropout yok; BatchNorm satırları yorum, `:140,143,149,152`); **[M]** belirtmiyor. |
| Optimizer | Adam | `formal/train_model_owen.py:42`; **[M]**: "we use an Adam optimizer" |
| Learning Rate | 1e-2 | `formal/train_model_owen.py:42` (0.01); **[M]**: "learning rate of 1 × 10⁻²" |
| Weight Decay | 1e-5 | **[M]**: "weight decay of 1 × 10⁻⁵". (bkz. **C2**) |
| Epoch | 1000 | `formal/train_model_owen.py:46` (`range(1, 1001)`). `benchmark_train_model.py:49` 1001 epoch; **[M]**: "the number of epochs to 1000"  (bkz. **C3**) |
| Loss / Döngü | CrossEntropyLoss, full-batch, her epoch'ta tek adım, sadece `train_mask` üzerinde | `formal/train_model_owen.py:43`; `testing.py:262-270`. |
| Checkpoint Seçimi | En iyi validation F1 (sınıf 1 F1'i), strict `>`, `best_f1=0` ile başlar. Epoch başına bir kez kaydedilir. | `formal/train_model_owen.py:45-51`, `formal/benchmark_train_model.py:48-54`; **[M]** belirtmiyor.|
| Split | `get_graph(use_fixed_split=True)`; makale: 70/5/25 (train/val/test) | `formal/train_model_owen.py:30`; `graphxai/datasets/dataset.py:77-81`; `scripts/sg_load.py:12`; **[M]**: "fixed random split provided within the GraphXAI package" (bkz. **C4**) |

### GCN

| Ayar | Değer | Kaynak |
|---|---|---|
| Sınıf | `GCN_3layer_basic(16, input_feat=11, classes=2)` | `testing.py:51-64`; `formal/ShapeGraph/train_models/trainer.py:11`; `formal/ShapeGraph/owen_benchmarks/eval_SG_accuracy.py:96`; **[M-T2]**: Table 2'nin GCN ile alındığını söylüyor |
| Katman | 3 `GCNConv` (11→16, 16→16, 16→2) | `testing.py:54-56` |
| Hidden | 16 | `testing.py` + çağrılar: `eval_SG_accuracy.py:96`, `benchmark_train_model.py:32`  |
| Aktivasyon | ReLU, 1. ve 2. katmandan sonra; son katman logit | `testing.py:59,61` |
| Dropout | Yok | `testing.py:51-64` |
| Optimizer | Adam | **[M]** "We use an Adam optimizer..." |
| Learning Rate | **3e-2 (varsayım)** | **[M]**: "... with a learning rate of 3 × 10⁻² ... for training GNN models". Model adı yok (bkz. **C1**). |
| Weight Decay | **0 (varsayım)** | **[M]**: "no weight decay". Kodda GCN eğitimi yok. |
| Epoch | **1500 (varsayım)** |**[M]**: "1500 training epochs". Kodda yok. |
| Loss / Döngü | GIN ile aynı varsayıldı | GCN'e özel eğitim kodu yok. |
| Checkpoint Seçimi | En iyi val F1 (GIN'deki kural, **varsayım**, bkz. **C1**) | Makale söylemiyor. GCN eğitim kodu yok; tek GCN yolu `formal/benchmark_train_model.py:30-32` ve o da GIN ile aynı kuralı kullanıyor |
| Split | `use_fixed_split=True`, 70/5/25 | `formal/benchmark_train_model.py:24`; **[M]**: "For each ShapeGGen dataset, we use a 70/5/25 split.". |

## Makale ile Kodun Çeliştiği Yerler

**C1: İkinci ayar kümesi hiçbir modele bağlanmıyor ve kodda yok.** lr 3e-2, 1500 epoch için kodda hiçbir eşleşme yok (`formal/`, `test_scripts/`, `*.sh` ve `.ipynb` tarandı; `graphxai/explainers/` çıktısı hariç tutuldu). Üstelik depoda **GCN eğitim döngüsü ve GCN ağırlığı yok**: tüm hazır `.pth` dosyaları GIN anahtarları taşıyor, `trainer.py` (`formal/ShapeGraph/train_models/`) ise eksik bir iskelet (27 satır, `get_model` ve argparse'tan sonra bitiyor, eğitim döngüsü yok). `eval_SG_*.py` script'leri `--model gcn` ile `GCN_3layer_basic` kurup yine `model_homophily.pth` yüklüyor (`eval_SG_accuracy.py:96,138-139`); anahtarlar uyuşmadığı için bu `load_state_dict`'te hata vermeli (anahtarlardan çıkarım, çalıştırılmadı). Makalenin Table 2'sinin (GCN) yeniden üretilebilmesi için GCN'in sıfırdan eğitilmesi gerekiyor.

**C2: Weight decay.** Makale GIN için 1e-5 diyor. `formal/train_model_owen.py:42`, `formal/benchmark_train_model.py:45` ve `formal/train_model.py:46` `Adam(lr=0.01)` kullanıyor, `weight_decay` yok. `formal/` dışında 5e-4 geçen satırlar var ama makale ayarının kaynağı olamazlar: `formal/realworld/*` gerçek dünya veri setleri için (lr 0.001), `test_scripts/explainers/shapegraph/old_tests/test_*_BA.py` ise küçük bir ShapeGGen grafı (n=300) üzerinde eski `GCN(64, input_feat=10)` sınıfıyla 200 epoch'luk explainer denemeleri (lr 0.01, 5e-4; örn. `test_CAM_BA.py`). Hiçbiri 1e-5 değil. 1.3.3 makaleyi izliyor (1e-5).

**C3: Epoch sayısı.** `train_model_owen.py` 1000 epoch (makaleyle uyumlu), `benchmark_train_model.py` 1001 epoch, `train_model.py` yalnızca 18 epoch (`range(0, 18)`, `SG_small_*` verisi için).

**C4: Split.** Makale "70/5/25" diyor ve ayrık bir split'i çağrıştırıyor. Kodda maskeler **çakışıyor**, test node'larının yaklaşık %70'i train'de de var, 2.800 node hiçbir split'te yok (B11). `get_graph`'ın varsayılan `split_sizes=(0.7, 0.2, 0.1)` değeri (`dataset.py:51`) `use_fixed_split=True` iken kullanılmıyor, yani kodda üçüncü bir oran kümesi daha var ama devrede değil. B11 hâlâ karar bekliyor; 1.3.3 makale-uyumlu taban için fixed split'i olduğu gibi kullanıyor ve ek olarak test'in train'de olmayan alt kümesindeki accuracy'yi (`test_acc_not_in_train`) raporluyor.

**C5: Raporlanan test skoru ile açıklanan model farklı.** Hangi epoch'un modeli kullanıldığını makale söylemiyor. Yazarların kodunda **en iyi validation F1** checkpoint'i kaydediliyor ve explainer/eval script'leri bu kaydedilmiş `.pth`'i yüklüyor (örn. `formal/ShapeGraph/owen_benchmarks/eval_SG_exps.py:128-129`). Ama eğitim script'lerinin sonunda yazdırılan test skoru **son epoch** modelinden geliyor, kaydedilen checkpoint'ten değil (`train_model_owen.py:56`, `benchmark_train_model.py:59`, `train_model.py:60`). Yani yazarların "test F1"i ile explainer'ların açıkladığı model aynı model değil. 1.3.3 ikisini de raporluyor (`test_at_best_val_checkpoint`, `test_at_last_epoch`), explainer için best-val checkpoint kullanılmalı.

**C6: Son aktivasyon.** [M] son katmanda Softmax diyor. Kod ham logit döndürüyor, softmax `CrossEntropyLoss` içinde (eğitim) ve `test()` içinde (`testing.py:276`). Eşdeğer, sadece anlatım farkı.

**C7: "GIN" katmanı.** Orijinal GIN (Xu et al.) katman başına bir MLP kullanır. Kodda `GINConv`'un `nn`'i tek bir `Linear` (`testing.py:138-145`), araya ReLU girmiyor. Makale MLP derinliğini söylemiyor; kod olduğu gibi alındı.

**C8: Metrik sırası hatası.** `test()`/`val()` `(f1, acc, precision, recall, auprc, auroc)` döndürüyor (`testing.py:291,316`). `benchmark_train_model.py:51,59` ve `train_model.py:52` bunu `auroc, auprc` diye açıyor, yani oralarda yazdırılan "AUROC" aslında AUPRC. Checkpoint seçimi F1'e bakıyor, etkilenmiyor. `train_sg.py` doğru sırayı kullanıyor.

**C9: Hazır checkpoint'in kaynağı belli değil.** Hiçbir eğitim script'i tam olarak `model_homophily.pth` adını üretmiyor (`train_model_owen.py:51` → `model_homophily_L=3.pth`, `benchmark_train_model.py:54` → `gin_benchmark.pth`, `train_model.py:55` → `model_small_homophily.pth`). Üstelik script'ler üç ayrı veri dosyası okuyor (`SG_small_homophily.pickle`, `SG_homophily.pickle`, `SG_homophilic.pickle`). Hangisinin makaledeki SG-Base (13.150 node, Table 6) olduğu dosya adından anlaşılmıyor.

## Kontrol Koşusu (SG-Base, GIN, makalenin split'i)

**Durum: çalıştırıldı (14 Aralık 2026).** `python train_sg.py --model gin`, `configs/train_sg_paper.json` (GIN: lr 1e-2, weight decay 1e-5, 1000 epoch), seed 123123, `get_graph(use_fixed_split=True)` (train 9205 / valid 657 / test 3287). 
- Ortam: Docker Desktop, Python 3.8.20, torch 1.10.2+cpu, 10 torch thread (host 20 çekirdek, container'a ayrı CPU sınırı konmadı). 
- Tek koşu. 
- Süre yalnızca eğitim ve val döngüsünü kapsıyor, `.pt` yükleme süresi dahil değil.

| Alan | Değer |
|---|---|
| Süre (`train_seconds`, 1000 epoch) | 41,1 sn (0,041 sn/epoch) |
| Test accuracy (en iyi val checkpoint) | 0,8114 |
| Test accuracy (son epoch) | 0,8235 |
| Test accuracy (test ∖ train alt kümesi, n = 973) | 0,8068 (en iyi val) / 0,8232 (son epoch) |
| En iyi val epoch / val F1 | 555 / 0,8630 |

Ham çıktı: `results/step-1.3/gin_SG-Base.json`. Test F1 (en iyi val / son epoch): 0,8674 / 0,8727.

Gözlemler: 
1. Çoğunluk sınıfı oranı yaklaşık 0,667, model bunun belirgin üstünde. 
2. Checkpoint farkı (0,811 vs 0,824) 657 node'luk val kümesinin gürültüsü içinde, tek seed ile yönü kanıtlanamaz. 
3. Tüm test ile test ∖ train accuracy farkı 0,5 puan altında, 973 node'da ayırt edilemez; B11'in bu koşuda görünür bir şişirme etkisi yok.

## 1.3.3 İçin girdi

`configs/train_sg_paper.json` bu tabloların makine-okunur hali; her modelde `status` alanı `paper_explicit` (GIN) veya `paper_assumed` (GCN) olarak işaretli. Container düzeni README'deki gibi (`/app`, `/data`, `/scripts`) artı `/configs` ve `/results` bağlamaları:

```bash
cd /scripts
python train_sg.py --model gin                 # config: /configs/train_sg_paper.json, çıktı: /results/step-1.3/
python train_sg.py --model gcn                 # varsayım uyarısı basar (bkz. C1)
```