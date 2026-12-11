# Step 1.2: SG-Base ve SG-Heterophilic veri analizi

## Nereden başladık

1.1 ortamı kurdu: GraphXAI container'da çalışıyor. Ama makaledeki sonuçları tekrarlamadan önce bir şüphemiz vardı (E7). Makale ShapeGGen'de "homophilic" (SG-Base) ve "heterophilic" (SG-Heterophilic) iki graf karşılaştırıyor, ama η'nın (`homophily_coef`) sadece feature'ları değiştirdiğini metinden okumuştuk. Literatürde heterophily neredeyse her zaman **label** heterophily demek (komşu node'lar farklı sınıflarda). Bu iki graf label açısından aynıysa, makalenin %55'lik gap'i bambaşka bir şeyin farkıdır ve projenin "farkı kapatma" hedefi yanlış probleme yönelir. 1.2 bunu netleştirmek için var.

## Ana sonuç

> Makalenin "homophilic vs heterophilic" karşılaştırması, label homophily'si birebir aynı (0,66) iki graf arasında yapılıyor. İki graf arasındaki tek fark, label ile ilişkisiz 6 feature sütununda komşu benzerliğinin işareti: SG-Base'de +0,16, SG-Heterophilic'te −0,13. Makaledeki "heterophily", literatürdeki label heterophily değil.

| | Label homophily (edge) | Feature homophily (noise sütunları, komşu kosinüs) |
|---|---|---|
| SG-Base | 0,66 | +0,156 |
| SG-Heterophilic | 0,66 | −0,131 |
| Rastgele taban | 0,56 | ≈ 0 |

## Sorular ve bulgular

### 1. Hazır SG dosyalarını yükleyebiliyor muyuz?

**Neden önemli:** Makaledeki graflarla çalışmazsak "tekrar" yapmış olmayız. Kendi ürettiğimiz graf farklı olabilir.

**Bulgu:** Hayır, alias olmadan yüklenmiyor ([B10](BREAKS.md)). Class adı `ShapeGraph`'tan `ShapeGGen`'e değiştirilmiş. Çözüm `scripts/sg_load.py`'de.

### 2. İndirdiğimiz dosyalar makaledeki graflar mı?

**Neden önemli:** Dosyalar yanlış etiketlenmiş veya farklı parametreli bir varyant olabilirdi.

**Bulgu:** η SG-Base'de +1, SG-Heterophilic'te −1. 13.150 node, 11 feature, 2 sınıf, her node için bir ground-truth explanation. Makaleyle tutarlı.

### 3. Eski pickle'ı yeni kodla açmak güvenli mi?

**Neden önemli:** Pickle veriyi saklar, kodu saklamaz. Yeni kod eski objeyi sessizce yanlış yorumlayabilir, özellikle split'i yeniden hesaplayabilir.

**Bulgu:** Güvenli. `get_graph(use_fixed_split=True)` split'i pickle'daki `fixed_*_mask`'lerden okuyor, gerekli tüm attribute'lar pickle'da var.

### 4. Veri sağlıklı mı?

**Neden önemli:** Bariz bir bozukluk sonraki her adımı geçersiz kılar.

**Bulgu:** 46.472 yönlü edge (23.236 undirected), self-loop ve isolated node yok. Sınıf dağılımı 4.382 / 8.768 (%33 / %67), dengesiz. Seed iki grafta da 1456.

### 5. Train/test split temiz mi?

**Neden önemli:** Test node'ları eğitimde görüldüyse accuracy şişer, model karşılaştırması anlamsızlaşır.

**Bulgu:** Hayır ([B11](BREAKS.md)). Test node'larının yaklaşık %70'i train'de de var, 2.800 node hiçbir split'te değil. Karar verilmedi.

### 6. İki graf yapı ve label olarak farklı mı?

**Neden önemli:** E7'nin özü. Aynıysa label homophily'leri de tanım gereği aynı.

**Bulgu:** Edge seti, label'lar ve split birebir aynı. Sadece `x` farklı.

### 7. `x`'teki fark nerede?

**Neden önemli:** η informative feature'ları da değiştirseydi, modelin elindeki sinyal değişirdi ve gap modelden gelebilirdi (E4).

**Bulgu:** 4 informative ve 1 sensitive sütun birebir aynı. Label ile ilişkisiz 6 "noise" sütununun hepsi farklı, başka hiçbiri değil.

### 8. Fark sadece bir ölçek farkı mı?

**Neden önemli:** SG-Heterophilic'te noise sütunları çok büyümüş olsaydı, gap "komşu benzerliği" değil "gürültünün büyüklüğü" olurdu.

**Bulgu:** Hayır. Noise sütunlarının std'si iki grafta da ≈ 3,9. Bu açıklama elendi.

Yan bulgu: noise sütunları informative'lerden (std ≈ 1,2) yaklaşık 3 kat büyük ölçekte, iki grafta da.

### 9. ShapeGGen label açısından ne kadar homophilic?

**Neden önemli:** Makale SG-Base'e "homophilic" diyor, bunun doğru olup olmadığını bilmek istiyoruz. Ayrıca ileride SBM ve PolBlogs ile label homophily'yi değiştireceğiz, ShapeGGen'i o eksene yerleştirmek için sayısı lazım.

**Bulgu:** İki grafta aynı olduğu için tek hesap.

| | Değer | Rastgele taban |
|---|---|---|
| Edge homophily | 0,66 | 0,56 |
| Ortalama h_i | 0,62 | |
| Class 0 ortalama h_i | 0,34 | 0,33 |
| Class 1 ortalama h_i | 0,76 | 0,67 |

Rastgele taban, edge'ler label'dan bağımsız kurulsaydı beklenecek değer (sınıf oranlarının karelerinin toplamı). Graf zayıf homophilic, rastgeleye yakın. Class 0 node'ları komşularını label'dan bağımsız seçiyor gibi.

![h_i dağılımı](figures/h_i_hist.png)

h_i dağılımı çok yayık: node'ların ~%33'ü h_i = 1'de, ~%16'sı h_i = 0'da, kalanı arada. Ortalama tipik bir node'u temsil etmiyor. Uçlardaki yoğunluğun bir kısmı mekanik: degree'si 1 olan bir node'un h_i'si yalnızca 0 veya 1 olabilir.

### 10. Feature düzeyinde gerçekten bir fark var mı?

**Neden önemli:** Soru 7 "6 sütun farklı" dedi, ama nasıl farklı olduklarını söylemedi. η'nın iddia edilen işi komşuları benzetmek veya uzaklaştırmak, bunu ölçmeden "fark feature homophily'de" diyemeyiz.

**Bulgu:** Komşu node'ların kosinüs benzerliği:

| | Noise (6) komşu | Noise rastgele çift | Informative (4) komşu | Informative rastgele çift |
|---|---|---|---|---|
| SG-Base | +0,156 | −0,003 | +0,157 | +0,074 |
| SG-Heterophilic | −0,131 | −0,002 | +0,157 | +0,074 |

η söylediğini yapmış: SG-Base'de komşuların noise vektörleri benzer, SG-Heterophilic'te zıt yönlü. Rastgele çiftler iki grafta da ≈ 0, yani η sadece bağlı node'lar arasındaki ilişkiyi değiştirmiş. Informative sütunlar iki grafta aynı (kontrol geçti). Etkinin büyüklüğü orta düzeyde (±0,15).

## Yan bulgular ve hipotezler

- **Gürültü iptali hipotezi:** SG-Heterophilic'te komşuların gürültüsü negatif ilişkili, GNN komşuları topladığında kısmen birbirini götürebilir. SG-Heterophilic model açısından "daha zor" graf olmayabilir. 1.3'te accuracy yorumlanırken ve Step 2'de kontrol edilecek.
- **Graf içi label heterophily:** ShapeGGen'de h_i = 0 olan ~2.100 node var. Bu veri setinde label heterophily'nin değiştiği tek yer graflar arası değil, node'lar arası. Explainer faithfulness'ını h_i'ye göre karşılaştırmak, makalenin yapmadığı bir label heterophily testi olabilir. Degree ve sınıfa göre kontrol şart. 1.6 adayı.
- **η'nın uç değerleri:** ±1, feature homophily'de yalnızca ±0,15 üretiyor. Daha uç değerler veya daha fazla epoch mümkün mü, bilinmiyor. E6 / Step 3.

## Takımla karar verilecek

- B11: 1.3'te modeller makalenin split'iyle mi, disjoint split'le mi, ikisiyle de mi eğitilecek?

## Kod

| Script | Ne yapar |
|---|---|
| `scripts/sg_load.py` | B10 alias'ı ve ortak yükleme fonksiyonu. Diğer script'ler bunu import eder. |
| `scripts/b10_diagnose.py` | B10'un kök nedenini gösterir (pickle'da hangi class adı var). |
| `scripts/b10_load_test.py` | Alias ile yüklemenin çalıştığını doğrular. |
| `scripts/check_split.py` | Pickle attribute'ları ve split çakışması (B11). |
| `scripts/check_sg.py` | Sanity check, iki grafın özdeşliği, sütun bazında karşılaştırma ve ölçek. |
| `scripts/label_homophily.py` | Edge homophily, h_i, sınıf bazında h_i, histogram. |
| `scripts/feature_homophily.py` | Noise ve informative sütunlarda komşu ve rastgele çift kosinüs benzerliği. |
