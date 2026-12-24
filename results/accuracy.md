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
