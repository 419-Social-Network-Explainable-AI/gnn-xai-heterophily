"""
    Script that provides information about SpaheGGen graphs.
"""

import torch
from torch_geometric.utils import is_undirected, contains_self_loops, contains_isolated_nodes
from sg_load import load_sg, NAMES

G = {f: load_sg(f) for f in NAMES}

for f, (o, d) in G.items():
    print(f,
        "| η:", o.homophily_coef, 
        "| seed:", getattr(o, "seed", "yok"),
        "| n_informative:", getattr(o, "n_informative", "yok"),
        "| n_features:", getattr(o, "n_features", "yok"))
    
    print("| edges:", d.edge_index.size(1),
          "| class counts:", torch.bincount(d.y).tolist(),
          "| undirected:", is_undirected(d.edge_index),
          "| self-loop:", contains_self_loops(d.edge_index),
          "| isolated:", contains_isolated_nodes(d.edge_index, d.num_nodes))

def edge_set(ei):
    ei = torch.sort(ei, dim=0).values
    return set(map(tuple, ei.t().tolist()))

(oa, a), (ob, b) = G[NAMES[0]], G[NAMES[1]]
print("aynı edge seti:", edge_set(a.edge_index) == edge_set(b.edge_index))
print("aynı y:", torch.equal(a.y, b.y))
print("aynı test_mask:", torch.equal(a.test_mask, b.test_mask))
print("aynı x:", torch.equal(a.x, b.x))

# Sütun bazında karşılaştırma
print("\naynı feature_imp_true:", torch.equal(oa.feature_imp_true, ob.feature_imp_true))
print("aynı sensitive_feature:", oa.sensitive_feature == ob.sensitive_feature)

diff_cols = (a.x != b.x).any(dim=0)          # [11]: sütunda en az bir fark var mı
mean_diff = (a.x - b.x).abs().mean(dim=0)    # [11]: sütundaki ortalama mutlak fark
imp = oa.feature_imp_true.bool()

for j in range(a.x.size(1)):
    if imp[j]:
        cat = "informative"
    elif j == oa.sensitive_feature:
        cat = "sensitive"
    else:
        cat = "informative değil"
    print(f"  sütun {j:2d} | {cat:18s} | farklı: {bool(diff_cols[j])!s:5} | ort. fark: {mean_diff[j]:.4f}")

print("\nSütun ölçekleri (ortalama ± std)")
for j in range(a.x.size(1)):
    print(f"  sütun {j:2d} | base: {a.x[:, j].mean():7.3f} ± {a.x[:, j].std():6.3f}"
          f" | hetero: {b.x[:, j].mean():7.3f} ± {b.x[:, j].std():6.3f}")