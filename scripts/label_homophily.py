"""
    Answers two questions: First, to what extent is ShapeGGen homophilic, and how does η affect homophily?
"""

import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sg_load import load_sg, NAMES


def edge_homophily(edge_index, y):
    "iki ucu aynı label'a sahip edge'lerin oranı"

    return (y[edge_index[0]] == y[edge_index[1]]).float().mean().item()

def node_homophily(edge_index, y, num_nodes):
    "her node için, komşularının kaçta kaçı kendisiyle aynı label'a sahip"

    is_same_label = (y[edge_index[0]] == y[edge_index[1]]).float()
    src_nodes = edge_index[0]
    same_label_neigh_counts = torch.bincount(src_nodes, weights = is_same_label, minlength=num_nodes)
    degree = torch.bincount(src_nodes, minlength=num_nodes)
    return same_label_neigh_counts / degree

_, d = load_sg(NAMES[0])  # iki graf aynı edge ve label'a sahip, biri yeter

h_edge = edge_homophily(d.edge_index, d.y)
h_i = node_homophily(d.edge_index, d.y, d.num_nodes)

p = torch.bincount(d.y) / d.num_nodes
baseline = (p ** 2).sum().item()

print(f"edge homophily:      {h_edge:.4f}")
print(f"rastgele taban:      {baseline:.4f}")
print(f"ortalama h_i:        {h_i.mean():.4f}")
for c in range(int(d.y.max()) + 1):
    print(f"  class {c} ort. h_i: {h_i[d.y == c].mean():.4f}")

plt.hist(h_i.numpy(), bins=20)
plt.xlabel("h_i")
plt.ylabel("node sayısı")
plt.title("SG node homophily dağılımı")
plt.savefig("/data/h_i_hist.png")
plt.close()