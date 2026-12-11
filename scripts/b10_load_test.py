"""
   This script validates the results obtained from scripts/b10_diagnose.py by assigning an alias to the class and 
   attempting to load the model using torch_load.
"""

import torch
import graphxai.datasets.shape_graph as sg

sg.ShapeGraph = sg.ShapeGGen #Alias

for f in ["SG-Base.pt", "SG-Heterophilic.pt", "SG_small_hf=1.pickle"]:
    try:
        o = torch.load(f)
        d = o.get_graph(use_fixed_split=True)
        print(f, "OK | homophily_coef =", getattr(o, "homophily_coef", "yok"),
              "| nodes =", d.num_nodes, "| feat =", d.x.shape[1],
              "| classes =", int(d.y.max()) + 1,
              "| explanations =", len(o.explanations))
    except Exception as e:
        print(f, "FAIL", type(e).__name__, e)