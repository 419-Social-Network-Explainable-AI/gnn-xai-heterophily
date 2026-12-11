import os
import torch
import graphxai.datasets.shape_graph as sg

sg.ShapeGraph = sg.ShapeGGen  # B10: rename öncesi pickle'lar için alias

DATA_DIR = "/data/ShapeGraph"
NAMES = ["SG-Base.pt", "SG-Heterophilic.pt"]

def load_sg(name):
    obj = torch.load(os.path.join(DATA_DIR, name))
    return obj, obj.get_graph(use_fixed_split=True)