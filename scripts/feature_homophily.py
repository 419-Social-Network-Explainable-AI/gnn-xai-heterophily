import torch
import torch.nn.functional as F
from sg_load import load_sg, NAMES


def column_masks(obj):
    """
    obj: ShapeGGen objesi
    informative: feature_imp_true'nun 1 olduğu sütunlar
    noise: informative VE sensitive olMAyan sütunlar
    """
    informative_mask = obj.feature_imp_true.bool()

    noise_mask = ~informative_mask
    noise_mask[obj.sensitive_feature] = False

    return informative_mask, noise_mask


def edge_cosine(x, edge_index):
    return F.cosine_similarity(x[edge_index[0]], x[edge_index[1]], dim= 1)

def random_pair_cosine(x, num_pairs, seed=0):
    
    torch.manual_seed(seed) 
    u = torch.randint(0, x.size(0), (num_pairs,))
    v = torch.randint(0, x.size(0), (num_pairs,))
    return F.cosine_similarity(x[u], x[v], dim=1)


for name in NAMES:
    obj, d = load_sg(name)
    informative, noise = column_masks(obj)
    print(f"{name}  (η = {obj.homophily_coef})")
    for label, cols in [("noise (6)", noise), ("informative (4)", informative)]:
        xs = d.x[:, cols]
        e = edge_cosine(xs, d.edge_index)
        r = random_pair_cosine(xs, d.edge_index.size(1))
        print(f"  {label:16s} | komşu: {e.mean():+.4f} | rastgele çift: {r.mean():+.4f}")