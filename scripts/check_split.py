"""
      Script that checks whether ShapeGGen has same node in train/validation/test sets.
      Also this code prints all attributes of the object
"""

from sg_load import load_sg, NAMES

for f in NAMES:
    o, d = load_sg(f)
    tr, va, te = d.train_mask, d.valid_mask, d.test_mask
    print(f)
    print("  pickle attribute'ları:", sorted(vars(o).keys()))
    print("  train:", int(tr.sum()), "| valid:", int(va.sum()), "| test:", int(te.sum()))
    print("  train ∩ test:", int((tr & te).sum()),
          "| train ∩ valid:", int((tr & va).sum()),
          "| test ∩ valid:", int((te & va).sum()))
    print("  hiçbir split'te olmayan node:", int((~(tr | va | te)).sum()))