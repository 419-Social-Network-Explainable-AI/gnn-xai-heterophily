"""
    This file investigates why scripts/sg_stats.py is not working correctly inside the container.
    The results show that the zipped class was renamed after the archive was created, causing torch_load to throw an error.
"""

import torch, zipfile

for f in ["SG-Base.pt", "SG-Heterophilic.pt"]: 
    print(f)
    if zipfile.is_zipfile(f):
        with zipfile.ZipFile(f) as z:
            pkl = [n for n in z.namelist() if n.endswith("data.pkl")][0]
            raw = z.read(pkl)
        print(f"  'ShapeGraph' iceriyor mu = {b'ShapeGraph' in raw}, "
              f"'ShapeGGen' iceriyor mu = {b'ShapeGGen' in raw}")
    try:
        o = torch.load(f)
        print(f"  yukleme OK, tip = {type(o).__name__}")
    except Exception as e:
        print(f"  yukleme FAIL, {type(e).__name__}: {e}")