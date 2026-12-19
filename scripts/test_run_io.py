"""
Step 1.3.4 gidiş-dönüş testi: küçük bir model kaydedilip geri yüklenir, aynı girdiye aynı çıktıyı vermeli.
Veri dosyası gerektirmez. Çalıştırma: cd /scripts && python -m unittest test_run_io -v
"""
import os
import tempfile
import unittest

import torch

import run_io

CONFIG = {"class": "GIN_3layer_basic", "input_feat": 11, "hidden": 16, "classes": 2}


class TestRoundTrip(unittest.TestCase):
    def test_same_output_after_reload(self):
        torch.manual_seed(0)
        x = torch.randn(50, 11)
        edge_index = torch.randint(0, 50, (2, 150))
        y = torch.randint(0, 2, (50,))
        model = run_io.build_model(CONFIG).eval()
        with torch.no_grad():
            out = model(x, edge_index)

        with tempfile.TemporaryDirectory() as root:
            path = run_io.run_dir("SG-Base", "gin", "disjoint", 3, root=root)
            run_io.save_run(path, model, {"config": CONFIG}, out.softmax(dim=1), y,
                            [{"epoch": 1, "loss": 0.5}])
            loaded, meta, predictions = run_io.load_run(path)
            with torch.no_grad():
                out_loaded = loaded(x, edge_index)

        self.assertTrue(torch.equal(out, out_loaded))
        self.assertFalse(loaded.training)
        self.assertEqual(meta["config"], CONFIG)
        self.assertTrue(torch.equal(predictions["y"], y))
        self.assertTrue(torch.equal(predictions["pred"], out.argmax(dim=1)))


if __name__ == "__main__":
    unittest.main()
