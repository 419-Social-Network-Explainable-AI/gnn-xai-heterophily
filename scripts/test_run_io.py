"""
Step 1.3.4 gidiş-dönüş testi: küçük bir model eğitilir, save_run ile kaydedilir, load_run ile
geri yüklenir ve yüklenen modelin aynı girdiye aynı çıktıyı verdiği kontrol edilir.
Veri dosyası gerektirmez (rastgele küçük bir graf kullanır), graphxai gerektirir.

Çalıştırma (container içinde): cd /scripts && python -m unittest test_run_io -v
"""
import json
import os
import shutil
import tempfile
import unittest

import torch

import run_io

CONFIG = {"class": "GIN_3layer_basic", "input_feat": 11, "hidden": 16, "classes": 2,
          "optimizer": "Adam", "lr": 0.01, "weight_decay": 0.00001, "epochs": 5}


def random_graph(n=60, m=200, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(n, CONFIG["input_feat"], generator=g)
    edge_index = torch.randint(0, n, (2, m), generator=g)
    y = torch.randint(0, 2, (n,), generator=g)
    return x, edge_index, y


def tiny_trained_model(x, edge_index, y):
    torch.manual_seed(0)
    model = run_io.build_model(CONFIG)
    optimizer = torch.optim.Adam(model.parameters(), lr=CONFIG["lr"])
    history = []
    for epoch in range(1, CONFIG["epochs"] + 1):
        model.train()
        optimizer.zero_grad()
        loss = torch.nn.functional.cross_entropy(model(x, edge_index), y)
        loss.backward()
        optimizer.step()
        history.append({"epoch": epoch, "loss": float(loss)})
    model.eval()
    return model, history


class TestRoundTrip(unittest.TestCase):
    def setUp(self):
        self.root = tempfile.mkdtemp()
        self.x, self.edge_index, self.y = random_graph()
        self.model, self.history = tiny_trained_model(self.x, self.edge_index, self.y)
        with torch.no_grad():
            self.out = self.model(self.x, self.edge_index)
        self.path = run_io.run_dir("SG-Base", "gin", "disjoint", 3, root=self.root)
        self.meta = {"graph": "SG-Base", "model": "gin", "split": "disjoint", "seed": 3,
                     "config": CONFIG, "selected_epoch": 5, "accuracy": {"test": 0.5}}
        run_io.save_run(self.path, self.model, self.meta, self.out.softmax(dim=1), self.y, self.history)

    def tearDown(self):
        shutil.rmtree(self.root)

    def test_folder_layout(self):
        self.assertTrue(self.path.endswith(os.path.join("SG-Base", "gin", "disjoint", "seed3")))
        for name in run_io.FILES:
            self.assertTrue(os.path.exists(os.path.join(self.path, name)), name)

    def test_same_output_after_reload(self):
        model, meta, predictions = run_io.load_run(self.path)
        self.assertFalse(model.training, "load_run modeli eval modunda döndürmeli")
        with torch.no_grad():
            reloaded = model(self.x, self.edge_index)
        self.assertTrue(torch.equal(reloaded, self.out))

    def test_predictions_and_meta(self):
        _, meta, predictions = run_io.load_run(self.path)
        self.assertTrue(torch.allclose(predictions["probs"], self.out.softmax(dim=1)))
        self.assertTrue(torch.equal(predictions["pred"], self.out.argmax(dim=1)))
        self.assertTrue(torch.equal(predictions["y"], self.y))
        for key, value in self.meta.items():
            self.assertEqual(meta[key], value)
        for key in ("format_version", "git_commit", "env"):
            self.assertIn(key, meta)

    def test_history(self):
        history = run_io.load_history(self.path)
        self.assertEqual(len(history), CONFIG["epochs"])
        self.assertAlmostEqual(history[-1]["loss"], self.history[-1]["loss"], places=6)

    def test_incomplete_run_is_rejected(self):
        os.remove(os.path.join(self.path, "meta.json"))
        self.assertFalse(run_io.is_complete(self.path))
        with self.assertRaises(FileNotFoundError):
            run_io.load_run(self.path)

    def test_overwrite(self):
        meta = dict(self.meta, selected_epoch=4)
        run_io.save_run(self.path, self.model, meta, self.out.softmax(dim=1), self.y, self.history)
        with open(os.path.join(self.path, "meta.json")) as f:
            self.assertEqual(json.load(f)["selected_epoch"], 4)

    def test_size_under_limit(self):
        size = sum(os.path.getsize(os.path.join(self.path, f)) for f in os.listdir(self.path))
        self.assertLess(size, 1_000_000)


if __name__ == "__main__":
    unittest.main()
