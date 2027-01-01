import json
import os
from pathlib import Path
import pickle
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch

import analyse
import experiment
import train


class Research(unittest.TestCase):
    def test_math(self):
        b = train.DiscountedUCB(2, 2, .5)
        for i, r in [(0, 10), (1, 8), (0, 5)]:
            b.update_rewards(i, r)
        np.testing.assert_allclose(b.loader_counts, [1.25, .5])
        np.testing.assert_allclose(b.loader_rewards, [7.5, 4])
        stats = train.statistics(b)
        self.assertAlmostEqual(stats["mean"][0], 7.5/1.25001)
        self.assertAlmostEqual(stats["bonus"][1], 2*np.sqrt(np.log(1.75)/.50001))
        self.assertEqual(b.select_loader(), 1)

    def test_equivalence(self):
        a, b = train.UCBLoaderSelector(11, 2), train.DiscountedUCB(11, 2, 1)
        for t in range(300):
            self.assertEqual(a.select_loader(), b.select_loader())
            for policy in (a, b):
                policy.update_rewards(policy.select_loader(), t % 13)
            self.assertEqual(train.statistics(a), train.statistics(b))

    def test_stability(self):
        b = train.DiscountedUCB(3, 2, 1e-200)
        for i in range(3):
            self.assertEqual(b.select_loader(), i)
            b.update_rewards(i, 99)
        self.assertEqual(b.select_loader(), 0)
        self.assertTrue(np.isfinite(train.statistics(b)["score"]).all())
        for g in [0, -1, 2, np.nan]:
            with self.assertRaises(ValueError):
                train.make_selector(2, "discounted_ucb", g)
        with self.assertRaises(ValueError):
            train.make_selector(2, "ucb", .9)

    def test_logging(self):
        config = dict(tier="simulation", method="ucb", gamma=1., seed=3, epochs=30, noise=4)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for _ in range(2):
                experiment.run(config, root)
            traces = []
            for folder in root.iterdir():
                self.assertEqual(json.loads((folder/"meta.json").read_text())["status"], "complete")
                rows = list(map(json.loads, (folder/"epochs.jsonl").read_text().splitlines()))
                for row in rows:
                    row.pop("seconds")
                traces.append(rows)
            self.assertEqual(traces[0], traces[1])
            with patch("experiment.simulate", side_effect=KeyboardInterrupt):
                with self.assertRaises(KeyboardInterrupt):
                    experiment.run(config, root)
            self.assertIn("interrupted", [json.loads(p.read_text())["status"] for p in root.glob("*/meta.json")])

    def test_loop(self):
        torch.set_num_threads(2)
        x = torch.utils.data.TensorDataset(torch.ones(4, 2), torch.zeros(4, dtype=torch.long))
        loader = torch.utils.data.DataLoader(x, batch_size=2)
        traces = []
        for method, gamma in [("ucb", 1.), ("discounted_ucb", 1.), ("discounted_ucb", .9)]:
            torch.manual_seed(42)
            model = torch.nn.Linear(2, 2)
            env = (model, "cpu", torch.optim.SGD(model.parameters(), lr=0),
                   torch.nn.CrossEntropyLoss(), [loader]*2, loader, loader, None)
            rows = []
            with patch("train.setup_env", return_value=env):
                train.train(5, "fixture", "", 0, 5, False, "", 1, False,
                            bandit_strategy=method, discount_factor=gamma, log=rows.append)
            self.assertTrue(rows[3]["triggered"])
            self.assertEqual([r["arm"] for r in rows[:2]], [0, 1])
            self.assertAlmostEqual(sum(rows[-1]["count"]), sum(gamma**i for i in range(5)))
            traces.append(rows)
        self.assertEqual(traces[0], traces[1])

    @unittest.skipUnless(os.getenv("ALEXNET_SMOKE") == "1", "requires cached AlexNet")
    def test_images(self):
        torch.set_num_threads(2)
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, SYNARA_DATA=tmp):
            scores = {}
            for split, size in [("sd2_datasets/car_accidents", 22), ("car_accidents/train", 4),
                                ("car_accidents/test", 1)]:
                for label in ["a", "b"]:
                    folder = Path(tmp)/split/label
                    folder.mkdir(parents=True)
                    for i in range(size):
                        path = folder/f"{i}.png"
                        Image.new("RGB", (32,32), (i, 40, 50)).save(path)
                        if size == 22:
                            keys = "OursComp_1 OursComp_2 OursComp_Avg Mean Median Max Min SSIM PSNR IS FID"
                            scores[path.as_posix()] = dict.fromkeys(keys.split(), i)
            target = Path(tmp)/"usability_scores/scores_car_accidents"
            target.parent.mkdir()
            target.write_bytes(pickle.dumps(scores))
            root = Path(tmp)/"runs"
            config = dict(epochs=1, seed=42, data_version="fixture", noise=None)
            with patch("test.test", side_effect=AssertionError("pilot accessed test")):
                experiment.run(dict(config, tier="pilot", method="ucb", gamma=1.), root)
            for method in ("ucb", "discounted_ucb"):
                experiment.run(dict(config, tier="final", method=method, gamma=1.), root)
            runs = list(analyse.read(root))
            self.assertEqual(len(runs), 3)
            for meta, rows in runs:
                self.assertEqual(len(rows[0]["count"]), 11)
                self.assertEqual("test" in meta, meta["tier"] == "final")
            final = [(m,r) for m,r in runs if m["tier"]=="final"]
            self.assertEqual(final[0][0]["test"], final[1][0]["test"])
            with patch("analyse.out", root), patch("analyse.tables", root), patch("analyse.figure"):
                analyse.analyse("final", final)
            self.assertTrue((root/"final.tex").exists())
