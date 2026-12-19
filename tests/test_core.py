import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from pandas.testing import assert_frame_equal

from src import data, gnn, metrics, reporting, simulation
from src.graph_ablations import operator, normalize, shuffle
from src.preprocessing import Scale
from src.training import train_one
from src.statistical_analysis import draws


class Contracts(unittest.TestCase):
    def test_alignment(self):
        idx = data.keys(["s"])
        frame = idx.to_frame(index=False)
        frame["value"] = frame.node_id**2
        assert_frame_equal(
            data.aligned(frame.sample(frac=1, random_state=4), idx),
            frame.set_index(data.KEY),
        )
        for bad in [frame.iloc[1:], pd.concat([frame, frame.iloc[:1]])]:
            with self.assertRaises(ValueError):
                data.aligned(bad, idx)

    def test_subject_isolation(self):
        frame = pd.DataFrame(
            dict(
                subject_id=[f"sub-{i:03d}" for i in range(140)],
                split=["train"] * 84 + ["val"] * 28 + ["test"] * 28,
                n_nodes=68,
                modality_B_available=1,
            )
        )
        frame.loc[100, "subject_id"] = "sub-000"
        with patch("pandas.read_csv", return_value=frame), self.assertRaises(
            ValueError
        ):
            data.subjects(Path("."))

    def test_graph(self):
        rng = np.random.default_rng(5)
        g = np.triu(rng.random((3, 8, 8)), 1)
        g = g + g.transpose(0, 2, 1)
        h = shuffle(g, 1)
        np.testing.assert_allclose(np.sort(h.sum(2)), np.sort(g.sum(2)))
        np.testing.assert_allclose(np.linalg.eigvalsh(h), np.linalg.eigvalsh(g))
        self.assertFalse(np.allclose(g, h))
        x = rng.normal(size=(3, 8, 4))
        np.testing.assert_allclose(operator(g, "identity", 1) @ x, x)
        g[0] = 0
        np.testing.assert_allclose(normalize(g).sum(2), 1)
        np.testing.assert_allclose((normalize(g) @ x)[0], x[0])
        np.testing.assert_allclose((normalize(g) @ x)[1], normalize(g[1]) @ x[1])

    def test_gradient(self):
        rng = np.random.default_rng(70)
        params = gnn.initialize(2, 3, rng)
        args = (
            rng.normal(size=(2, 4, 2)),
            normalize(rng.random((2, 4, 4))),
            rng.integers(2, size=(2, 4)),
            1.0,
            3.0,
            0.001,
        )
        _, grad = gnn.objective(params, *args)
        for w, dw in zip(params, grad):
            for i in np.ndindex(w.shape):
                original = w[i]
                w[i] = original + 1e-6
                hi = gnn.objective(params, *args)[0]
                w[i] = original - 1e-6
                lo = gnn.objective(params, *args)[0]
                w[i] = original
                self.assertAlmostEqual((hi - lo) / 2e-6, dw[i], places=6)

    def test_metrics_and_bootstrap(self):
        y = np.array([[0, 1, 1, 0], [1, 0, 0, 0]])
        p = np.array([[0.8, 0.8, 0.5, 0.4], [0.5, 0.4, 0.3, 0.2]])
        np.testing.assert_allclose(metrics.dice(y, p), [0.5, 1])
        np.testing.assert_allclose(metrics.dice(y, np.ones_like(p)), [0.5, 1])
        self.assertEqual(metrics.score(y, y)["ap"], 1)
        self.assertEqual(metrics.score(y, y)["auroc"], 1)
        self.assertAlmostEqual(metrics.ap(y, np.ones_like(p)), 3 / 8)
        for m, row in zip(
            [[1, 1], [2, 0], [0, 2]], draws(y, p, np.array([[1, 1], [2, 0], [0, 2]]))
        ):
            sc = metrics.score(np.repeat(y, m, axis=0), np.repeat(p, m, axis=0))
            np.testing.assert_allclose(row, [sc[k] for k in metrics.NAMES])

    def test_export(self):
        ids = [f"s{i:02}" for i in range(28)]
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "predictions.csv"
            reporting.export(path, ids, np.ones((28, 68)) * 0.1)
            frame = pd.read_csv(path)
            for wrong in [
                frame.iloc[::-1],
                frame.iloc[1:],
                frame.assign(node_id=0),
                frame.assign(prob_abnormal=np.nan),
                frame.assign(prob_abnormal=1.1),
                frame.assign(extra=1),
                frame.assign(subject_id="wrong"),
            ]:
                with self.assertRaises(ValueError):
                    reporting.validate(wrong, ids)


@unittest.skipUnless(
    (Path(os.getenv("P2_DATA", "data")) / "subjects.csv").exists(),
    "Place data or set P2_DATA",
)
class Integration(unittest.TestCase):
    def test_pipeline(self):
        root = Path(os.getenv("P2_DATA", "data"))
        read = pd.read_csv

        def allowed(*args, **kwargs):
            if args[0].name in ["subjects.csv", "node_labels.csv"]:
                self.assertTrue(
                    {"resected", "engel_1_seizure_free"}.isdisjoint(kwargs["usecols"])
                )
            return read(*args, **kwargs)

        with patch("pandas.read_csv", side_effect=allowed):
            train, val = data.load(root, "train"), data.load(root, "val")
        scale = Scale.fit(train)
        self.assertFalse(set(train.ids) & set(val.ids))
        x = scale.transform(val)
        self.assertTrue(np.isfinite(x).all())
        self.assertFalse(x[~val.available, :, 6:].any())
        self.assertFalse(x[:, :, :6][np.isnan(val.a)].any())
        np.testing.assert_allclose(scale.mean[:6], np.nanmean(train.a, axis=(0, 1)))
        cfg = json.loads(Path("configs/default.json").read_text())["network"]
        cfg["epochs"] = 3

        def run():
            return train_one(train, val, scale, cfg, 19, mode="B").predict(val, scale)

        p = run()
        np.testing.assert_array_equal(p, run())
        np.testing.assert_allclose(p[~val.available], train.y.mean())
        fused = simulation.fuse(
            val,
            {"real": p[None]},
            {
                "real": simulation.calibrator(p, val.y),
                "simulation": simulation.calibrator(val.sim, val.y),
            },
            0.5,
            -1,
        )
        np.testing.assert_allclose(fused["average"], fused["informed"])
