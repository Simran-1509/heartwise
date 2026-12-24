"""Rebuild and independently verify the published experiment and browser scores.

Run from the project directory with: python -m unittest discover -s tests -v
The JavaScript checks use only Node.js built-ins and skip if Node is absent.
"""
import json
from pathlib import Path
import shutil
import subprocess
import sys
import unittest

import numpy as np
from sklearn.base import clone
from sklearn.metrics import (
    accuracy_score, confusion_matrix, f1_score, precision_score, recall_score,
    roc_auc_score, roc_curve,
)
from sklearn.model_selection import StratifiedKFold, train_test_split

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import train  # noqa: E402

KEYS = ("rf", "lr", "svm")


def metrics(pipe, x, y, key):
    """Use native sklearn class decisions and raw ranking signals."""
    labels = pipe.predict(x)
    rank = pipe.decision_function(x) if key == "svm" else pipe.predict_proba(x)[:, 1]
    return {
        "accuracy": accuracy_score(y, labels),
        "precision": precision_score(y, labels),
        "recall": recall_score(y, labels),
        "f1": f1_score(y, labels),
        "auc": roc_auc_score(y, rank),
    }, labels, rank


class TestModels(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bundle = json.loads((ROOT / "data/model.json").read_text(encoding="utf-8"))
        cls.report = json.loads((ROOT / "validation.json").read_text(encoding="utf-8"))
        cls.new_bundle, cls.new_report, cls.pipes = train.build()
        cls.x, cls.y = train.load_data()
        cls.tr, cls.te = train_test_split(
            np.arange(len(cls.y)), stratify=cls.y, random_state=42, test_size=0.2
        )

    def test_data_and_holdout(self):
        raw = np.genfromtxt(ROOT / "data/cleveland.csv", delimiter=",", skip_header=1)
        self.assertEqual(raw.shape, (303, 14))
        np.testing.assert_array_equal(self.x, raw[:, :13])
        np.testing.assert_array_equal(self.y, raw[:, 13] > 0)
        np.testing.assert_array_equal(np.isnan(self.x).sum(axis=0), [0] * 11 + [4, 2])
        np.testing.assert_array_equal(self.report["test_indices"], self.te)
        np.testing.assert_array_equal(np.bincount(self.y[self.te]), [33, 28])
        np.testing.assert_array_equal(np.bincount(self.y[self.tr]), [131, 111])
        self.assertFalse(set(self.te) & set(self.tr))

    def test_training_only_reference(self):
        expected = []
        for index, column in enumerate(self.x[self.tr].T):
            if index in [0, 3, 4, 7, 9]:
                median = np.nanmedian(column)
                expected.append(median if index == 9 else np.floor(median + 0.5))
            else:
                observed = column[np.isfinite(column)].astype(int)
                expected.append(np.bincount(observed).argmax())
        np.testing.assert_allclose(self.bundle["reference"], expected)

    def test_cv_and_default(self):
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        folds = list(cv.split(self.x[self.tr], self.y[self.tr]))
        checked = []
        for index, (fit, val) in enumerate(folds):
            a, b = self.tr[fit], self.tr[val]
            np.testing.assert_array_equal(self.report["fold_validation_indices"][index], b)
            self.assertFalse(set(a) & set(b))
            self.assertFalse(set(self.te) & (set(a) | set(b)))
            checked.extend(b)
        self.assertCountEqual(checked, self.tr)
        mean_auc = {}
        for key in KEYS:
            result = self.report["models"][key]
            scores = []
            for fold, (fit, val) in enumerate(folds):
                a, b = self.tr[fit], self.tr[val]
                pipe = clone(self.pipes[key]).fit(self.x[a], self.y[a])
                row, _, _ = metrics(pipe, self.x[b], self.y[b], key)
                for name, value in row.items():
                    self.assertAlmostEqual(value, result["folds"][fold][name])
                scores.append(row)
            for name in scores[0]:
                values = [row[name] for row in scores]
                np.testing.assert_allclose(result["cv"][name], [np.mean(values), np.std(values)])
            mean_auc[key] = np.mean([row["auc"] for row in scores])
        winner = max(mean_auc, key=mean_auc.get)
        self.assertEqual(self.report["default"], winner)
        self.assertEqual(self.bundle["default"], winner)

    def test_held_out_metrics_and_roc(self):
        x, y = self.x[self.te], self.y[self.te]
        for key in KEYS:
            result = self.report["models"][key]
            pipe = clone(self.pipes[key]).fit(self.x[self.tr], self.y[self.tr])
            computed, labels, rank = metrics(pipe, x, y, key)
            for name, value in computed.items():
                self.assertAlmostEqual(result["test"][name], value)
            np.testing.assert_array_equal(result["matrix"], confusion_matrix(y, labels))
            fpr, tpr, _ = roc_curve(y, rank, drop_intermediate=False)
            np.testing.assert_allclose(result["roc"], np.column_stack([fpr, tpr]))

    def test_rebuild_matches_export(self):
        # Allow tiny differences in floating-point fits across platforms.
        def compare(saved, rebuilt):
            if isinstance(saved, dict):
                self.assertEqual(set(saved), set(rebuilt))
                for k in saved:
                    compare(saved[k], rebuilt[k])
            elif isinstance(saved, list):
                self.assertEqual(len(saved), len(rebuilt))
                for a, b in zip(saved, rebuilt):
                    compare(a, b)
            elif isinstance(saved, float):
                self.assertAlmostEqual(saved, rebuilt, places=7)
            else:
                self.assertEqual(saved, rebuilt)

        compare(self.bundle, self.new_bundle)
        compare(self.report, self.new_report)

    @unittest.skipUnless(shutil.which("node"), "Node.js is optional for browser parity checks")
    def test_javascript_scores_and_explanations(self):
        complete = self.x[np.isfinite(self.x).all(axis=1)]
        self.assertEqual(len(complete), 297)
        synthetic = [
            [29, 0, 1, 94, 126, 0, 0, 71, 0, 0, 1, 0, 3],
            [77, 1, 4, 200, 564, 1, 2, 202, 1, 6.2, 3, 3, 7],
            [49, 1, 2, 123, 211, 0, 1, 160, 1, 2.7, 2, 1, 6],
            self.bundle["reference"],
        ]
        cases = np.vstack([complete, synthetic])
        script = """
            const fs = require("node:fs");
            const assert = require("node:assert/strict");
            require("./web/score.js");
            const model = JSON.parse(fs.readFileSync("data/model.json", "utf8"));
            const rows = JSON.parse(fs.readFileSync(0, "utf8"));
            const { score, explain } = HeartEngine;
            const probe = model.reference;
            assert.throws(() => score(model, "unknown", probe));
            for (const bad of [null, {}, [], probe.slice(1), [...probe, 0], new Array(13)]) {
                assert.throws(() => score(model, "rf", bad));
            }
            for (const [index, value] of [[0, NaN], [0, Infinity], [0, "55"], [0, null],
                [0, 28], [1, 2], [2, 0], [3, 201], [4, 126.5], [5, -1], [6, 3],
                [7, 70], [8, true], [9, 0.23], [9, 6.3], [10, 4], [11, 4], [12, 4]]) {
                const bad = probe.slice();
                bad[index] = value;
                assert.throws(() => score(model, "rf", bad));
            }
            const out = {};
            for (const key of ["lr", "rf", "svm"]) {
                out[key] = rows.map(row => {
                    Object.freeze(row);
                    return [score(model, key, row), ...explain(model, key, row)];
                });
            }
            process.stdout.write(JSON.stringify(out));
        """
        process = subprocess.run(
            ["node", "-e", script], text=True, input=json.dumps(cases.tolist(), allow_nan=False),
            stdout=subprocess.PIPE, cwd=ROOT, check=True, timeout=60,
        )
        browser = json.loads(process.stdout)
        changed = np.repeat(cases[:, None, :], 13, axis=1)
        changed[:, np.arange(13), np.arange(13)] = self.bundle["reference"]
        for key in KEYS:
            pipeline = self.pipes[key]
            scores = train.score(pipeline, cases)
            other = train.score(pipeline, changed.reshape(-1, 13)).reshape(-1, 13)
            deltas = scores[:, None] - other
            self.assertTrue(np.all((scores >= 0) & (scores <= 100)))
            expected = np.column_stack([scores, deltas])
            np.testing.assert_allclose(browser[key], expected, atol=1e-8, rtol=0)


if __name__ == "__main__":
    unittest.main()
