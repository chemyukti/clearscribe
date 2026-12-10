"""Convert the word-error detector (scikit-learn HistGradientBoostingClassifier, saved with joblib) into
plain arrays, so the app can run it with numpy alone and without unpickling.

    python -m clearscribe_app.tools.export_detector path/to/error_detector/model.joblib

Writes clearscribe_app/assets/error_detector.npz (see clearscribe_app/risk.py for how it is read).
"""

import sys
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parents[1] / "assets" / "error_detector.npz"


def main(path):
    import joblib

    saved = joblib.load(path)
    model, features = saved["model"], list(saved["features"])
    if len(model.classes_) != 2:
        raise SystemExit("expected a binary classifier")
    nodes, offsets = [], [0]
    for (tree,) in model._predictors:
        n = tree.nodes
        if n["is_categorical"].any():
            raise SystemExit("categorical splits are not supported")
        nodes.append(n)
        offsets.append(offsets[-1] + len(n))
    n = np.concatenate(nodes)
    np.savez_compressed(
        OUT, features=np.array(features), baseline=np.float64(np.ravel(model._baseline_prediction)[0]),
        offsets=np.array(offsets, np.int64), feature=n["feature_idx"].astype(np.int16),
        threshold=n["num_threshold"].astype(np.float64), missing_left=n["missing_go_to_left"].astype(bool),
        left=n["left"].astype(np.int32), right=n["right"].astype(np.int32), leaf=n["is_leaf"].astype(bool),
        value=n["value"].astype(np.float64))
    print(f"{len(nodes)} trees, {len(n)} nodes -> {OUT}")


if __name__ == "__main__":
    main(sys.argv[1])
