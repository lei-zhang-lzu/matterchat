"""Rebuild heplain train/val pairs, keeping the existing test split.

The first create_data call asked for 45,000 pairs, but the 2020-2023 window
already had 192,124 new edges. Negatives are only added when that cap is
higher than the positive count, so the saved labels were all positive.
"""

import pickle
import shutil
import sys
from pathlib import Path

import numpy as np

ROOT = Path(r"F:\cursor_project\cursor_project\materials_concepts")
sys.path.insert(0, str(ROOT / "materials_concepts" / "model"))

from create_data import DataGenerator

DATA = ROOT / "data" / "model" / "heplain" / "data.pkl"
BACKUP = DATA.with_name("data.pkl.allpos")
EDGES_USED = 450_000

old = pickle.load(DATA.open("rb"))
if not BACKUP.exists():
    shutil.copy2(DATA, BACKUP)

generator = DataGenerator(
    str(ROOT / "data" / "graph" / "edges.heplain.pkl"),
    training_data=True,
    year_start=2020,
    year_delta=3,
    verbose=True,
)
X_train, X_val, y_train, y_val = generator.generate(
    edges_used=EDGES_USED,
    train_val_split=0.8,
    min_links=1,
    max_v_degree=None,
)

storage = {
    "year_delta": old["year_delta"],
    "min_links": old["min_links"],
    "max_v_degree": old["max_v_degree"],
    "year_train": 2020,
    "X_train": X_train,
    "y_train": y_train,
    "X_val": X_val,
    "y_val": y_val,
    "year_test": old["year_test"],
    "X_test": old["X_test"],
    "y_test": old["y_test"],
}
with DATA.open("wb") as handle:
    pickle.dump(storage, handle)

for name, y in ("train", y_train), ("val", y_val), ("test", np.asarray(old["y_test"])):
    y = np.asarray(y)
    print(name, "n", len(y), "pos", int((y == 1).sum()), "neg", int((y == 0).sum()))
