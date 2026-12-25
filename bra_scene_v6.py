"""Offline bra retrieval experiment. Run python bra_scene_v6.py input.npz NEW_DIR.
NPZ arrays: gallery[N,D], style[N] strings, views[M,D], owner[M] gallery
indices, queries[Q,D], goal[Q,N] boolean targets, probe[P] withheld view
indices, scene_x[S,D], person[S] binary person-presence pseudo-labels.
Supply clean ownership, disjoint scene examples and complete probe style splits.
No pickle, network, production index writes or automatic activation.
"""
import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
import argparse
import json
from pathlib import Path
import numpy as np


def unit(x):
    x = np.asarray(x, dtype=np.float32)
    size = np.linalg.norm(x, axis=1, keepdims=True)
    if not np.isfinite(size).all() or (size < 1e-7).any():
        raise ValueError("Invalid embedding")
    return x / size


def fit(g, v, owner, styles, excluded, x, person):
    # Regularized linear discriminant for person presence.
    x = unit(x)
    if set(person.tolist()) != {0, 1}:
        raise ValueError("Both scene classes required")
    means = np.stack([x[person == c].mean(0) for c in (0, 1)])
    residual = x - means[person.astype(int)]
    eye = np.eye(g.shape[1], dtype=np.float32)
    axis = np.linalg.solve(residual.T @ residual + eye, means[1] - means[0])
    axis = unit(axis[None])[0]
    # Learn within-style variation with equal weight per style.
    sim = (v * g[owner]).sum(1)
    train = (~np.isin(styles[owner], excluded)) & (sim > .38) & (sim < .985)
    keys, inv, counts = np.unique(styles[owner[train]], return_inverse=True,
                                  return_counts=True)
    if len(keys) < 2:
        raise ValueError("Insufficient train styles")
    delta = unit(v[train] - g[owner[train]]) / np.sqrt(counts[inv, None])
    scatter = delta.T @ delta / len(keys)
    # Partial suppression preserves evidence correlated with garment shape.
    scene = eye - .45 * np.outer(axis, axis)
    metric = np.linalg.solve(eye + 12 * scatter, scene).astype("f")
    return scene, metric, axis, means.mean(0), len(keys), int(train.sum())


def ranks(scores, styles, targets):
    result = []
    for row, valid in zip(scores, targets):
        if not valid.any():
            raise ValueError("Target missing")
        # Equal scores share a rank. Collapse duplicate SKU records.
        result.append(1 + len(np.unique(styles[row > row[valid].max() + 1e-6])))
    return np.asarray(result)


def search(query, gallery, styles, views, owner, metric, top_k=5):
    """Return (style, cosine, primary row, winning view or -1) for one query."""
    if top_k < 1 or len(styles) != len(gallery) or len(views) != len(owner):
        raise ValueError("Invalid search arguments")
    q = unit(unit(np.asarray(query).reshape(1, -1)) @ metric)[0]
    scores = unit(unit(gallery) @ metric) @ q
    winner = np.full(len(styles), -1)
    if len(views):
        for t, score in enumerate(unit(unit(views) @ metric) @ q):
            j = owner[t]
            if not 0 <= j < len(scores):
                raise ValueError("Invalid owner")
            if score > scores[j]:
                scores[j], winner[j] = score, t
    found = {}
    for j in np.argsort(-scores, kind="stable"):
        style = str(styles[j])
        found.setdefault(style, (style, float(scores[j]), int(j), int(winner[j])))
        if len(found) == top_k:
            break
    return list(found.values())


def evaluate(d, folder):
    g, v, q = (unit(d[k]) for k in ("gallery", "views", "queries"))
    labels, owner, probe, goal = (d[k] for k in ("style", "owner", "probe", "goal"))
    for idx, size in ((owner, len(g)), (probe, len(v))):
        if idx.dtype.kind not in "iu" or idx.min() < 0 or idx.max() >= size:
            raise ValueError("Invalid row references")
    if goal.shape != (len(q), len(g)) or goal.dtype != bool:
        raise ValueError("Invalid targets")
    probe_labels = labels[owner[probe]]
    held = labels[goal.any(0)]
    if np.intersect1d(held, probe_labels).size:
        raise ValueError("Overlapping evaluation sets")
    scene, metric, axis, center, n, m = fit(
        g, v, owner, labels, np.union1d(held, probe_labels), d["scene_x"], d["person"])
    results = {"train_styles": n, "train_pairs": m}
    detail = {}
    for name, matrix in (("base", np.eye(g.shape[1], dtype="f")),
                         ("scene", scene), ("metric", metric)):
        gallery = unit(g @ matrix)
        query = unit(q @ matrix)
        primary = query @ gallery.T
        multi = primary.copy()
        # No probe can retrieve itself: secondary evaluation uses primary only.
        for j, col in enumerate(unit(v @ matrix) @ query.T):
            k = owner[j]
            multi[:, k] = np.maximum(multi[:, k], col)
        tests = {"primary": ranks(primary, labels, goal),
                 "multi": ranks(multi, labels, goal),
                 "probe": ranks(unit(v[probe] @ matrix) @ gallery.T, labels,
                                probe_labels[:, None] == labels)}
        for task, r in tests.items():
            key = name + "_" + task
            detail[key] = r
            results[key] = [int((r <= k).sum()) for k in (1, 5, 20, 100)]
    folder.mkdir(parents=True, exist_ok=False)
    np.savez(folder / "model.npz", scene=scene, metric=metric, axis=axis, center=center)
    np.savez(folder / "ranks.npz", **detail)
    report = json.dumps(results, indent=2)
    (folder / "metrics.json").write_text(report, encoding="utf8")
    print(results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with np.load(args.dataset, allow_pickle=False) as data:
        evaluate(data, args.output)
