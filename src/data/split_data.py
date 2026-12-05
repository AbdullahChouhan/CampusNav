"""Create balanced, leak-free train/val/test splits using hybrid group + temporal-block splitting.

- Classes with >= 3 independent recordings are split strictly by whole `recording_id` (zero video overlap).
- Classes with 1-2 recordings use contiguous chronological blocks separated by a temporal guard band
  so consecutive/adjacent frames never leak across splits while all classes appear in train/val/test.
"""

from pathlib import Path
import numpy as np
import pandas as pd
import yaml


def temporal_block_split(
    sub_df: pd.DataFrame,
    ratios: tuple[float, ...],
    guard_sec: float,
) -> list[pd.DataFrame]:
    """Split a single recording's class frames into contiguous chronological blocks with guard gaps."""
    ordered = sub_df.sort_values("timestamp_sec").reset_index(drop=True)
    ts = ordered["timestamp_sec"].to_numpy(dtype=np.float64)
    t_min, t_max = float(ts[0]), float(ts[-1])
    span = t_max - t_min

    k = len(ratios)
    usable = max(0.0, span - guard_sec * (k - 1))
    blocks: list[pd.DataFrame] = []

    cursor = t_min
    for idx, r in enumerate(ratios):
        seg_len = usable * r
        lo = cursor
        hi = t_max if idx == k - 1 else cursor + seg_len
        mask = (ts >= lo - 1e-6) & (ts <= hi + 1e-6)
        blk = ordered.loc[mask].copy()
        blocks.append(blk)
        cursor = hi + guard_sec

    # Fallback if a very short clip ended up with an empty block due to guard band
    if any(len(b) == 0 for b in blocks):
        n = len(ordered)
        splits = []
        start = 0
        for idx, r in enumerate(ratios):
            end = (
                n
                if idx == k - 1
                else max(start + 1, min(n - (k - 1 - idx), start + int(round(n * r))))
            )
            splits.append(ordered.iloc[start:end].copy())
            start = end
        return splits

    return blocks


def _score_assignment(
    split_counts: np.ndarray,
    totals: np.ndarray,
    target: np.ndarray,
) -> float:
    """Compute balance loss plus a heavy penalty for any class missing from a split."""
    empty_penalty = 100.0 * float(np.sum(split_counts == 0))
    props = split_counts / totals[None, :]
    err = float(np.mean((props - target[:, None]) ** 2))
    train_deficit = np.maximum(0.0, 0.45 - props[0])
    return empty_penalty + err + 2.0 * float(np.sum(train_deficit ** 2))


def find_hybrid_balanced_split(
    df: pd.DataFrame,
    train_ratio: float,
    val_ratio: float,
    test_ratio: float,
    guard_sec: float,
    seed: int,
    n_restarts: int = 12,
    n_steps: int = 3000,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Combine guard-banded temporal blocks for 1-2 recording classes with local-search group splitting."""
    classes = sorted(df["location_label"].unique())
    rec_per_class = df.groupby("location_label")["recording_id"].nunique()

    sparse_classes = sorted(rec_per_class[rec_per_class < 3].index.tolist())
    group_classes = sorted(rec_per_class[rec_per_class >= 3].index.tolist())

    fixed_parts: list[list[pd.DataFrame]] = [[], [], []]  # train, val, test
    consumed_indices: set[int] = set()
    pinned_recs: dict[str, int] = {}

    # 1. Handle sparse classes (< 3 recordings) with guard-banded temporal blocks
    for cls in sparse_classes:
        cls_df = df[df["location_label"] == cls]
        rec_counts = cls_df.groupby("recording_id").size().sort_values(ascending=False)
        recs = rec_counts.index.tolist()

        if len(recs) == 1:
            rid = recs[0]
            sub = cls_df[cls_df["recording_id"] == rid]
            tr_b, va_b, te_b = temporal_block_split(
                sub, (train_ratio, val_ratio, test_ratio), guard_sec=guard_sec
            )
            fixed_parts[0].append(tr_b)
            fixed_parts[1].append(va_b)
            fixed_parts[2].append(te_b)
            consumed_indices.update(sub.index.tolist())
        elif len(recs) == 2:
            r_train, r_eval = recs[0], recs[1]
            sub_train = cls_df[cls_df["recording_id"] == r_train]
            sub_eval = cls_df[cls_df["recording_id"] == r_eval]

            if r_train not in pinned_recs:
                pinned_recs[r_train] = 0
                fixed_parts[0].append(sub_train)
            else:
                fixed_parts[pinned_recs[r_train]].append(sub_train)

            val_share = val_ratio / (val_ratio + test_ratio)
            va_b, te_b = temporal_block_split(
                sub_eval, (val_share, 1.0 - val_share), guard_sec=guard_sec
            )
            fixed_parts[1].append(va_b)
            fixed_parts[2].append(te_b)
            consumed_indices.update(sub_train.index.tolist())
            consumed_indices.update(sub_eval.index.tolist())

    # 2. Optimize whole-recording assignment for all remaining rows via multi-restart local search
    rem_df = df.drop(index=list(consumed_indices))
    rem_rec_ids = sorted(rem_df["recording_id"].unique())
    n_recs = len(rem_rec_ids)
    n_cls = len(group_classes)
    cls_to_i = {c: i for i, c in enumerate(group_classes)}

    counts = np.zeros((n_recs, n_cls), dtype=np.float64)
    for r_i, rid in enumerate(rem_rec_ids):
        vc = rem_df.loc[rem_df["recording_id"] == rid, "location_label"].value_counts()
        for cls_name, cnt in vc.items():
            if cls_name in cls_to_i:
                counts[r_i, cls_to_i[cls_name]] = cnt

    totals = counts.sum(axis=0)
    target = np.array([train_ratio, val_ratio, test_ratio], dtype=np.float64)

    pinned_idx = {
        i: pinned_recs[rid] for i, rid in enumerate(rem_rec_ids) if rid in pinned_recs
    }
    movable_indices = [i for i in range(n_recs) if i not in pinned_idx]

    rng = np.random.default_rng(seed)
    best_score = float("inf")
    best_assign = None

    for _ in range(n_restarts):
        assign = rng.choice(3, size=n_recs, p=target)
        for idx, split_id in pinned_idx.items():
            assign[idx] = split_id

        split_counts = np.zeros((3, n_cls), dtype=np.float64)
        for i in range(n_recs):
            split_counts[assign[i]] += counts[i]

        cur_score = _score_assignment(split_counts, totals, target)

        for _ in range(n_steps):
            if rng.random() < 0.5 or len(movable_indices) < 2:
                # Move a single movable recording to another split
                r_i = movable_indices[int(rng.integers(len(movable_indices)))]
                old_s = int(assign[r_i])
                new_s = (old_s + int(rng.integers(1, 3))) % 3

                split_counts[old_s] -= counts[r_i]
                split_counts[new_s] += counts[r_i]
                cand_score = _score_assignment(split_counts, totals, target)

                if cand_score <= cur_score:
                    assign[r_i] = new_s
                    cur_score = cand_score
                else:
                    split_counts[new_s] -= counts[r_i]
                    split_counts[old_s] += counts[r_i]
            else:
                # Swap split assignments between two movable recordings
                a, b = rng.choice(len(movable_indices), size=2, replace=False)
                r_i, r_j = movable_indices[int(a)], movable_indices[int(b)]
                s_i, s_j = int(assign[r_i]), int(assign[r_j])
                if s_i == s_j:
                    continue

                split_counts[s_i] += counts[r_j] - counts[r_i]
                split_counts[s_j] += counts[r_i] - counts[r_j]
                cand_score = _score_assignment(split_counts, totals, target)

                if cand_score <= cur_score:
                    assign[r_i], assign[r_j] = s_j, s_i
                    cur_score = cand_score
                else:
                    split_counts[s_i] += counts[r_i] - counts[r_j]
                    split_counts[s_j] += counts[r_j] - counts[r_i]

        if (split_counts > 0).all() and cur_score < best_score:
            best_score = cur_score
            best_assign = assign.copy()

    if best_assign is None:
        raise RuntimeError(
            "Could not find a leak-free group split covering all >=3-recording classes."
        )

    final_splits = []
    for s in range(3):
        recs_s = {rem_rec_ids[i] for i in range(n_recs) if best_assign[i] == s}
        parts = list(fixed_parts[s])
        if recs_s:
            parts.append(rem_df[rem_df["recording_id"].isin(recs_s)])
        split_df = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=df.columns)
        final_splits.append(split_df)

    train_df, val_df, test_df = final_splits

    # Strict zero-recording-leakage assertion for every >=3-recording class
    for cls in group_classes:
        tr_r = set(train_df.loc[train_df["location_label"] == cls, "recording_id"])
        va_r = set(val_df.loc[val_df["location_label"] == cls, "recording_id"])
        te_r = set(test_df.loc[test_df["location_label"] == cls, "recording_id"])
        assert tr_r.isdisjoint(va_r), f"Leakage in {cls} between train and val"
        assert tr_r.isdisjoint(te_r), f"Leakage in {cls} between train and test"
        assert va_r.isdisjoint(te_r), f"Leakage in {cls} between val and test"

    # Every class must appear in all three splits
    for name, sdf in [("train", train_df), ("val", val_df), ("test", test_df)]:
        missing = set(classes) - set(sdf["location_label"].unique())
        assert not missing, f"Split '{name}' is missing classes: {sorted(missing)}"

    return train_df, val_df, test_df


def main() -> None:
    with open("params.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    seed = int(cfg["seed"])
    data_cfg = cfg["data"]
    df = pd.read_csv(data_cfg["manifest_csv"])

    train_df, val_df, test_df = find_hybrid_balanced_split(
        df=df,
        train_ratio=float(data_cfg["train_ratio"]),
        val_ratio=float(data_cfg["val_ratio"]),
        test_ratio=float(data_cfg["test_ratio"]),
        guard_sec=float(data_cfg.get("temporal_guard_sec", 2.0)),
        seed=seed,
    )

    splits_dir = Path(data_cfg["splits_dir"])
    splits_dir.mkdir(parents=True, exist_ok=True)
    train_df.to_csv(splits_dir / "train.csv", index=False)
    val_df.to_csv(splits_dir / "val.csv", index=False)
    test_df.to_csv(splits_dir / "test.csv", index=False)

    print(
        f"Hybrid splits saved -> "
        f"train: {len(train_df)} ({train_df['location_label'].nunique()} classes), "
        f"val: {len(val_df)} ({val_df['location_label'].nunique()} classes), "
        f"test: {len(test_df)} ({test_df['location_label'].nunique()} classes)"
    )


if __name__ == "__main__":
    main()
