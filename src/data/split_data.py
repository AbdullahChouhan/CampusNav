"""Create balanced, leak-free train/val/test splits grouped by recording_id."""

from pathlib import Path
import numpy as np
import pandas as pd
import yaml


def find_balanced_group_split(
    df: pd.DataFrame,
    train_ratio: float,
    val_ratio: float,
    test_ratio: float,
    seed: int,
    n_trials: int = 8000,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Search group-level assignments minimizing per-class proportion error from target ratios."""
    classes = sorted(df["location_label"].unique())
    rec_ids = sorted(df["recording_id"].unique())
    n_recs = len(rec_ids)
    n_cls = len(classes)
    cls_to_i = {c: i for i, c in enumerate(classes)}

    # Build (n_recs, n_cls) matrix of frame counts per recording and class
    counts = np.zeros((n_recs, n_cls), dtype=np.float64)
    for r_i, rid in enumerate(rec_ids):
        vc = df.loc[df["recording_id"] == rid, "location_label"].value_counts()
        for cls_name, cnt in vc.items():
            counts[r_i, cls_to_i[cls_name]] = cnt

    totals = counts.sum(axis=0)
    target = np.array([train_ratio, val_ratio, test_ratio], dtype=np.float64)

    rng = np.random.default_rng(seed)
    best_score = float("inf")
    best_assign = None

    for _ in range(n_trials):
        assign = rng.choice(3, size=n_recs, p=target)
        split_counts = np.zeros((3, n_cls), dtype=np.float64)
        for s in range(3):
            mask = assign == s
            if mask.any():
                split_counts[s] = counts[mask].sum(axis=0)

        # Every class must appear in train, val, and test
        if (split_counts == 0).any():
            continue

        props = split_counts / totals[None, :]
        # Squared error from target proportions + penalty if any class has <45% in train
        err = np.mean((props - target[:, None]) ** 2)
        train_deficit = np.maximum(0.0, 0.45 - props[0])
        score = float(err + 2.0 * np.sum(train_deficit ** 2))

        if score < best_score:
            best_score = score
            best_assign = assign.copy()

    if best_assign is None:
        raise RuntimeError(
            "Could not find a leak-free group split covering all classes in train, val, and test."
        )

    train_recs = {rec_ids[i] for i in range(n_recs) if best_assign[i] == 0}
    val_recs = {rec_ids[i] for i in range(n_recs) if best_assign[i] == 1}
    test_recs = {rec_ids[i] for i in range(n_recs) if best_assign[i] == 2}

    train_df = df[df["recording_id"].isin(train_recs)].reset_index(drop=True)
    val_df = df[df["recording_id"].isin(val_recs)].reset_index(drop=True)
    test_df = df[df["recording_id"].isin(test_recs)].reset_index(drop=True)
    return train_df, val_df, test_df


def main() -> None:
    with open("params.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    seed = int(cfg["seed"])
    data_cfg = cfg["data"]
    df = pd.read_csv(data_cfg["manifest_csv"])

    train_df, val_df, test_df = find_balanced_group_split(
        df=df,
        train_ratio=float(data_cfg["train_ratio"]),
        val_ratio=float(data_cfg["val_ratio"]),
        test_ratio=float(data_cfg["test_ratio"]),
        seed=seed,
    )

    # Verify zero recording leakage
    assert set(train_df["recording_id"]).isdisjoint(set(val_df["recording_id"]))
    assert set(train_df["recording_id"]).isdisjoint(set(test_df["recording_id"]))
    assert set(val_df["recording_id"]).isdisjoint(set(test_df["recording_id"]))

    splits_dir = Path(data_cfg["splits_dir"])
    splits_dir.mkdir(parents=True, exist_ok=True)
    train_df.to_csv(splits_dir / "train.csv", index=False)
    val_df.to_csv(splits_dir / "val.csv", index=False)
    test_df.to_csv(splits_dir / "test.csv", index=False)

    print(
        f"Balanced splits saved -> "
        f"train: {len(train_df)} ({train_df['recording_id'].nunique()} recs), "
        f"val: {len(val_df)} ({val_df['recording_id'].nunique()} recs), "
        f"test: {len(test_df)} ({test_df['recording_id'].nunique()} recs)"
    )


if __name__ == "__main__":
    main()
