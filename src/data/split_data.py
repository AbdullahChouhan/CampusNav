"""Create leak-free train/val/test splits grouped by recording_id."""

from pathlib import Path
import pandas as pd
import yaml
from sklearn.model_selection import StratifiedGroupKFold


def main() -> None:
    with open("params.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    seed = int(cfg["seed"])
    data_cfg = cfg["data"]
    df = pd.read_csv(data_cfg["manifest_csv"])

    all_classes = set(df["location_label"].unique())
    min_recordings = int(df.groupby("location_label")["recording_id"].nunique().min())
    n_splits = max(3, min(5, min_recordings))

    # Find fold assignment where every class appears in train, val, and test with zero recording overlap
    best_split = None
    for offset in range(10):
        sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed + offset)
        folds = [test_idx for _, test_idx in sgkf.split(df, df["location_label"], groups=df["recording_id"])]

        for i in range(n_splits):
            for j in range(n_splits):
                if i == j:
                    continue
                test_idx = set(folds[i])
                val_idx = set(folds[j])
                train_idx = [k for k in range(len(df)) if k not in test_idx and k not in val_idx]

                tr = df.iloc[train_idx]
                va = df.iloc[list(val_idx)]
                te = df.iloc[list(test_idx)]

                if (
                    set(tr["location_label"]) == all_classes
                    and set(va["location_label"]) == all_classes
                    and set(te["location_label"]) == all_classes
                ):
                    best_split = (
                        tr.reset_index(drop=True),
                        va.reset_index(drop=True),
                        te.reset_index(drop=True),
                    )
                    break
            if best_split is not None:
                break
        if best_split is not None:
            break

    if best_split is None:
        raise RuntimeError(
            "Could not find a leak-free group split covering all classes in train, val, and test."
        )

    train_df, val_df, test_df = best_split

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
        f"Splits saved (n_splits={n_splits}) -> "
        f"train: {len(train_df)} ({train_df['recording_id'].nunique()} recs), "
        f"val: {len(val_df)} ({val_df['recording_id'].nunique()} recs), "
        f"test: {len(test_df)} ({test_df['recording_id'].nunique()} recs)"
    )


if __name__ == "__main__":
    main()
