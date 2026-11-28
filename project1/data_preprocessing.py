from pathlib import Path
import numpy as np
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parent
DATA_PATH = PROJECT_DIR / "data" / "weather_type"
SOURCE_CSV_PATH = DATA_PATH / "weather_classification_data.csv"
OUTPUT_NPZ_PATH = DATA_PATH / "weather_preprocessed.npz"

TARGET_COL = "Weather Type"
TARGET_LABELS = ("Cloudy", "Rainy", "Snowy", "Sunny")
CATEGORICAL_COLS = ["Cloud Cover", "Season", "Location"]


def stratified_split_indices(y: np.ndarray, val_ratio: float, test_ratio: float, seed: int):
    rng = np.random.default_rng(seed)
    train_idx, val_idx, test_idx = [], [], []

    for label in range(len(TARGET_LABELS)):
        idx = np.where(y == label)[0]
        rng.shuffle(idx)
        number_of_records__val = int(len(idx) * val_ratio)
        number_of_records_test = int(len(idx) * test_ratio)

        val_idx.extend(idx[:number_of_records__val])
        test_idx.extend(idx[number_of_records__val : number_of_records__val + number_of_records_test])
        train_idx.extend(idx[number_of_records__val + number_of_records_test :])

    rng.shuffle(train_idx)
    rng.shuffle(val_idx)
    rng.shuffle(test_idx)
    return np.array(train_idx), np.array(val_idx), np.array(test_idx)


def run_preprocessing(val_ratio: float = 0.15, test_ratio: float = 0.15, seed: int = 37):
    df = pd.read_csv(SOURCE_CSV_PATH)
    df = df[df["Humidity"] <= 100].reset_index(drop=True)

    label_to_id = {label: i for i, label in enumerate(TARGET_LABELS)}
    y = df[TARGET_COL].map(label_to_id).to_numpy(dtype=np.int64)

    numeric_cols = [c for c in df.columns if c not in CATEGORICAL_COLS + [TARGET_COL]]
    features_df = pd.get_dummies(
        df.drop(columns=[TARGET_COL]),
        columns=CATEGORICAL_COLS,
        dtype=np.float64,
    )

    train_idx, val_idx, test_idx = stratified_split_indices(y, val_ratio, test_ratio, seed)
    train_df = features_df.iloc[train_idx].copy()
    val_df = features_df.iloc[val_idx].copy()
    test_df = features_df.iloc[test_idx].copy()

    mean = train_df[numeric_cols].mean()
    std = train_df[numeric_cols].std().replace(0, 1.0)

    for split_df in (train_df, val_df, test_df):
        split_df[numeric_cols] = (split_df[numeric_cols] - mean) / std

    OUTPUT_NPZ_PATH.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        OUTPUT_NPZ_PATH,
        x_train=train_df.to_numpy(dtype=np.float64),
        y_train=y[train_idx],
        x_val=val_df.to_numpy(dtype=np.float64),
        y_val=y[val_idx],
        x_test=test_df.to_numpy(dtype=np.float64),
        y_test=y[test_idx],
    )
    print(f"Zapisano gotowe dane w: {OUTPUT_NPZ_PATH}")
    print(f"Train: {train_df.shape}, Val: {val_df.shape}, Test: {test_df.shape}")


if __name__ == "__main__":
    run_preprocessing()