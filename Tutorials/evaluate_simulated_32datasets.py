import os
from typing import Dict, Tuple

import numpy as np
import pandas as pd
from scipy.spatial.distance import jensenshannon
from scipy.stats import pearsonr
from sklearn.metrics import mean_squared_error

# Evaluate 32 simulated datasets
START_DATASET = 1
END_DATASET = 32
METHOD_NAME = "ST"
# True label
TRUE_TEMPLATE = ("/home/dgj/paper/MACD-main/MACD_github/Datasets/Simulated_datasets/dataset{dataset}/pro_real.csv")
# predicted results
PRED_TEMPLATE = ("/home/dgj/paper/MACD-main/MACD_github/Baseline/scpDeconv/Result/sim_dataset{dataset}/seed_42/scpDeconv_final_preds_seed_42.csv")

THRESHOLD = 0.01
# Normalize the proportion of cells in each spot so that sum=1 for each row
NORMALIZE_ROWS = True
STRICT = True

def read_proportion_csv(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, index_col=0)
    df = df.loc[:, ~df.columns.astype(str).str.startswith("Unnamed")]
    df = df.apply(pd.to_numeric, errors="coerce")
    return df.fillna(0.0)

def normalize_rows(df: pd.DataFrame) -> pd.DataFrame:
    arr = df.values.astype(float)
    arr = np.clip(arr, 0, None)

    row_sum = arr.sum(axis=1, keepdims=True)
    row_sum[row_sum <= 0] = 1.0

    arr = arr / row_sum
    return pd.DataFrame(arr, index=df.index, columns=df.columns)


def align_true_pred(true_df: pd.DataFrame, pred_df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    true_df = true_df.copy()
    pred_df = pred_df.copy()

    true_df.index = true_df.index.astype(str)
    pred_df.index = pred_df.index.astype(str)
    true_df.columns = true_df.columns.astype(str)
    pred_df.columns = pred_df.columns.astype(str)

    common_cols = [c for c in true_df.columns if c in pred_df.columns]
    if len(common_cols) == 0:
        raise ValueError(
            "No overlapping cell-type columns. "
            f"true columns example={list(true_df.columns[:5])}, "
            f"pred columns example={list(pred_df.columns[:5])}"
        )

    common_rows = true_df.index.intersection(pred_df.index)

    if len(common_rows) > 0:
        true_aligned = true_df.loc[common_rows, common_cols]
        pred_aligned = pred_df.loc[common_rows, common_cols]
    else:
        if true_df.shape[0] != pred_df.shape[0]:
            raise ValueError(
                f"No overlapping row index and row counts differ: "
                f"true={true_df.shape[0]}, pred={pred_df.shape[0]}"
            )

        true_aligned = true_df.loc[:, common_cols].copy()
        pred_aligned = pred_df.loc[:, common_cols].copy()
        pred_aligned.index = true_aligned.index

    return true_aligned, pred_aligned


def mean_std_text(mean_value: float, std_value: float, digits: int = 4) -> str:
    if pd.isna(mean_value) or pd.isna(std_value):
        return "NA"
    return f"{mean_value:.{digits}f} ± {std_value:.{digits}f}"

def safe_pcc(x: np.ndarray, y: np.ndarray) -> float:
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)

    if np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return np.nan

    r, _ = pearsonr(x, y)
    if np.isnan(r):
        return np.nan

    return float(r)


def metric_pcc(true_df: pd.DataFrame, pred_df: pd.DataFrame) -> float:
    values = []

    for col in true_df.columns:
        r = safe_pcc(true_df[col].values, pred_df[col].values)
        if not np.isnan(r):
            values.append(r)

    if len(values) == 0:
        return np.nan

    return float(np.mean(values))


def metric_rmse(true_df: pd.DataFrame, pred_df: pd.DataFrame) -> float:
    return float(np.sqrt(mean_squared_error(true_df.values, pred_df.values)))



def ssim_1d(x: np.ndarray, y: np.ndarray, M: float = 1.0) -> float:
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)

    x_max = np.max(np.abs(x))
    y_max = np.max(np.abs(y))

    if x_max <= 0 or y_max <= 0:
        return np.nan

    x = x / x_max
    y = y / y_max

    mu1 = x.mean()
    mu2 = y.mean()

    sigma1 = np.sqrt(((x - mu1) ** 2).mean())
    sigma2 = np.sqrt(((y - mu2) ** 2).mean())
    sigma12 = ((x - mu1) * (y - mu2)).mean()

    k1, k2, L = 0.01, 0.03, M
    C1 = (k1 * L) ** 2
    C2 = (k2 * L) ** 2
    C3 = C2 / 2.0

    l12 = (2 * mu1 * mu2 + C1) / (mu1 ** 2 + mu2 ** 2 + C1)
    c12 = (2 * sigma1 * sigma2 + C2) / (sigma1 ** 2 + sigma2 ** 2 + C2)
    s12 = (sigma12 + C3) / (sigma1 * sigma2 + C3)

    value = l12 * c12 * s12

    if np.isnan(value):
        return np.nan

    return float(value)


def metric_ssim(true_df: pd.DataFrame, pred_df: pd.DataFrame) -> float:
    values = []

    for col in true_df.columns:
        v = ssim_1d(true_df[col].values, pred_df[col].values)
        if not np.isnan(v):
            values.append(v)

    if len(values) == 0:
        return np.nan

    return float(np.mean(values))


def to_probability_distribution(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=float)
    v = np.clip(v, 0, None)

    total = np.sum(v)

    if total <= 0:
        return np.ones_like(v, dtype=float) / len(v)

    return v / total


def metric_jsd(true_df: pd.DataFrame, pred_df: pd.DataFrame) -> float:
    values = []

    for col in true_df.columns:
        p = to_probability_distribution(true_df[col].values)
        q = to_probability_distribution(pred_df[col].values)

        js_distance = jensenshannon(p, q, base=2)
        jsd = js_distance ** 2

        if not np.isnan(jsd):
            values.append(float(jsd))

    if len(values) == 0:
        return np.nan

    return float(np.mean(values))


def evaluate_one_dataset(true_path: str, pred_path: str) -> Dict[str, float]:
    true_df = read_proportion_csv(true_path)
    pred_df = read_proportion_csv(pred_path)

    if THRESHOLD is not None:
        pred_df[pred_df < THRESHOLD] = 0.0

    true_df, pred_df = align_true_pred(true_df, pred_df)

    if NORMALIZE_ROWS:
        true_df = normalize_rows(true_df)
        pred_df = normalize_rows(pred_df)

    metrics = {
        "PCC": metric_pcc(true_df, pred_df),
        "SSIM": metric_ssim(true_df, pred_df),
        "RMSE": metric_rmse(true_df, pred_df),
        "JSD": metric_jsd(true_df, pred_df),
        "n_spots": true_df.shape[0],
        "n_celltypes": true_df.shape[1],
    }

    return metrics


def main():
    records = []

    print("=" * 80)
    print(f"Evaluating method: {METHOD_NAME}")
    print(f"Datasets: {START_DATASET} - {END_DATASET}")
    print(f"THRESHOLD: {THRESHOLD}")
    print(f"NORMALIZE_ROWS: {NORMALIZE_ROWS}")
    print("=" * 80)

    for dataset_id in range(START_DATASET, END_DATASET + 1):
        true_path = TRUE_TEMPLATE.format(dataset=dataset_id)
        pred_path = PRED_TEMPLATE.format(dataset=dataset_id)

        if not os.path.exists(true_path):
            msg = f"[Missing] true file dataset {dataset_id}: {true_path}"
            if STRICT:
                raise FileNotFoundError(msg)
            print(msg)
            continue

        if not os.path.exists(pred_path):
            msg = f"[Missing] prediction file dataset {dataset_id}: {pred_path}"
            if STRICT:
                raise FileNotFoundError(msg)
            print(msg)
            continue

        try:
            metrics = evaluate_one_dataset(true_path, pred_path)

            record = {
                "Dataset": dataset_id,
                **metrics,
                "true_path": true_path,
                "pred_path": pred_path,
            }
            records.append(record)

            print(
                f"Dataset {dataset_id:02d}: "
                f"PCC={metrics['PCC']:.4f}, "
                f"SSIM={metrics['SSIM']:.4f}, "
                f"RMSE={metrics['RMSE']:.4f}, "
                f"JSD={metrics['JSD']:.4f}, "
                f"spots={metrics['n_spots']}, "
                f"celltypes={metrics['n_celltypes']}"
            )

        except Exception as e:
            msg = f"[Failed] dataset {dataset_id}: {e}"
            if STRICT:
                raise RuntimeError(msg)
            print(msg)

    if len(records) == 0:
        raise RuntimeError("No dataset was successfully evaluated.")

    result_df = pd.DataFrame(records)

    print("\n" + "=" * 80)
    print("Per-dataset results")
    print("=" * 80)
    print(
        result_df[
            [
                "Dataset",
                "PCC",
                "SSIM",
                "RMSE",
                "JSD",
                "n_spots",
                "n_celltypes",
            ]
        ].to_string(index=False)
    )

    print("\n" + "=" * 80)
    print(f"Summary over {result_df['Dataset'].nunique()} datasets: mean ± std")
    print("=" * 80)

    for metric in ["PCC", "SSIM", "RMSE", "JSD"]:
        mean_value = result_df[metric].mean()
        std_value = result_df[metric].std(ddof=1)
        var_value = result_df[metric].var(ddof=1)

        print(
            f"{metric}: {mean_std_text(mean_value, std_value)} "
            f"(variance={var_value:.6f})"
        )


if __name__ == "__main__":
    main()
