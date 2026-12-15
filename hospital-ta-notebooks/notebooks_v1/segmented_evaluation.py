import json
from pathlib import Path

import numpy as np
import pandas as pd


def _metrics_by_group(frame, group_columns):
    rows = []
    for key, group in frame.groupby(group_columns, sort=True):
        values = key if isinstance(key, tuple) else (key,)
        row = dict(zip(group_columns, values))
        actual = group["y_raw"].to_numpy(dtype=float)
        predicted = group["y_pred"].to_numpy(dtype=float)
        error = predicted - actual
        nonzero_actual = actual != 0
        total_actual = float(np.abs(actual).sum())
        ss_total = float(np.sum((actual - actual.mean()) ** 2))
        row.update(
            {
                "n": len(group),
                "MAE": float(np.mean(np.abs(error))),
                "RMSE": float(np.sqrt(np.mean(error**2))),
                "MAPE": (
                    float(np.mean(np.abs(error[nonzero_actual] / actual[nonzero_actual])) * 100)
                    if nonzero_actual.any()
                    else np.nan
                ),
                "n_MAPE": int(nonzero_actual.sum()),
                "WAPE": float(np.abs(error).sum() / total_actual * 100) if total_actual else np.nan,
                "R2": 1 - float(np.sum(error**2)) / ss_total if ss_total else np.nan,
                "bias_pred_minus_actual": float(np.mean(error)),
            }
        )
        rows.append(row)
    return pd.DataFrame(rows)


def evaluate_test_segments(results_dir, processed_dir, result_records):
    results_dir = Path(results_dir)
    processed_dir = Path(processed_dir)
    current_hash = json.loads((processed_dir / "split_info.json").read_text())["data_hash"]
    runs = [
        result
        for result in result_records
        if result.get("model") == "naive"
        or result.get("tahap") in {"tahap1_iterasi", "tahap2_adaptasi"}
    ]
    if not runs:
        raise ValueError("Tidak ada run baseline atau Tahap 1 untuk dievaluasi.")
    if any(result.get("data_hash") != current_hash for result in runs):
        raise ValueError("Run yang dibandingkan memakai data/split berbeda; samakan data_hash terlebih dahulu.")

    meta_test = pd.read_csv(processed_dir / "meta_test.csv")
    if meta_test.duplicated(["service", "week"]).any():
        raise ValueError("Metadata test memiliki kombinasi service-week duplikat.")
    metadata = meta_test[["service", "week", "event", "y_raw"]].rename(
        columns={"y_raw": "y_raw_meta"}
    )

    predictions = []
    for result in runs:
        model = result["model"]
        run_id = result["run_id"]
        pred_path = results_dir / f"{model}_{run_id}_pred.csv"
        if not pred_path.exists():
            raise FileNotFoundError(f"File prediksi tidak ditemukan: {pred_path}")
        frame = pd.read_csv(pred_path)
        frame = frame.loc[frame["split"] == "test"].copy()
        if frame.empty:
            raise ValueError(f"Tidak ada baris test di {pred_path.name}.")
        frame = frame.merge(
            metadata,
            on=["service", "week"],
            how="left",
            validate="one_to_one",
            indicator=True,
        )
        if (frame["_merge"] != "both").any():
            raise ValueError(f"Sebagian prediksi {pred_path.name} tidak cocok dengan meta_test.")
        if not np.allclose(frame["y_raw"], frame["y_raw_meta"]):
            raise ValueError(f"Target prediksi berbeda dari meta_test di {pred_path.name}.")
        frame = frame.drop(columns=["_merge", "y_raw_meta"])
        frame["model"] = model
        frame["run_id"] = run_id
        frame["event_group"] = np.where(frame["event"].eq("flu"), "flu", "non-flu")
        predictions.append(frame)

    all_test = pd.concat(predictions, ignore_index=True)
    return {
        "predictions": all_test,
        "service": _metrics_by_group(all_test, ["model", "run_id", "service"]),
        "event": _metrics_by_group(all_test, ["model", "run_id", "event_group"]),
        "service_event": _metrics_by_group(
            all_test, ["model", "run_id", "service", "event_group"]
        ),
    }
