"""Expanding-window validation and one-week-ahead model comparison."""

import hashlib
import json
import os
import random
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd


SEED = 11
WINDOW = 4
TEST_START_WEEK = 43
VALIDATION_WIDTH = 6
FIRST_VALIDATION_START = 25
CONTINUOUS_STAT_COUNT = 3

CONFIGURATIONS = {
    "rf": [
        {"n_estimators": 60, "max_depth": 3, "min_samples_leaf": 1, "n_jobs": 1},
        {"n_estimators": 120, "max_depth": 3, "min_samples_leaf": 1, "n_jobs": 1},
        {"n_estimators": 120, "max_depth": 3, "min_samples_leaf": 2, "n_jobs": 1},
    ],
    "xgb": [
        {
            "n_estimators": estimators,
            "max_depth": 3,
            "learning_rate": learning_rate,
            "subsample": 0.8,
            "colsample_bytree": 1.0,
            "n_jobs": 1,
            "tree_method": "hist",
            "objective": "reg:squarederror",
            "eval_metric": "rmse",
        }
        for estimators, learning_rate in [(120, 0.03), (200, 0.03), (120, 0.05), (200, 0.05)]
    ],
    "rnn": [
        {
            "cell": "gru",
            "units": units,
            "dropout": 0.1,
            "dense": 16,
            "lr": learning_rate,
            "batch_size": 16,
            "epochs": 120,
            "patience": 15,
        }
        for units, learning_rate in [(16, 0.01), (16, 0.03), (32, 0.01), (32, 0.03)]
    ],
}


def find_project_root():
    root = Path(__file__).resolve().parent
    while not (root / "data" / "processed" / "df_master.csv").exists():
        if root.parent == root:
            raise FileNotFoundError("Tidak dapat menemukan data/processed/df_master.csv.")
        root = root.parent
    return root


def build_supervised_data(df):
    required = {
        "week",
        "service",
        "patients_request",
        "patients_admitted",
        "available_beds",
        "patients_refused",
        "event",
    }
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Kolom wajib tidak ditemukan di df_master: {sorted(missing)}")

    df = df.sort_values(["service", "week"]).reset_index(drop=True)
    if df.duplicated(["service", "week"]).any():
        raise ValueError("df_master memiliki kombinasi service-week duplikat.")

    services = sorted(df["service"].astype(str).unique())
    sequences, statics, targets, metadata = [], [], [], []
    sequence_columns = [
        "patients_request",
        "patients_admitted",
        "available_beds",
        "patients_refused",
    ]

    for service, group in df.groupby("service", sort=True):
        group = group.sort_values("week").reset_index(drop=True)
        if not np.array_equal(group["week"].to_numpy(), np.arange(1, len(group) + 1)):
            raise ValueError(f"Minggu untuk layanan {service!r} harus berurutan dan dimulai dari 1.")
        values = group[sequence_columns].to_numpy(dtype=np.float32)
        for target_index in range(WINDOW, len(group)):
            history = values[target_index - WINDOW : target_index]
            historical_requests = history[:, 0]
            static = [
                float(np.mean(historical_requests)),
                float(np.std(historical_requests)),
                float(historical_requests[-1] - historical_requests[-2]),
            ]
            static.extend(float(service == level) for level in services[1:])
            sequences.append(history)
            statics.append(static)

            target = group.iloc[target_index]
            targets.append(float(target["patients_request"]))
            metadata.append(
                {
                    "service": str(service),
                    "week": int(target["week"]),
                    "y_raw": float(target["patients_request"]),
                    "request_lag1": float(group.iloc[target_index - 1]["patients_request"]),
                    "available_beds": float(target["available_beds"]),
                    "event": str(target["event"]),
                }
            )

    return (
        np.asarray(sequences, dtype=np.float32),
        np.asarray(statics, dtype=np.float32),
        np.asarray(targets, dtype=np.float32),
        pd.DataFrame(metadata),
        services,
    )


def make_folds(meta):
    folds = []
    validation_start = FIRST_VALIDATION_START
    while validation_start + VALIDATION_WIDTH <= TEST_START_WEEK:
        validation_end = validation_start + VALIDATION_WIDTH - 1
        train_mask = meta["week"].to_numpy() < validation_start
        validation_mask = meta["week"].between(validation_start, validation_end).to_numpy()
        if not train_mask.any() or not validation_mask.any():
            raise ValueError(f"Fold kosong: train<{validation_start}, validation={validation_start}-{validation_end}.")
        folds.append(
            {
                "name": f"weeks_{validation_start}_{validation_end}",
                "train_mask": train_mask,
                "validation_mask": validation_mask,
                "validation_start": validation_start,
                "validation_end": validation_end,
            }
        )
        validation_start += VALIDATION_WIDTH
    if not folds or folds[-1]["validation_end"] != TEST_START_WEEK - 1:
        raise ValueError("Fold validation harus berakhir tepat sebelum periode test.")
    return folds


def fit_scaler(Xseq, Xstat, y, train_mask):
    seq_mean = Xseq[train_mask].reshape(-1, Xseq.shape[-1]).mean(axis=0)
    seq_std = Xseq[train_mask].reshape(-1, Xseq.shape[-1]).std(axis=0) + 1e-8
    stat_mean = Xstat[train_mask, :CONTINUOUS_STAT_COUNT].mean(axis=0)
    stat_std = Xstat[train_mask, :CONTINUOUS_STAT_COUNT].std(axis=0) + 1e-8
    y_mean = float(y[train_mask].mean())
    y_std = float(y[train_mask].std() + 1e-8)

    Xseq_scaled = (Xseq - seq_mean) / seq_std
    Xstat_scaled = Xstat.copy()
    Xstat_scaled[:, :CONTINUOUS_STAT_COUNT] = (
        Xstat[:, :CONTINUOUS_STAT_COUNT] - stat_mean
    ) / stat_std
    y_scaled = (y - y_mean) / y_std
    return Xseq_scaled, Xstat_scaled, y_scaled, y_mean, y_std


def regression_metrics(actual, predicted):
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    error = predicted - actual
    nonzero = actual != 0
    sum_actual = float(np.abs(actual).sum())
    total_variance = float(np.sum((actual - actual.mean()) ** 2))
    return {
        "n": int(len(actual)),
        "MAE": float(np.mean(np.abs(error))),
        "RMSE": float(np.sqrt(np.mean(error**2))),
        "MAPE": float(np.mean(np.abs(error[nonzero] / actual[nonzero])) * 100)
        if nonzero.any()
        else None,
        "n_MAPE": int(nonzero.sum()),
        "WAPE": float(np.abs(error).sum() / sum_actual * 100) if sum_actual else None,
        "R2": 1 - float(np.sum(error**2)) / total_variance if total_variance else None,
        "bias_pred_minus_actual": float(np.mean(error)),
    }


def flatten_inputs(Xseq, Xstat):
    return np.concatenate([Xseq.reshape(len(Xseq), -1), Xstat], axis=1)


def build_rnn(params, window, n_seq, n_stat):
    import tensorflow as tf

    tf.keras.utils.set_random_seed(SEED)
    try:
        tf.config.experimental.enable_op_determinism()
    except (AttributeError, RuntimeError):
        pass

    seq_input = tf.keras.Input(shape=(window, n_seq), name="seq_input")
    stat_input = tf.keras.Input(shape=(n_stat,), name="stat_input")
    recurrent_cell = tf.keras.layers.GRU if params["cell"] == "gru" else tf.keras.layers.LSTM
    hidden = tf.keras.layers.Dropout(params["dropout"])(
        recurrent_cell(params["units"])(seq_input)
    )
    hidden = tf.keras.layers.Concatenate()([hidden, stat_input])
    hidden = tf.keras.layers.Dense(params["dense"], activation="relu")(hidden)
    output = tf.keras.layers.Dense(1)(hidden)
    model = tf.keras.Model([seq_input, stat_input], output)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(params["lr"]),
        loss="mse",
    )
    return model


def train_and_predict(model_name, params, Xseq, Xstat, y, train_mask, validation_mask, fold_name):
    Xseq_s, Xstat_s, y_s, y_mean, y_std = fit_scaler(Xseq, Xstat, y, train_mask)
    started = time.perf_counter()
    best_epoch = None

    if model_name == "rf":
        from sklearn.ensemble import RandomForestRegressor

        model = RandomForestRegressor(random_state=SEED, **params)
        model.fit(flatten_inputs(Xseq_s[train_mask], Xstat_s[train_mask]), y_s[train_mask])
        train_pred_scaled = model.predict(flatten_inputs(Xseq_s[train_mask], Xstat_s[train_mask]))
        validation_pred_scaled = model.predict(
            flatten_inputs(Xseq_s[validation_mask], Xstat_s[validation_mask])
        )
    elif model_name == "xgb":
        from xgboost import XGBRegressor

        model = XGBRegressor(random_state=SEED, **params)
        model.fit(flatten_inputs(Xseq_s[train_mask], Xstat_s[train_mask]), y_s[train_mask])
        train_pred_scaled = model.predict(flatten_inputs(Xseq_s[train_mask], Xstat_s[train_mask]))
        validation_pred_scaled = model.predict(
            flatten_inputs(Xseq_s[validation_mask], Xstat_s[validation_mask])
        )
    else:
        import tensorflow as tf

        tf.keras.backend.clear_session()
        model = build_rnn(params, Xseq.shape[1], Xseq.shape[2], Xstat.shape[1])
        early_stopping = tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=params["patience"],
            restore_best_weights=True,
            verbose=0,
        )
        history = model.fit(
            [Xseq_s[train_mask], Xstat_s[train_mask]],
            y_s[train_mask],
            validation_data=(
                [Xseq_s[validation_mask], Xstat_s[validation_mask]],
                y_s[validation_mask],
            ),
            epochs=params["epochs"],
            batch_size=params["batch_size"],
            callbacks=[early_stopping],
            shuffle=True,
            verbose=0,
        )
        best_epoch = int(np.argmin(history.history["val_loss"]) + 1)
        train_pred_scaled = model.predict(
            [Xseq_s[train_mask], Xstat_s[train_mask]], verbose=0
        ).ravel()
        validation_pred_scaled = model.predict(
            [Xseq_s[validation_mask], Xstat_s[validation_mask]], verbose=0
        ).ravel()

    train_pred = train_pred_scaled * y_std + y_mean
    validation_pred = validation_pred_scaled * y_std + y_mean
    return {
        "train_pred": train_pred,
        "validation_pred": validation_pred,
        "best_epoch": best_epoch,
        "seconds": time.perf_counter() - started,
    }


def refit_and_predict_test(model_name, params, Xseq, Xstat, y, meta, selected_epochs=None):
    train_mask = meta["week"].to_numpy() < TEST_START_WEEK
    test_mask = meta["week"].to_numpy() >= TEST_START_WEEK
    Xseq_s, Xstat_s, y_s, y_mean, y_std = fit_scaler(Xseq, Xstat, y, train_mask)

    if model_name == "rf":
        from sklearn.ensemble import RandomForestRegressor

        model = RandomForestRegressor(random_state=SEED, **params)
        model.fit(flatten_inputs(Xseq_s[train_mask], Xstat_s[train_mask]), y_s[train_mask])
        predicted_scaled = model.predict(flatten_inputs(Xseq_s[test_mask], Xstat_s[test_mask]))
    elif model_name == "xgb":
        from xgboost import XGBRegressor

        model = XGBRegressor(random_state=SEED, **params)
        model.fit(flatten_inputs(Xseq_s[train_mask], Xstat_s[train_mask]), y_s[train_mask])
        predicted_scaled = model.predict(flatten_inputs(Xseq_s[test_mask], Xstat_s[test_mask]))
    else:
        import tensorflow as tf

        tf.keras.backend.clear_session()
        tf.keras.utils.set_random_seed(SEED)
        final_params = dict(params)
        final_params["epochs"] = int(selected_epochs)
        model = build_rnn(final_params, Xseq.shape[1], Xseq.shape[2], Xstat.shape[1])
        model.fit(
            [Xseq_s[train_mask], Xstat_s[train_mask]],
            y_s[train_mask],
            epochs=final_params["epochs"],
            batch_size=final_params["batch_size"],
            shuffle=True,
            verbose=0,
        )
        predicted_scaled = model.predict(
            [Xseq_s[test_mask], Xstat_s[test_mask]], verbose=0
        ).ravel()

    return predicted_scaled * y_std + y_mean, test_mask, train_mask


def run():
    root = find_project_root()
    processed = root / "data" / "processed"
    results_dir = root / "results"
    source_path = processed / "df_master.csv"
    data_hash = hashlib.sha256(source_path.read_bytes()).hexdigest()
    df = pd.read_csv(source_path)
    Xseq, Xstat, y, meta, services = build_supervised_data(df)
    folds = make_folds(meta)

    if len(meta) != 192:
        raise ValueError(f"Diharapkan 192 sampel (4 layanan x 48 target minggu), ditemukan {len(meta)}.")
    if int((meta["week"] >= TEST_START_WEEK).sum()) != 40:
        raise ValueError("Periode test diharapkan 40 baris (minggu 43-52 untuk empat layanan).")

    cv_records = []
    for model_name, configurations in CONFIGURATIONS.items():
        for config_index, params in enumerate(configurations, start=1):
            run_id = f"{model_name}_config_{config_index:02d}"
            fold_predictions = []
            fold_epochs = []
            for fold in folds:
                outcome = train_and_predict(
                    model_name,
                    params,
                    Xseq,
                    Xstat,
                    y,
                    fold["train_mask"],
                    fold["validation_mask"],
                    fold["name"],
                )
                train_rows = np.flatnonzero(fold["train_mask"])
                validation_rows = np.flatnonzero(fold["validation_mask"])
                train_metrics = regression_metrics(y[train_rows], outcome["train_pred"])
                validation_metrics = regression_metrics(y[validation_rows], outcome["validation_pred"])
                cv_records.append(
                    {
                        "model": model_name,
                        "run_id": run_id,
                        "config_index": config_index,
                        "params": params,
                        "fold": fold["name"],
                        "train_last_week": fold["validation_start"] - 1,
                        "validation_start_week": fold["validation_start"],
                        "validation_end_week": fold["validation_end"],
                        "train_metrics": train_metrics,
                        "validation_metrics": validation_metrics,
                        "best_epoch": outcome["best_epoch"],
                        "seconds": round(outcome["seconds"], 3),
                    }
                )
                fold_predictions.extend(
                    {
                        "model": model_name,
                        "run_id": run_id,
                        "fold": fold["name"],
                        "service": meta.iloc[row]["service"],
                        "week": int(meta.iloc[row]["week"]),
                        "y_raw": float(y[row]),
                        "y_pred": float(outcome["validation_pred"][index]),
                    }
                    for index, row in enumerate(validation_rows)
                )
            cv_records[-len(folds)]["fold_predictions"] = fold_predictions
            print(f"CV selesai: {run_id}")

    cv_score_rows = []
    for model_name in CONFIGURATIONS:
        for config_index in range(1, len(CONFIGURATIONS[model_name]) + 1):
            run_id = f"{model_name}_config_{config_index:02d}"
            records = [
                record for record in cv_records
                if record["model"] == model_name and record["run_id"] == run_id
            ]
            # Each record contains one fold. The validation predictions are pooled across folds.
            pooled_predictions = [
                item
                for record in records
                for item in record.pop("fold_predictions", [])
            ]
            pooled_metrics = regression_metrics(
                [item["y_raw"] for item in pooled_predictions],
                [item["y_pred"] for item in pooled_predictions],
            )
            cv_score_rows.append(
                {
                    "model": model_name,
                    "run_id": run_id,
                    "config_index": config_index,
                    "params": CONFIGURATIONS[model_name][config_index - 1],
                    "cv_metrics": pooled_metrics,
                    "mean_fold_train_MAE": float(
                        np.mean([record["train_metrics"]["MAE"] for record in records])
                    ),
                    "mean_fold_validation_MAE": float(
                        np.mean([record["validation_metrics"]["MAE"] for record in records])
                    ),
                    "median_best_epoch": (
                        int(np.median([record["best_epoch"] for record in records]))
                        if model_name == "rnn"
                        else None
                    ),
                    "validation_predictions": pooled_predictions,
                }
            )

    baseline_validation_predictions = []
    for fold in folds:
        train_rows = np.flatnonzero(fold["train_mask"])
        validation_rows = np.flatnonzero(fold["validation_mask"])
        train_prediction = meta.iloc[train_rows]["request_lag1"].to_numpy(dtype=float)
        validation_prediction = meta.iloc[validation_rows]["request_lag1"].to_numpy(dtype=float)
        train_metrics = regression_metrics(y[train_rows], train_prediction)
        validation_metrics = regression_metrics(y[validation_rows], validation_prediction)
        cv_records.append(
            {
                "model": "naive",
                "run_id": "lag1_baseline",
                "config_index": 1,
                "params": {"strategy": "previous_week_actual"},
                "fold": fold["name"],
                "train_last_week": fold["validation_start"] - 1,
                "validation_start_week": fold["validation_start"],
                "validation_end_week": fold["validation_end"],
                "train_metrics": train_metrics,
                "validation_metrics": validation_metrics,
                "best_epoch": None,
                "seconds": 0.0,
            }
        )
        baseline_validation_predictions.extend(
            {
                "model": "naive",
                "run_id": "lag1_baseline",
                "fold": fold["name"],
                "service": meta.iloc[row]["service"],
                "week": int(meta.iloc[row]["week"]),
                "y_raw": float(y[row]),
                "y_pred": float(validation_prediction[index]),
            }
            for index, row in enumerate(validation_rows)
        )
    baseline_fold_records = [
        record for record in cv_records
        if record["model"] == "naive" and record["run_id"] == "lag1_baseline"
    ]
    baseline_cv_metrics = regression_metrics(
        [item["y_raw"] for item in baseline_validation_predictions],
        [item["y_pred"] for item in baseline_validation_predictions],
    )
    cv_score_rows.append(
        {
            "model": "naive",
            "run_id": "lag1_baseline",
            "config_index": 1,
            "params": {"strategy": "previous_week_actual"},
            "cv_metrics": baseline_cv_metrics,
            "mean_fold_train_MAE": float(
                np.mean([record["train_metrics"]["MAE"] for record in baseline_fold_records])
            ),
            "mean_fold_validation_MAE": float(
                np.mean([record["validation_metrics"]["MAE"] for record in baseline_fold_records])
            ),
            "median_best_epoch": None,
            "validation_predictions": baseline_validation_predictions,
        }
    )

    selected = {}
    test_predictions = []
    for model_name in CONFIGURATIONS:
        candidates = [row for row in cv_score_rows if row["model"] == model_name]
        best = min(candidates, key=lambda row: row["cv_metrics"]["MAE"])
        selected[model_name] = {
            "run_id": best["run_id"],
            "params": best["params"],
            "cv_metrics": best["cv_metrics"],
            "mean_fold_train_MAE": best["mean_fold_train_MAE"],
            "mean_fold_validation_MAE": best["mean_fold_validation_MAE"],
            "median_best_epoch": best["median_best_epoch"],
        }
        prediction, test_mask, train_mask = refit_and_predict_test(
            model_name,
            best["params"],
            Xseq,
            Xstat,
            y,
            meta,
            selected_epochs=best["median_best_epoch"],
        )
        for row, y_pred in zip(np.flatnonzero(test_mask), prediction):
            test_predictions.append(
                {
                    "model": model_name,
                    "selected_run_id": best["run_id"],
                    "service": meta.iloc[row]["service"],
                    "week": int(meta.iloc[row]["week"]),
                    "y_raw": float(y[row]),
                    "y_pred": float(y_pred),
                    "available_beds": float(meta.iloc[row]["available_beds"]),
                    "event": meta.iloc[row]["event"],
                    "split": "test",
                }
            )
        selected[model_name]["refit_train_rows"] = int(train_mask.sum())
        selected[model_name]["test_metrics"] = regression_metrics(
            y[test_mask], prediction
        )

    baseline_test_mask = meta["week"].to_numpy() >= TEST_START_WEEK
    baseline_test_prediction = meta.loc[baseline_test_mask, "request_lag1"].to_numpy(dtype=float)
    baseline_test_metrics = regression_metrics(y[baseline_test_mask], baseline_test_prediction)
    for row, y_pred in zip(np.flatnonzero(baseline_test_mask), baseline_test_prediction):
        test_predictions.append(
            {
                "model": "naive",
                "selected_run_id": "lag1_baseline",
                "service": meta.iloc[row]["service"],
                "week": int(meta.iloc[row]["week"]),
                "y_raw": float(y[row]),
                "y_pred": float(y_pred),
                "available_beds": float(meta.iloc[row]["available_beds"]),
                "event": meta.iloc[row]["event"],
                "split": "test",
            }
        )

    predictions_frame = pd.DataFrame(test_predictions)
    predictions_frame["event_group"] = np.where(
        predictions_frame["event"].eq("flu"), "flu", "non-flu"
    )
    test_segments = {}
    for name, keys in {
        "per_service": ["model", "service"],
        "per_event": ["model", "event_group"],
        "per_service_event": ["model", "service", "event_group"],
    }.items():
        segment_rows = []
        for group_key, group in predictions_frame.groupby(keys, sort=True):
            values = group_key if isinstance(group_key, tuple) else (group_key,)
            segment = dict(zip(keys, values))
            segment.update(regression_metrics(group["y_raw"], group["y_pred"]))
            segment_rows.append(segment)
        test_segments[name] = segment_rows

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output_stem = f"rolling_origin_{timestamp}"
    cv_frame = pd.DataFrame(
        [
            {
                "model": row["model"],
                "run_id": row["run_id"],
                "config_index": row["config_index"],
                **{f"cv_{key}": value for key, value in row["cv_metrics"].items()},
                "mean_fold_train_MAE": row["mean_fold_train_MAE"],
                "mean_fold_validation_MAE": row["mean_fold_validation_MAE"],
                "median_best_epoch": row["median_best_epoch"],
                "params": json.dumps(row["params"], sort_keys=True),
            }
            for row in cv_score_rows
        ]
    )
    fold_frame = pd.DataFrame(
        [
            {
                "model": record["model"],
                "run_id": record["run_id"],
                "fold": record["fold"],
                "train_last_week": record["train_last_week"],
                "validation_start_week": record["validation_start_week"],
                "validation_end_week": record["validation_end_week"],
                "train_MAE": record["train_metrics"]["MAE"],
                "validation_MAE": record["validation_metrics"]["MAE"],
                "validation_RMSE": record["validation_metrics"]["RMSE"],
                "best_epoch": record["best_epoch"],
            }
            for record in cv_records
        ]
    )
    summary = {
        "workflow": "expanding_window_one_week_ahead",
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "df_master_sha256": data_hash,
        "seed": SEED,
        "window": WINDOW,
        "validation_folds": [
            {
                "name": fold["name"],
                "train_target_weeks": f"5-{fold['validation_start'] - 1}",
                "validation_target_weeks": f"{fold['validation_start']}-{fold['validation_end']}",
                "train_rows": int(fold["train_mask"].sum()),
                "validation_rows": int(fold["validation_mask"].sum()),
            }
            for fold in folds
        ],
        "test_target_weeks": f"{TEST_START_WEEK}-52",
        "test_rows": int((meta["week"] >= TEST_START_WEEK).sum()),
        "feature_policy": {
            "historical_window_features": True,
            "target_week_event": False,
            "target_week_available_beds": False,
            "reason": "Belum ada bukti bahwa event/kapasitas minggu target diketahui saat ramalan diterbitkan.",
        },
        "test_status": (
            "Retrospektif/eksploratif: periode ini telah dilihat pada eksperimen sebelumnya; "
            "jangan anggap sebagai test independen."
        ),
        "baseline_metrics": {
            "cv_metrics": baseline_cv_metrics,
            "test_metrics": baseline_test_metrics,
        },
        "selected_models": selected,
        "test_metrics_by_segment": test_segments,
    }
    results_dir.mkdir(exist_ok=True)
    output_paths = [
        results_dir / f"{output_stem}.json",
        results_dir / f"{output_stem}_cv.csv",
        results_dir / f"{output_stem}_folds.csv",
        results_dir / f"{output_stem}_test_predictions.csv",
    ]
    if any(path.exists() for path in output_paths):
        raise FileExistsError(f"Output untuk {output_stem} sudah ada; tidak ada file yang ditimpa.")
    output_paths[0].write_text(
        json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8"
    )
    cv_frame.to_csv(output_paths[1], index=False)
    fold_frame.to_csv(output_paths[2], index=False)
    predictions_frame.to_csv(output_paths[3], index=False)

    print("\n=== KONFIGURASI TERPILIH DARI VALIDATION (CV MAE) ===")
    print(cv_frame.sort_values(["model", "cv_MAE"]).groupby("model").head(1).to_string(index=False))
    print("\n=== HASIL TEST RETROSPEKTIF (TIDAK DIGUNAKAN UNTUK MEMILIH KONFIGURASI) ===")
    for model_name, result in selected.items():
        print(model_name, result["test_metrics"])
    print("naive lag-1", baseline_test_metrics)
    print(f"\nHasil tersimpan dengan prefix: {results_dir / output_stem}")


if __name__ == "__main__":
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    random.seed(SEED)
    np.random.seed(SEED)
    run()
