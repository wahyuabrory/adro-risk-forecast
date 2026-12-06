"""Fixed 90:10 ADRO GRU dashboard using the local Colab output bundle."""
from __future__ import annotations

import csv
import json
import os
import zipfile
from datetime import date, datetime, timedelta, timezone
from functools import lru_cache
from io import BytesIO, StringIO
from pathlib import Path

import numpy as np
import pandas as pd
from flask import Flask, Response, jsonify, redirect, render_template, request, session, url_for

BASE_DIR = Path(__file__).resolve().parent
MODEL_OUTPUT_DIR = BASE_DIR / "adro_gru_haqi_90_10_outputs"
DATA_PATH = MODEL_OUTPUT_DIR / "data" / "adro_usdidr.csv"
MODEL_EVALUATION_PATH = MODEL_OUTPUT_DIR / "data" / "best_model_summary.csv"
DM_SUMMARY_PATH = MODEL_OUTPUT_DIR / "data" / "diebold_mariano_summary.csv"
VALIDATION_SUMMARY_PATH = BASE_DIR / "data" / "validation_loss_summary.csv"
RECURSIVE_FORECAST_PATH = (
    BASE_DIR / "adro_gru_experiment_20261113_outputs" / "predictions" / "five_step_recursive_forecast.csv"
)
DEPLOYMENT_DIRS = {
    group: MODEL_OUTPUT_DIR / "deployment" / f"input_{group.lower()}"
    for group in ("A", "B")
}
FEATURE_LABELS = {"ADRO_Close": "Harga penutupan ADRO (Rp)", "USDIDR_Close": "USD/IDR (Rp per USD)"}
JAKARTA = timezone(timedelta(hours=7))
CSV_LIMIT = 16 * 1024
XLSX_LIMIT = 256 * 1024

FIXED_TRAIN_PERCENT = 90
MAX_FORECAST_DAYS = 5
VAR_CONFIDENCE = 95
DEFAULT_INVESTMENT = 1_000_000

app = Flask(__name__)
app.secret_key = os.environ.get("FLASK_SECRET_KEY") or os.urandom(32)


@app.template_filter("angka_id")
def format_id_number(value: float, digits: int = 2) -> str:
    return f"{value:,.{digits}f}".translate(str.maketrans(",.", ".,"))


@lru_cache(maxsize=2)
def _deployment_config(group: str) -> dict:
    config_path = DEPLOYMENT_DIRS[group] / "deployment_config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    features = config["feature_columns"]
    window = config["timestep"]
    if (
        type(window) is not int or window < 1
        or not isinstance(features, list) or "ADRO_Close" not in features
        or any(feature not in FEATURE_LABELS for feature in features)
        or len(set(features)) != len(features)
        or config["input_group"] != group or config["target_column"] != "ADRO_Close"
        or config["forecast_horizon_trading_days"] != 1
    ):
        raise ValueError(f"Konfigurasi model {group} tidak mendukung prediksi ADRO satu hari.")
    return config


def _load_evaluation(group: str, summary: pd.DataFrame) -> tuple[dict, list]:
    config = _deployment_config(group)
    experiment_id = config["experiment_id"]
    selected = summary.loc[summary["Selection"].eq(f"Best Input {group}")]
    if len(selected) != 1 or selected.iloc[0]["experiment_id"] != experiment_id:
        raise ValueError(f"Ringkasan hasil dan konfigurasi model {group} tidak cocok.")
    metrics = selected.iloc[0].to_dict()
    metrics["MSE"] = metrics.get("MSE", metrics["RMSE"] ** 2)
    predictions = pd.read_csv(
        MODEL_OUTPUT_DIR / "predictions" / f"{experiment_id}_predictions.csv",
        parse_dates=["Date"],
    )
    actual_prediction = [
        {
            "date": row.Date.strftime("%Y-%m-%d"),
            "actual": float(row.Actual_ADRO_Close),
            "predicted": float(row.Predicted_ADRO_Close),
        }
        for row in predictions.dropna(
            subset=["Date", "Actual_ADRO_Close", "Predicted_ADRO_Close"]
        ).itertuples(index=False)
    ]
    return metrics, actual_prediction


def _load_app_data() -> dict:
    frame = pd.read_csv(DATA_PATH)
    required = {"Date", "ADRO_Close", "USDIDR_Close"}
    if not required.issubset(frame.columns):
        missing = ", ".join(sorted(required.difference(frame.columns)))
        raise ValueError(f"Kolom wajib tidak ditemukan pada data penelitian: {missing}.")
    frame["Date"] = pd.to_datetime(frame["Date"], errors="coerce")
    for col in ("ADRO_Close", "USDIDR_Close"):
        frame[col] = pd.to_numeric(frame[col], errors="coerce")
    frame = (frame.dropna(subset=["Date", "ADRO_Close", "USDIDR_Close"])
             .sort_values("Date").drop_duplicates("Date", keep="last").reset_index(drop=True))
    if len(frame) < 20:
        raise ValueError("Data penelitian tidak cukup untuk pembagian 90:10 dan window GRU.")
    if not (frame[["ADRO_Close", "USDIDR_Close"]] > 0).all().all():
        raise ValueError("Harga penutupan ADRO dan kurs USD/IDR harus lebih besar dari nol.")

    split_index = int(len(frame) * FIXED_TRAIN_PERCENT / 100)
    summary = pd.read_csv(MODEL_EVALUATION_PATH)
    eval_metrics, actual_prediction = _load_evaluation("A", summary)
    eval_metrics_b, actual_prediction_b = _load_evaluation("B", summary)
    validation = pd.read_csv(VALIDATION_SUMMARY_PATH).set_index("experiment_id")
    dm_summary = pd.read_csv(DM_SUMMARY_PATH)
    dm_summary = dm_summary.loc[
        dm_summary["model_A"].eq(eval_metrics["experiment_id"])
        & dm_summary["model_B"].eq(eval_metrics_b["experiment_id"])
    ]

    latest = frame.iloc[-1]
    return {
        "row_count": int(len(frame)),
        "date_start": frame["Date"].min().strftime("%Y-%m-%d"),
        "date_end": frame["Date"].max().strftime("%Y-%m-%d"),
        "last_price": float(latest["ADRO_Close"]),
        "last_usdidr": float(latest["USDIDR_Close"]),
        "history": [{"date": r.Date.strftime("%Y-%m-%d"), "price": float(r.ADRO_Close)}
                    for r in frame.tail(180)[["Date", "ADRO_Close"]].itertuples(index=False)],
        "usdidr_history": [{"date": r.Date.strftime("%Y-%m-%d"), "rate": float(r.USDIDR_Close)}
                           for r in frame.tail(180)[["Date", "USDIDR_Close"]].itertuples(index=False)],
        "actual_prediction": actual_prediction,
        "actual_prediction_b": actual_prediction_b,
        "validation_a": validation.loc[eval_metrics["experiment_id"]].to_dict(),
        "validation_b": validation.loc[eval_metrics_b["experiment_id"]].to_dict(),
        "eval_metrics": eval_metrics,
        "eval_metrics_b": eval_metrics_b,
        "best_experiment": summary.loc[summary["Selection"].eq("Best Overall"), "experiment_id"].iloc[0],
        "dm_results": dm_summary.to_dict("records"),
        "split_index": split_index,
        "test_rows": int(len(frame) - split_index),
        "test_prices": frame["ADRO_Close"].iloc[split_index:].to_numpy(dtype=float),
        "forecast_features": frame[["ADRO_Close", "USDIDR_Close"]],
    }


try:
    DASHBOARD_DATA = _load_app_data()
    DATA_ERROR = None
except (OSError, ValueError, KeyError) as exc:
    DASHBOARD_DATA = None
    DATA_ERROR = str(exc)


@lru_cache(maxsize=2)
def _load_predictor(group: str):
    deployment_dir = DEPLOYMENT_DIRS[group]
    config = _deployment_config(group)
    try:
        import joblib
        from tensorflow.keras.models import load_model
    except (ImportError, OSError) as exc:
        raise RuntimeError(
            "TensorFlow gagal dimuat. Aktifkan .venv pada folder Project, jalankan "
            "python -m pip install -r requirements.txt, lalu mulai ulang Flask."
        ) from exc
    model = load_model(deployment_dir / config["model_file"], compile=False)
    input_scaler = joblib.load(deployment_dir / config["input_scaler_file"])
    target_scaler = joblib.load(deployment_dir / config["target_scaler_file"])
    features = config["feature_columns"]
    if (
        model.input_shape[1:] != (config["timestep"], len(features))
        or model.output_shape[1:] != (1,)
        or list(getattr(input_scaler, "feature_names_in_", ())) != features
        or list(getattr(target_scaler, "feature_names_in_", ())) != [config["target_column"]]
    ):
        raise ValueError(f"Model atau scaler {group} tidak cocok dengan konfigurasi deployment.")
    return model, input_scaler, target_scaler


def _predict_next_price(group: str, window: pd.DataFrame) -> float:
    config = _deployment_config(group)
    features = config["feature_columns"]
    model, input_scaler, target_scaler = _load_predictor(group)
    with np.errstate(over="ignore", invalid="ignore"):
        scaled = input_scaler.transform(window[features])
        model_input = scaled.reshape(1, config["timestep"], len(features)).astype(np.float32)
    if not np.isfinite(model_input).all():
        raise ValueError("Nilai masukan terlalu besar. Periksa harga dan kurs yang dimasukkan.")
    predicted = model.predict(model_input, verbose=0)
    if not np.isfinite(predicted).all():
        raise ValueError(f"Prediksi harga Model {group} tidak valid. Periksa nilai masukan.")
    price = float(target_scaler.inverse_transform(predicted.reshape(-1, 1))[0, 0])
    if not np.isfinite(price) or price <= 0:
        raise ValueError(f"Prediksi harga Model {group} tidak valid. Periksa nilai masukan.")
    return price


def _predict_recursive(group: str, window: pd.DataFrame, days: int) -> list[float]:
    # Keep the last available USD/IDR close while rolling predicted ADRO prices forward.
    next_row = window.iloc[-1].copy()
    prices = []
    for step in range(days):
        price = _predict_next_price(group, window)
        prices.append(price)
        if step + 1 < days:
            window = window.shift(-1)
            next_row["ADRO_Close"] = price
            window.iloc[-1] = next_row
    return prices


def _predict_from_observations(window: pd.DataFrame, last_date: date, days: int) -> dict:
    dates = pd.bdate_range(pd.Timestamp(last_date) + pd.offsets.BDay(1), periods=days)
    forecasts = {}
    for group, key in (("A", "adro"), ("B", "adro_usdidr")):
        config = _deployment_config(group)
        prices = _predict_recursive(group, window[config["feature_columns"]].tail(config["timestep"]), days)
        previous = float(window["ADRO_Close"].iloc[-1])
        rows = []
        for step, (day, price) in enumerate(zip(dates, prices, strict=True), 1):
            return_pct = (price - previous) / previous * 100
            if not np.isfinite(return_pct):
                raise ValueError("Harga ADRO terlalu kecil untuk menghitung return. Periksa data masukan.")
            row = {"step": step, "date": day.date().isoformat(), "price": price, "return_pct": return_pct}
            if "USDIDR_Close" in config["feature_columns"]:
                row["usdidr_assumption"] = float(window["USDIDR_Close"].iloc[-1])
            rows.append(row)
            previous = price
        forecasts[key] = rows
    return forecasts


@lru_cache(maxsize=1)
def forecast_prices() -> dict:
    if DASHBOARD_DATA is None:
        raise ValueError(DATA_ERROR or "Data penelitian belum siap.")

    forecast_date = (pd.Timestamp(DASHBOARD_DATA["date_end"]) + pd.offsets.BDay(1)).date().isoformat()
    frame = DASHBOARD_DATA["forecast_features"]
    last_price = DASHBOARD_DATA["last_price"]
    forecasts = {}
    for group, result_key in (("A", "adro"), ("B", "adro_usdidr")):
        window = _deployment_config(group)["timestep"]
        if len(frame) < window:
            raise ValueError(f"Model {group} memerlukan {window} observasi terakhir.")
        price = _predict_next_price(group, frame.tail(window))
        result = {
            "step": 1,
            "date": forecast_date,
            "price": price,
            "return_pct": (price - last_price) / last_price * 100,
        }
        if group == "B":
            result["usdidr_assumption"] = DASHBOARD_DATA["last_usdidr"]
        forecasts[result_key] = [result]
    return forecasts


@lru_cache(maxsize=1)
def load_recursive_forecasts() -> dict:
    if DASHBOARD_DATA is None:
        raise ValueError(DATA_ERROR or "Data penelitian belum siap.")
    if not RECURSIVE_FORECAST_PATH.is_file():
        raise FileNotFoundError(f"Arsip prediksi lima hari tidak ditemukan: {RECURSIVE_FORECAST_PATH}")

    archive = pd.read_csv(RECURSIVE_FORECAST_PATH)
    forecasts = {}
    for group, key, metrics_key in (("A", "adro", "eval_metrics"), ("B", "adro_usdidr", "eval_metrics_b")):
        experiment = DASHBOARD_DATA[metrics_key]["experiment_id"]
        rows = archive.loc[
            archive["split_ratio"].eq("90:10")
            & archive["input_group"].eq(group)
            & archive["experiment_id"].eq(f"S90_{experiment}")
            & archive["last_observed_data_date"].eq(DASHBOARD_DATA["date_end"])
            & archive["last_actual_ADRO_Close"].eq(DASHBOARD_DATA["last_price"])
        ].sort_values("horizon_step")
        if rows["horizon_step"].tolist() != list(range(1, MAX_FORECAST_DAYS + 1)):
            raise ValueError(f"Arsip prediksi lima hari untuk Model {group} tidak lengkap atau tidak cocok.")

        results = []
        for row in rows.itertuples(index=False):
            result = {
                "step": int(row.horizon_step),
                "date": row.display_forecast_date,
                "price": float(row.predicted_ADRO_Close),
                "return_pct": float(row.predicted_step_simple_return) * 100,
            }
            if group == "B":
                result["usdidr_assumption"] = float(row.future_USDIDR_assumption)
            results.append(result)
        forecasts[key] = results
    return forecasts


def _historical_returns(horizon: int) -> np.ndarray:
    test_prices = DASHBOARD_DATA["test_prices"]
    if test_prices.size <= horizon:
        raise ValueError("Harga pada data uji tidak cukup untuk menghitung VaR pada horizon ini.")
    return (test_prices[horizon:] - test_prices[:-horizon]) / test_prices[:-horizon]


def _loss_threshold(historical_returns: np.ndarray, predicted_return: float) -> tuple[np.ndarray, float, float]:
    returns = np.append(historical_returns, predicted_return)
    threshold = float(np.percentile(returns, 100 - VAR_CONFIDENCE))
    return returns, threshold, max(0.0, -threshold)


def calculate_var(investment: float, forecasts: dict, *, last_price: float | None = None) -> dict:
    if not np.isfinite(investment) or investment <= 0:
        raise ValueError("Nilai investasi harus lebih besar dari nol.")

    horizon = len(forecasts["adro"])
    historical_returns = _historical_returns(horizon)
    if last_price is None:
        last_price = float(DASHBOARD_DATA["test_prices"][-1])

    results = {}
    for group, key in (("A", "adro"), ("B", "adro_usdidr")):
        forecast = forecasts[key][-1]
        predicted_return = float((forecast["price"] - last_price) / last_price)
        if not np.isfinite(predicted_return * 100):
            raise ValueError("Harga ADRO terakhir terlalu kecil. Periksa nilai masukan.")
        profit_loss = investment * predicted_return
        projected_value = investment + profit_loss
        if not np.isfinite(projected_value):
            raise ValueError("Nilai investasi terlalu besar untuk dihitung.")
        rounded_change = round(profit_loss, 2)
        direction = "loss" if rounded_change < 0 else "gain" if rounded_change > 0 else "flat"
        returns, threshold, loss = _loss_threshold(historical_returns, predicted_return)
        results[group] = {
            "confidence": VAR_CONFIDENCE,
            "investment": investment,
            "threshold_return_pct": threshold * 100,
            "loss_pct": loss * 100,
            "amount": investment * loss,
            "observations": len(returns),
            "horizon_days": horizon,
            "predicted_return_pct": predicted_return * 100,
            "projection": {
                "profit_loss": profit_loss,
                "ending_value": projected_value,
                "forecast_price": forecast["price"],
                "direction": direction,
            },
            "returns_pct": (returns * 100).tolist(),
        }
    return results


def _observation_requirements() -> tuple[list[str], int]:
    configs = [_deployment_config(group) for group in DEPLOYMENT_DIRS]
    features = list(dict.fromkeys(feature for config in configs for feature in config["feature_columns"]))
    return features, max(config["timestep"] for config in configs)


def render_page(error: str | None = None, *, manual: dict | None = None):
    if manual:
        forecasts = manual.get("forecasts")
        results = manual.get("risk", {})
        investment = results["A"]["investment"] if results else DEFAULT_INVESTMENT
    else:
        forecasts = (session.get("forecast_results") or session.get("one_day_forecast")) if DASHBOARD_DATA else None
        investment = session.get("investment", DEFAULT_INVESTMENT)
        results = calculate_var(investment, forecasts) if forecasts else {}
    features, window = _observation_requirements() if DASHBOARD_DATA else ([], 0)
    return render_template(
        "index.html", data=DASHBOARD_DATA, data_error=DATA_ERROR,
        page_error=error, forecast=forecasts["adro"] if forecasts else None,
        forecast_usdidr=forecasts["adro_usdidr"] if forecasts else None, var_result=results,
        investment=investment, forecast_days=len(forecasts["adro"]) if forecasts else 1,
        max_forecast_days=MAX_FORECAST_DAYS,
        active_panel="input-panel" if manual or error else "dashboard-panel",
        manual=manual or {},
        manual_features=features, manual_window=window, feature_labels=FEATURE_LABELS,
    )


@app.get("/")
def index():
    return render_page()


def _manual_template(features: list[str], window: int) -> Response:
    output = StringIO()
    writer = csv.writer(output)
    writer.writerow(("Date", *features))
    writer.writerows([[""] * (len(features) + 1)] * window)
    return Response(output.getvalue(), mimetype="text/csv", headers={
        "Content-Disposition": 'attachment; filename="adro-template.csv"',
    })


def _xlsx_cell(value, *, is_date: bool) -> str:
    if value is None:
        return ""
    if is_date and isinstance(value, datetime):
        return value.date().isoformat()
    if is_date and isinstance(value, date):
        return value.isoformat()
    return str(value).strip()


def _uploaded_xlsx_rows(raw: bytes, columns: tuple[str, ...]) -> list[list[str]]:
    try:
        import openpyxl
        from openpyxl.utils.exceptions import InvalidFileException
    except ImportError as exc:
        raise RuntimeError(
            "Pembacaan XLSX perlu openpyxl. Pasang dependensi aplikasi, lalu mulai ulang Flask."
        ) from exc
    workbook = None
    try:
        workbook = openpyxl.load_workbook(BytesIO(raw), read_only=True, data_only=True)
        sheet = workbook.active
        non_empty = []
        for raw_row in sheet.iter_rows(values_only=True):
            cells = list(raw_row)
            while len(cells) > len(columns) and (cells[-1] is None or str(cells[-1]).strip() == ""):
                cells.pop()
            if all(cell is None or str(cell).strip() == "" for cell in cells):
                continue
            non_empty.append(cells)
    except (OSError, zipfile.BadZipFile, ValueError, KeyError, InvalidFileException):
        raise ValueError("XLSX tidak terbaca. Pastikan berkas berformat Excel (.xlsx) yang valid.") from None
    finally:
        if workbook is not None:
            workbook.close()
    if not non_empty or tuple(str(c).strip() if c is not None else "" for c in non_empty[0]) != columns:
        raise ValueError(f"Kolom berkas harus berurutan: {', '.join(columns)}. Gunakan templat yang tersedia.")
    return [
        [_xlsx_cell(cell, is_date=(idx == 0)) for idx, cell in enumerate(row)]
        for row in non_empty[1:]
    ]


def _uploaded_values(features: list[str], window: int) -> tuple[dict[str, list[str]], str]:
    upload = request.files.get("observations")
    filename = (upload.filename or "").lower() if upload else ""
    if not upload or not filename.endswith((".csv", ".xlsx")):
        raise ValueError("Pilih berkas CSV atau XLSX sesuai templat.")
    columns = ("Date", *features)
    if filename.endswith(".xlsx"):
        raw = upload.read(XLSX_LIMIT + 1)
        if len(raw) > XLSX_LIMIT:
            raise ValueError("Ukuran XLSX melebihi 256 KB. Kurangi jumlah baris, lalu unggah ulang.")
        rows = _uploaded_xlsx_rows(raw, columns)
        file_kind = "XLSX"
    else:
        raw = upload.read(CSV_LIMIT + 1)
        if len(raw) > CSV_LIMIT:
            raise ValueError("Ukuran CSV melebihi 16 KB. Kurangi jumlah baris, lalu unggah ulang.")
        try:
            reader = csv.reader(StringIO(raw.decode("utf-8-sig"), newline=""), strict=True)
            if tuple(next(reader, ())) != columns:
                raise ValueError(f"Kolom berkas harus berurutan: {', '.join(columns)}. Gunakan templat yang tersedia.")
            rows = list(reader)
        except (UnicodeDecodeError, csv.Error):
            raise ValueError("CSV tidak terbaca. Simpan sebagai CSV UTF-8 dengan pemisah koma.") from None
        file_kind = "CSV"
    if len(rows) < window or any(len(row) != len(columns) for row in rows):
        raise ValueError(f"Isi minimal {window} baris dengan kolom sesuai templat.")
    return {
        key: [value.strip() for value in column]
        for key, column in zip(("date", *features), zip(*rows, strict=True), strict=True)
    }, file_kind


def _yahoo_closes(symbol: str, start: date, end: date) -> pd.Series:
    try:
        import yfinance as yf
    except ImportError as exc:
        raise RuntimeError("Pengambilan data perlu yfinance. Pasang dependensi aplikasi atau isi data secara manual.") from exc
    try:
        frame = yf.Ticker(symbol).history(
            start=start.isoformat(), end=end.isoformat(), interval="1d",
            auto_adjust=False, actions=False, timeout=10, raise_errors=True,
        )
    except Exception as exc:
        app.logger.warning("Yahoo Finance: %s: %s", symbol, exc)
        raise RuntimeError(f"Data {symbol} dari Yahoo Finance tidak tersedia. Coba lagi atau isi data secara manual.") from exc
    if frame.empty or "Close" not in frame:
        raise ValueError(f"Tidak ada data penutupan {symbol} dari Yahoo Finance pada rentang ini.")
    close = frame["Close"].copy()
    close.index = frame.index.date
    close = close.sort_index()
    close = close.loc[(close.index >= start) & (close.index < end)]
    if close.index.has_duplicates:
        raise ValueError(f"Yahoo Finance mengirim tanggal ganda untuk {symbol}. Isi data secara manual.")
    return close


def _fetched_values(features: list[str], window: int) -> tuple[dict[str, list[str]], bool]:
    now = datetime.now(JAKARTA)
    cutoff = date.fromisoformat(DASHBOARD_DATA["date_end"])
    start = cutoff + timedelta(days=1)
    # Leave time for the IDX close and Yahoo's delayed quote before accepting today's bar.
    end = now.date() + timedelta(days=int(now.hour >= 17))
    if start >= end:
        raise ValueError("Belum ada hari perdagangan setelah tanggal terakhir data penelitian.")
    adro = _yahoo_closes("ADRO.JK", start, end)
    if len(adro) < window:
        raise ValueError(f"Yahoo Finance belum memiliki {window} penutupan ADRO setelah {cutoff}. Isi data secara manual.")
    frame = adro.to_frame("ADRO_Close")
    filled_fx = False
    if "USDIDR_Close" in features:
        # The FX daily bar can still be open after the IDX session ends.
        fx_end = min(end, now.astimezone(timezone.utc).date())
        fx = _yahoo_closes("IDR=X", cutoff, fx_end)
        aligned = fx.reindex(frame.index)
        frame["USDIDR_Close"] = aligned.ffill().fillna(fx.get(cutoff, DASHBOARD_DATA["last_usdidr"]))
        filled_fx = bool(aligned.tail(window).isna().any())
    latest = frame.tail(window)
    return {
        "date": [day.isoformat() for day in latest.index],
        **{feature: latest[feature].astype(str).tolist() for feature in features},
    }, filled_fx


@app.post("/manual-forecast")
def manual_forecast():
    if DASHBOARD_DATA is None:
        return render_page(), 503
    features, window = _observation_requirements()
    values = {key: request.form.getlist(key) for key in ("date", *features)}
    action = request.form.get("action", "predict")
    source = action if action in ("fetch", "upload") else request.form.get("source", "manual")
    if source not in ("fetch", "upload", "manual"):
        source = "manual"
    manual = {
        "source": source, "values": values, "ready": action == "predict",
        "investment": request.form.get("investment", session.get("investment", DEFAULT_INVESTMENT)),
        "days": request.form.get("forecast_days", "1"),
    }
    if action == "template":
        return _manual_template(features, window)
    try:
        days = _parse_forecast_days(manual["days"])
        if action == "upload":
            values, file_kind = _uploaded_values(features, window)
        elif action == "fetch":
            values, filled_fx = _fetched_values(features, window)
        elif action != "predict":
            raise ValueError("Pilih tindakan yang tersedia untuk model ini.")
        if action != "upload" and any(len(column) != window for column in values.values()):
            raise ValueError(f"Isi tepat {window} baris harga ADRO dan kurs USD/IDR.")
        dates = []
        for row, value in enumerate(values["date"], 1):
            try:
                observed = date.fromisoformat(value)
                if observed.isoformat() != value or observed > datetime.now(JAKARTA).date():
                    raise ValueError
            except ValueError:
                raise ValueError(f"Baris {row}: masukkan tanggal observasi yang valid, bukan tanggal mendatang.") from None
            if dates and observed <= dates[-1]:
                raise ValueError(f"Baris {row}: tanggal harus lebih baru dari baris sebelumnya.")
            dates.append(observed)

        prices = {}
        for feature in features:
            prices[feature] = []
            for row, value in enumerate(values[feature], 1):
                try:
                    number = float(value)
                    if not np.isfinite(number) or number <= 0:
                        raise ValueError
                except ValueError:
                    raise ValueError(f"Baris {row}: {FEATURE_LABELS[feature]} harus berupa angka positif.") from None
                prices[feature].append(number)

        if action == "upload":
            manual["values"] = {key: column[-window:] for key, column in values.items()}
            manual["ready"] = True
            manual["notice"] = f"{file_kind}: {window} observasi terbaru dari {len(dates)} baris."
            return render_page(manual=manual)
        if action == "fetch":
            manual["values"] = values
            manual["ready"] = True
            manual["notice"] = f"Sumber: Yahoo Finance · {dates[0]} sampai {dates[-1]}."
            if filled_fx:
                manual["notice"] += " Tanggal tanpa kurs penutupan memakai kurs terakhir yang tersedia."
            return render_page(manual=manual)

        investment = _parse_investment(manual["investment"])
        forecasts = _predict_from_observations(pd.DataFrame(prices), dates[-1], days)
        manual["risk"] = calculate_var(investment, forecasts, last_price=prices["ADRO_Close"][-1])
        manual["forecasts"] = forecasts
    except (ValueError, RuntimeError, OSError, KeyError) as exc:
        manual["error"] = str(exc)
        return render_page(manual=manual), 400
    return render_page(manual=manual)


def _parse_forecast_days(value: str | int) -> int:
    try:
        days = int(value)
    except ValueError:
        days = 0
    if not 1 <= days <= MAX_FORECAST_DAYS:
        raise ValueError(f"Pilih horizon prediksi antara 1 dan {MAX_FORECAST_DAYS} hari.")
    return days


def _parse_investment(value: str | float) -> float:
    try:
        investment = float(value)
    except ValueError:
        investment = 0
    if not np.isfinite(investment) or investment <= 0:
        raise ValueError("Nilai investasi harus lebih besar dari nol.")
    return investment


def _submit_prediction(investment_value: str | float, anchor: str):
    is_fetch = request.headers.get("X-Requested-With") == "fetch"
    try:
        investment = _parse_investment(investment_value)
        saved = session.get("forecast_results") or session.get("one_day_forecast") or {}
        default_days = len(saved.get("adro", [])) or 1
        days = _parse_forecast_days(request.form.get("forecast_days", default_days))
        series = forecast_prices() if days == 1 else load_recursive_forecasts()
        results = {key: rows[:days] for key, rows in series.items()}
        risk = calculate_var(investment, results)
    except (ValueError, RuntimeError, OSError, KeyError) as exc:
        if is_fetch:
            return jsonify(error=str(exc)), 400
        return render_page(str(exc)), 400

    session.pop("one_day_forecast", None)
    session["forecast_results"] = results
    session["investment"] = investment
    if is_fetch:
        return jsonify(forecast=results["adro"], forecast_usdidr=results["adro_usdidr"], var_result=risk,
                       forecast_days=days)
    return redirect(url_for("index", _anchor=anchor))


@app.post("/forecast")
def forecast():
    return _submit_prediction(session.get("investment", DEFAULT_INVESTMENT), "forecast")


@app.post("/var")
def var_calculate():
    return _submit_prediction(request.form.get("investment", DEFAULT_INVESTMENT), "investment-results")


if __name__ == "__main__":
    app.run(debug=True)
