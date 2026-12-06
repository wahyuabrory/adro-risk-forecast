# ADRO Risk Forecast

Local Flask web app that forecasts PT Alamtri Resources Indonesia Tbk (`ADRO`) closing prices 1 to 5 trading days ahead and estimates 95% historical Value at Risk (VaR). The repository bundles pretrained GRU models and research data, so the app runs without retraining.

## Run

Requires Python 3.11+ (or `uv`).

1. Run `run.bat` (double-click on Windows) or `.\run.ps1` in PowerShell. The script creates `.venv`, installs `requirements.txt`, and starts Flask.
2. Open `http://127.0.0.1:5000` in a browser. The app is ready when the Dashboard tab renders.

Pass `-Port 5001` if port 5000 is in use, or `-Reinstall` to rebuild `.venv`.

Manual run:

```powershell
uv venv .venv
uv pip install --python .\.venv\Scripts\python.exe -r requirements.txt
.\.venv\Scripts\python.exe -B -m flask --app app run --host 127.0.0.1 --port 5000
```

## Tabs and data sources

- **Dashboard.** Displays the research dataset summary (`2016-01-04` to `2026-04-30`, 2,541 trading days), 180-day `ADRO` and `USD/IDR` charts, Model A and Model B test metrics, training/validation loss curves, and Diebold-Mariano test results.
- **Investment simulation (`Simulasi investasi`).** Forecasts 1 to 5 trading days ahead and computes projected profit/loss and 95% VaR for a chosen capital amount from four sources.
  - **Research dataset.** Uses the last 5 trading days of the bundled dataset.
  - **Yahoo Finance.** Fetches unadjusted daily closes (`auto_adjust=False`) for `ADRO.JK` and `IDR=X` after `2026-04-30`, takes the latest 5 trading days, and keeps the bundled dataset unchanged.
  - **Upload CSV / XLSX.** Accepts UTF-8 comma-separated `.csv` (max 16 KB) or `.xlsx` (max 256 KB) with exact columns `Date,ADRO_Close,USDIDR_Close`. Supply at least 5 rows in ascending date order, dates on or before today, and positive numbers. Files with more than 5 rows use the latest 5 rows. Sample files live in `examples/` (`adro-dummy-demo-1-naik` for an upward trend, `adro-dummy-demo-2-koreksi-10hari` for a 10-row correction, and `adro-model-b-sample.csv` matching the dataset tail).
  - **Manual entry.** Accepts 5 consecutive trading days of `ADRO` close and `USD/IDR` typed directly into the form.

## Models and risk

Both models train on the bundled 2,541-row dataset split chronologically 90:10 (2,286 train, 255 test) with timestep 5, 128 GRU units, RMSprop, batch size 64, 100 epochs, dropout 0.2, and learning rate 0.001.

| Model | Experiment ID | Features | Test RMSE | Test MAPE |
| --- | --- | --- | --- | --- |
| Model A | `A_T5_U128_RMSPROP_B64` | `ADRO_Close` | 57.8898 | 1.9837% |
| Model B | `B_T5_U128_RMSPROP_B64` | `ADRO_Close`, `USDIDR_Close` | 58.4437 | 1.9974% |

- **Multi-day forecasts (2 to 5 days).** The app predicts recursively by feeding each predicted close back into the 5-day window. Model B holds `USDIDR_Close` constant at the last observed value.
- **95% historical VaR.** Computes the 5th percentile of `h`-day historical returns across the 255 test prices plus one cumulative predicted return `(P_{t+h} - P_t) / P_t`. Monetary VaR equals `capital * max(0, -p5)`. Use this as a statistical risk estimate, not a maximum loss guarantee or investment advice.
