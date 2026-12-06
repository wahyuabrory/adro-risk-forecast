# ADRO Risk Forecast

Aplikasi web lokal untuk meramalkan harga penutupan saham **PT Alamtri Resources Indonesia Tbk (ADRO)** selama 1 sampai 5 hari perdagangan ke depan dan menghitung estimasi risiko kerugiannya dengan **Value at Risk (VaR 95%)**.

Aplikasi membandingkan dua model **Gated Recurrent Unit (GRU)** yang sudah dilatih sebelumnya:
- **Model A**: memprediksi harga ADRO hanya dari riwayat harga penutupan ADRO.
- **Model B**: memprediksi harga ADRO dari riwayat harga penutupan ADRO ditambah nilai tukar USD/IDR.

Seluruh dataset penelitian dan model terlatih sudah disertakan di dalam repositori ini (~1 MB), sehingga aplikasi bisa langsung dijalankan tanpa melatih ulang model.

---

## Panduan Singkat (Untuk Non-Teknis)

### Apa yang bisa dilakukan di aplikasi ini?

Aplikasi terdiri dari dua tab utama:

1. **Dashboard**: menampilkan ringkasan data penelitian (`2016-01-04` sampai `2026-04-30`, 2.541 hari perdagangan), grafik harga ADRO dan kurs USD/IDR, hasil evaluasi akurasi Model A dan Model B (MSE, RMSE, MAPE), kurva training/validation loss, dan uji statistik Diebold-Mariano.
2. **Simulasi investasi**: tempat mencoba prediksi 1 sampai 5 hari perdagangan dan menghitung estimasi untung/rugi serta risiko VaR 95% dari nominal modal yang dimasukkan. Tersedia empat sumber data:
   - **Data penelitian**: memakai 5 hari terakhir dari dataset riset.
   - **Data terbaru Yahoo Finance**: menarik otomatis penutupan terbaru `ADRO.JK` dan kurs `IDR=X` lalu mengambil 5 hari perdagangan terakhir.
   - **Unggah CSV / XLSX**: unggah berkas Excel (`.xlsx`) atau `.csv` milik sendiri.
   - **Isi manual**: ketik langsung 5 hari harga penutupan ADRO dan kurs USD/IDR.

### Cara menjalankan di Windows

1. Pastikan **Python 3.11+** (atau `uv`) sudah terpasang di komputer.
2. Klik dua kali berkas **`run.bat`** di folder proyek.
   - Pada pertama kali dijalankan, skrip otomatis menyiapkan environment `.venv` dan memasang paket yang dibutuhkan.
3. Setelah muncul alamat `http://127.0.0.1:5000`, buka alamat tersebut di browser.
4. Untuk menutup aplikasi, tekan `Ctrl+C` di jendela terminal atau tutup jendela terminalnya.

### Cara mencoba dengan data contoh

Folder `examples/` sudah menyediakan berkas siap unggah untuk demo:

- `examples/adro-dummy-demo-1-naik.csv` dan `.xlsx`: 5 hari tren naik (menghasilkan **Estimasi keuntungan** pada Model A dan B).
- `examples/adro-dummy-demo-2-koreksi-10hari.csv` dan `.xlsx`: 10 hari tren turun (menghasilkan **Estimasi kerugian** sekaligus menunjukkan bahwa berkas lebih dari 5 baris otomatis diambil 5 hari terbaru).
- `examples/adro-model-b-sample.csv`: 5 hari terakhir dari dataset penelitian untuk memeriksa kesesuaian prediksi terhadap hasil notebook.

Langkah unggah di browser: buka tab **Simulasi investasi** -> pilih sumber **Unggah CSV / XLSX** -> pilih berkas dari folder `examples/` -> klik **Unggah berkas** -> periksa tabel 5 hari yang terisi -> masukkan modal dan periode -> klik **Hitung estimasi**.

### Istilah singkat di layar

- **Timestep 5**: model membaca tepat 5 hari perdagangan berurutan untuk memprediksi hari berikutnya.
- **RMSE dan MAPE**: ukuran rata-rata kesalahan prediksi model pada data uji. Semakin kecil, semakin akurat.
- **VaR 95%**: estimasi batas kerugian pada tingkat kepercayaan 95% berdasarkan persentil ke-5 return historis data uji ditambah return prediksi. Ini adalah ukuran risiko statistik, bukan jaminan kerugian maksimum atau rekomendasi investasi.

---

## Panduan Teknis (Untuk Developer)

### Stack dan dependensi

- Python 3.11+ (teruji pada Python 3.13)
- Flask (server web + template Jinja2, tanpa framework frontend eksternal)
- TensorFlow / Keras (inferensi model `.keras`, tanpa pelatihan ulang)
- scikit-learn + joblib (`MinMaxScaler` terpisah untuk input dan target)
- pandas, numpy, yfinance, openpyxl

### Setup lewat terminal

**Opsi 1: pakai skrip bawaan (otomatis memilih `uv` bila tersedia, atau `python -m venv`)**

```powershell
.\run.ps1
# atau pakai port lain jika 5000 sedang dipakai:
.\run.ps1 -Port 5001
```

**Opsi 2: setup manual dengan `uv`**

```powershell
uv venv .venv
uv pip install --python .\.venv\Scripts\python.exe -r requirements.txt
.\.venv\Scripts\python.exe -B -m flask --app app run --host 127.0.0.1 --port 5000
```

**Opsi 3: setup manual dengan `venv` + `pip`**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python app.py
```

### Struktur proyek

```text
adro-risk-forecast/
├── app.py                                 # Aplikasi Flask, inferensi GRU, VaR, parser CSV/XLSX, fetch yfinance
├── requirements.txt                       # Dependensi Python
├── run.bat / run.ps1                      # Skrip setup & jalankan lokal di Windows
├── templates/index.html                   # Antarmuka Dashboard & Simulasi investasi (SVG charts + JS vanilla)
├── static/
│   ├── style.css                          # Gaya antarmuka
│   ├── validation-loss-a.png              # Kurva training vs validation loss Model A
│   └── validation-loss-b.png              # Kurva training vs validation loss Model B
├── data/
│   └── validation_loss_summary.csv        # Ringkasan loss validasi (split kronologis 80:20 dari train)
├── examples/                              # Contoh CSV & XLSX siap uji
├── adro_gru_haqi_90_10_outputs/
│   ├── data/                              # Dataset adro_usdidr.csv, best_model_summary.csv, diebold_mariano_summary.csv
│   ├── deployment/input_a/                # Model A (.keras), scaler (.joblib), deployment_config.json
│   ├── deployment/input_b/                # Model B (.keras), scaler (.joblib), deployment_config.json
│   └── predictions/                       # Prediksi aktual vs model pada data uji 10%
└── adro_gru_experiment_20261113_outputs/
    └── predictions/five_step_recursive_forecast.csv  # Arsip prediksi rekursif 5 hari (rasio 90:10)
```

### Metodologi model dan perhitungan

- **Dataset dan pembagian data**: 2.541 observasi (`2016-01-04` sampai `2026-04-30`), dibagi kronologis **90:10** menjadi 2.286 baris latih (`2016-01-04` sampai `2025-03-26`) dan 255 baris uji (`2025-03-27` sampai `2026-04-30`).
- **Konfigurasi model terbaik**:
  - Model A (`A_T5_U128_RMSPROP_B64`): fitur `ADRO_Close`, window `timestep = 5`, 128 unit GRU, RMSprop, batch 64, 100 epoch, dropout 0,2, learning rate 0,001. Test RMSE `57.8898`, MAPE `1.9837%`.
  - Model B (`B_T5_U128_RMSPROP_B64`): fitur `ADRO_Close` + `USDIDR_Close`, hyperparameter sama. Test RMSE `58.4437`, MAPE `1.9974%`.
- **Prediksi multi-hari (2-5 hari)**: dihitung secara rekursif. Hasil prediksi harga `t+k` dimasukkan kembali ke window untuk memprediksi `t+k+1`. Untuk Model B, `USDIDR_Close` ditahan konstan pada nilai observasi terakhir.
- **Value at Risk (VaR 95%)**: untuk horizon `h`, dihitung return historis `(P_t - P_{t-h}) / P_{t-h}` pada 255 harga data uji, ditambahkan satu return prediksi kumulatif `(P_{t+h} - P_t) / P_t`, lalu diambil persentil ke-5. Nominal VaR adalah `modal * max(0, -persentil_ke_5)`.
- **Format unggah CSV / XLSX**:
  - Header wajib berurutan: `Date, ADRO_Close, USDIDR_Close` (minimal 5 baris, urutan tanggal naik dan tidak melebihi hari ini, semua harga > 0).
  - Batas ukuran berkas: CSV UTF-8 koma maksimal 16 KB; XLSX maksimal 256 KB.
  - Data terbaru dari Yahoo Finance memakai `Close` tanpa penyesuaian (`auto_adjust=False`) dan tidak menimpa dataset penelitian.
