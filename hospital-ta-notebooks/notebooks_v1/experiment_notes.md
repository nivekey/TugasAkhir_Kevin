# Notes: Evaluasi expanding-window untuk ramalan satu minggu

## Cara menjalankan

Dari folder proyek:

```powershell
.\.venv\Scripts\python.exe notebooks_v1\rolling_origin_evaluation.py
```

Script membaca `data/processed/df_master.csv`, lalu membuat prediksi satu minggu ke depan. Setiap kali dijalankan, hasil baru dibuat di folder `results/` dengan awalan `rolling_origin_<timestamp>`; file run lama tidak ditimpa.

## Perubahan metode

- Panjang jendela historis tetap empat minggu. Ini adalah pembentukan fitur, bukan skema validasi.
- Pemilihan konfigurasi RF, XGBoost, dan GRU memakai tiga fold kronologis expanding-window; baseline lag-1 dihitung pada fold yang sama:
  - Train target minggu 5-24, validation 25-30.
  - Train target minggu 5-30, validation 31-36.
  - Train target minggu 5-36, validation 37-42.
- Scaler input dan target dihitung ulang hanya dari bagian train pada setiap fold.
- RNN menggunakan validation fold yang sama untuk early stopping. Konfigurasi dipilih berdasarkan pooled validation MAE, bukan test MAE.
- Setelah konfigurasi dipilih, setiap model dilatih ulang pada seluruh target minggu 5-42 (152 sampel) sebelum menghasilkan prediksi test minggu 43-52 (40 sampel).
- Untuk refit akhir GRU, jumlah epoch ditetapkan sebagai median epoch terbaik dari tiga fold; test tidak digunakan untuk early stopping.
- Event dan kapasitas bed pada minggu target tidak menjadi fitur karena belum ada bukti bahwa nilai tersebut diketahui saat ramalan dibuat. Kapasitas/event minggu-minggu historis tetap tersedia dalam jendela input dan metadata test tetap disimpan untuk segmentasi.
- Prediksi satu minggu berjalan secara rolling: saat meramal minggu berikutnya, fitur historis dapat memakai observasi aktual minggu sebelumnya, sesuai pembaruan ramalan setiap minggu.

## Output

Hasil terbaru, termasuk baseline lag-1, tersimpan dengan prefix `results/rolling_origin_20261217_193925_142291`:

- JSON: fold, parameter terpilih, baseline, metrik validation/test dan segmentasi test.
- `_cv.csv`: pooled validation score untuk 11 konfigurasi model dan baseline.
- `_folds.csv`: metrik train/validation setiap fold (36 baris).
- `_test_predictions.csv`: aktual dan prediksi test per layanan/minggu, termasuk baseline.

### Ringkasan angka hasil run

| Model | Konfigurasi | CV MAE (72 prediksi validation) | Test MAE | Test RMSE | Test R² |
|---|---|---:|---:|---:|---:|
| Naive lag-1 | Permintaan aktual minggu sebelumnya | 15.90 | 29.80 | 49.70 | 0.426 |
| RF | 120 pohon, depth 3, min leaf 2 | 13.66 | 30.99 | 53.66 | 0.331 |
| XGBoost | 120 pohon, depth 3, learning rate 0.03 | 13.52 | 33.42 | 58.16 | 0.214 |
| GRU | 16 unit, learning rate 0.03; median epoch terpilih 3 | 13.19 | 29.75 | 49.19 | 0.438 |

GRU mengurangi test MAE sekitar **0,05 pasien** dibanding naive lag-1 (29,75 vs 29,80), yang secara praktis tidak menunjukkan peningkatan bermakna. RF dan XGBoost memiliki test MAE lebih tinggi daripada baseline. Jadi hasil ini tidak mendukung klaim bahwa model kompleks lebih baik daripada baseline.

MAE test per event, termasuk baseline:

| Model | Flu (n=4) | Non-flu (n=36) |
|---|---:|---:|
| Naive lag-1 | 82.00 | 24.00 |
| RF | 96.17 | 23.75 |
| XGBoost | 90.76 | 27.05 |
| GRU | 96.36 | 22.35 |

MAE test per layanan (masing-masing n=10), termasuk baseline:

| Model | ICU | Emergency | General medicine | Surgery |
|---|---:|---:|---:|---:|
| Naive lag-1 | 8.40 | 42.90 | 53.90 | 14.00 |
| RF | 6.82 | 51.04 | 49.79 | 16.31 |
| XGBoost | 5.31 | 57.69 | 52.15 | 18.53 |
| GRU | 6.96 | 36.02 | 54.56 | 21.45 |

Nilai CV MAE model kompleks (13.19-13.66) lebih rendah daripada naive lag-1 (15.90), tetapi keunggulan tersebut tidak muncul di test. Performa flu sangat buruk pada periode test untuk semua model kompleks dan hanya didukung empat sampel.

CV MAE sekitar 13-14 pasien, sedangkan test MAE sekitar 30-33 pasien. Periode minggu 43-52 tampak jauh lebih sulit daripada periode validation; ini bisa mencerminkan perubahan pola atau lonjakan pada data, tetapi belum membuktikan penyebab tertentu. Periksa residual per minggu/layanan dan perubahan distribusi sebelum menyimpulkan.

GRU terpilih memiliki median epoch terbaik 3 dari maksimum 120. Artinya validation loss mencapai titik terbaik sangat awal pada fold-fold ini; menambah epoch tanpa mengubah validasi tidak didukung hasil run ini. Karena validation hanya terdiri dari tiga periode pendek, epoch tersebut juga masih memiliki ketidakpastian.

## Keterbatasan untuk dicatat di laporan

- Data bersifat sintetis dan tidak memiliki pembaruan historis baru; hasil tidak membuktikan performa pada rumah sakit nyata.
- Periode test minggu 43-52 sudah pernah dilihat pada eksperimen sebelumnya. Hasil test yang dihasilkan ulang bersifat retrospektif/eksploratif, bukan test independen yang sepenuhnya belum pernah disentuh.
- Kandidat hyperparameter baru mencakup grid terbatas, bukan pencarian seluruh kemungkinan. Beberapa nilai juga beririsan dengan eksperimen lama yang sebelumnya telah dibandingkan menggunakan test; ini tetap dapat memengaruhi ruang pencarian.
- Notebook eksperimen lama tetap dipertahankan sebagai catatan historis dan hasil lamanya tidak ditimpa. Gunakan script rolling-origin sebagai alur perbandingan yang baru.
- Hanya tersedia 52 minggu dan 4 layanan. Setiap fold validation berisi 24 baris (6 minggu x 4 layanan), sedangkan test berisi 40 baris (10 minggu x 4 layanan); estimasi dapat berubah banyak antarperiode.
- Pada test, jumlah kejadian flu sedikit sehingga metrik flu, terutama per layanan, tidak stabil dan tidak layak dijadikan klaim kuat.
- Target-week event dan available beds dikeluarkan dari fitur. Jika rumah sakit memang mengetahui jadwal event dan rencana kapasitas sebelum ramalan diterbitkan, fitur tersebut dapat diuji kemudian menggunakan snapshot informasi yang benar-benar tersedia saat itu.
- Kinerja satu minggu ke depan yang dievaluasi adalah skenario rolling one-step: observasi aktual minggu sebelumnya tersedia untuk prediksi minggu berikutnya. Hasil ini tidak menggambarkan ramalan beberapa minggu sekaligus tanpa pembaruan data aktual.
