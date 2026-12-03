# 🏥 Dashboard Analitik RS Maranatha

Dashboard Streamlit untuk analitik data manajerial Rumah Sakit Maranatha
dengan data simulasi 52 minggu.

## Quick Start

```bash
# Dari folder hospital-ta-notebooks:
cd dashboard
..\\.venv\\Scripts\\streamlit.exe run app.py
```

Dashboard akan terbuka otomatis di browser pada `http://localhost:8501`.

## Fitur

| Tab | Deskripsi |
|-----|-----------|
| 📈 Ringkasan Eksekutif | KPI utama RS: BOR, penolakan, kepuasan. Tren mingguan & heatmap. |
| 🏢 Analisis Departemen | Deep-dive per unit layanan (ICU, IGD, Bedah, Umum). Event overlay. |
| 👥 Sumber Daya Manusia | Distribusi & beban kerja nakes. Rasio pasien/nakes. |
| 🔮 Prediksi & Simulasi | Perbandingan model ML, prediksi placeholder, What-If Simulator. |

## Struktur Folder

```
dashboard/
├── app.py                  # Aplikasi utama Streamlit
├── styles.css              # Custom CSS (tema modern)
├── .streamlit/config.toml  # Konfigurasi tema Streamlit
├── utils/
│   └── data_loader.py      # Pemuat data & kalkulasi KPI
└── components/
    └── charts.py           # Template visualisasi Plotly
```

## Dependencies

- streamlit
- plotly
- pandas
- numpy

