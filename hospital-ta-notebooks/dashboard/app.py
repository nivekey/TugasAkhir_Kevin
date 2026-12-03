"""
app.py — Sistem Informasi & Analitik Operasional Rumah Sakit Maranatha
Gaya Desain: Bento Box Minimalis & Rapi
Font: Poppins
Pemisahan Tinjauan: Tahunan / Bulanan / Mingguan
Layout Plot: Spacing lapang, bebas tumpang tindih teks.
"""

import streamlit as st
import pandas as pd
import numpy as np
from pathlib import Path

# Path root direktori proyek
ROOT = Path(__file__).resolve().parent.parent

# ── 1. Page Config (Wajib paling awal) ────────────────────────────────────────
st.set_page_config(
    page_title="RS Maranatha Analytics",
    page_icon="none",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ── 2. Inject CSS Sistem Desain Bento Box ────────────────────────────────────
css_file = Path(__file__).parent / "styles.css"
if css_file.exists():
    with open(css_file, "r", encoding="utf-8") as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

# ── 3. Import Utilities & Charts ─────────────────────────────────────────────
import sys
import importlib

# Force reload modul lokal agar tidak tertahan oleh in-memory cache Streamlit
if "utils.data_loader" in sys.modules:
    importlib.reload(sys.modules["utils.data_loader"])
if "components.charts" in sys.modules:
    importlib.reload(sys.modules["components.charts"])

from utils.data_loader import (
    load_services_weekly,
    load_df_master,
    load_staff,
    load_patients,
    compute_annual_summary,
    compute_monthly_series,
    compute_week_snapshot,
    compute_weekly_series,
    compute_service_summary,
    compute_staff_ratios,
    load_model_results,
    get_best_model_summary,
    SERVICE_LABELS,
    SERVICE_SHORT_LABELS,
    EVENT_LABELS,
)
from components.charts import (
    chart_weekly_trends,
    chart_bor_trend,
    chart_monthly_trends,
    chart_monthly_bor,
    chart_service_comparison,
    chart_department_timeseries,
    chart_capacity_gap,
    chart_staff_composition,
    chart_model_benchmark,
    chart_test_predictions,
)

# ── 4. Muat Data ─────────────────────────────────────────────────────────────
df_weekly = load_services_weekly()
df_master = load_df_master()
staff = load_staff()
patients = load_patients()
model_results = load_model_results()

# Konfigurasi standar Plotly (menonaktifkan modebar agar tidak menumpuk judul)
PLOT_CONFIG = {"displayModeBar": False, "responsive": True}

# ── 5. Header Bento Bar (Ringkas & Bebas Teks Berlebihan) ─────────────────────
st.markdown("""
<div class="bento-header">
    <div class="bento-header-left">
        <div class="bento-logo-chip">RSM</div>
        <div>
            <h1 class="bento-header-title">RS Maranatha Analytics</h1>
            <p class="bento-header-subtitle">Dasbor Analitik Operasional Rumah Sakit</p>
        </div>
    </div>
    <div class="bento-header-right">
        <span class="header-chip">52 Minggu Data</span>
        <span class="header-chip">4 Departemen</span>
        <span class="header-chip">110 Tenaga Medis</span>
    </div>
</div>
""", unsafe_allow_html=True)

# ── 6. Navigasi Tab Utama (Pill Tabs) ────────────────────────────────────────
tab_overview, tab_dept, tab_staff, tab_analytics = st.tabs([
    "Ringkasan Eksekutif",
    "Kinerja Departemen",
    "Tenaga Medis",
    "Prediksi & Simulasi",
])


# ══════════════════════════════════════════════════════════════════════════════
#  TAB 1: RINGKASAN EKSEKUTIF (PEMISAHAN TAHUNAN / BULANAN / MINGGUAN)
# ══════════════════════════════════════════════════════════════════════════════
with tab_overview:
    # ── Controller Granularitas Waktu
    st.markdown(
        "<div style='font-size: 12px; font-weight: 600; color: #475569; margin-bottom: 4px;'>"
        "RENTANG REKAPITULASI DATA"
        "</div>",
        unsafe_allow_html=True,
    )
    time_scope = st.radio(
        "Rentang Rekapitulasi",
        options=["Mingguan", "Bulanan", "Tahunan"],
        horizontal=True,
        label_visibility="collapsed",
        key="time_scope_selector",
    )

    st.markdown("<div style='height: 8px;'></div>", unsafe_allow_html=True)

    # ──────────────────────────────────────────────────────────────────────────
    #  A. TAMPILAN MINGGUAN (Fokus Operasional dengan Filter Minggu)
    # ──────────────────────────────────────────────────────────────────────────
    if time_scope == "Mingguan":
        # Filter Minggu Tinjauan
        w_col1, w_col2 = st.columns([1, 3])
        with w_col1:
            selected_week = st.selectbox(
                "Pilih Minggu Tinjauan",
                options=list(range(52, 0, -1)),
                index=0,
            )
        with w_col2:
            st.markdown(
                f"<div style='padding-top: 28px; font-size: 13px; color: #64748b;'>"
                f"Evaluasi Minggu ke-<strong>{selected_week}</strong> vs Minggu ke-<strong>{max(1, selected_week - 1)}</strong>"
                f"</div>",
                unsafe_allow_html=True,
            )

        snapshot = compute_week_snapshot(df_weekly, selected_week)
        weekly_series = compute_weekly_series(df_weekly)

        # 4 Kartu KPI Minggu Ini
        k1, k2, k3, k4 = st.columns(4)
        with k1:
            st.metric(
                label="BOR Minggu Ini",
                value=f"{snapshot['bor']}%",
                delta=f"{snapshot['bor_delta']:+.1f}% vs mgg lalu" if selected_week > 1 else None,
                delta_color="normal",
            )
        with k2:
            st.metric(
                label="Permintaan Pasien",
                value=f"{snapshot['patients_request']:,}",
                delta=f"{snapshot['req_delta']:+d} vs mgg lalu" if selected_week > 1 else None,
                delta_color="off",
            )
        with k3:
            pct_adm = (snapshot['patients_admitted'] / snapshot['patients_request'] * 100) if snapshot['patients_request'] > 0 else 0
            st.metric(
                label="Pasien Diterima Rawat",
                value=f"{snapshot['patients_admitted']:,}",
                delta=f"{pct_adm:.0f}% tertampung",
                delta_color="off",
            )
        with k4:
            st.metric(
                label="Indeks Kepuasan Pasien",
                value=f"{snapshot['patient_satisfaction']:.1f} / 100",
                delta=f"{snapshot['sat_delta']:+.1f} vs mgg lalu" if selected_week > 1 else None,
                delta_color="normal",
            )

        st.markdown("<div style='height: 12px;'></div>", unsafe_allow_html=True)

        # Dual Bento Charts
        c1, c2 = st.columns(2)
        with c1:
            st.plotly_chart(chart_weekly_trends(weekly_series), use_container_width=True, config=PLOT_CONFIG)
        with c2:
            st.plotly_chart(chart_bor_trend(weekly_series), use_container_width=True, config=PLOT_CONFIG)

        # Tabel Operasional Unit Minggu Ini
        st.markdown(
            f"<div class='section-title'>"
            f"<span>Status Operasional Unit Layanan (Minggu ke-{selected_week})</span>"
            f"</div>",
            unsafe_allow_html=True,
        )

        rows = []
        for u in snapshot["unit_status"]:
            rows.append({
                "Departemen": u["label"],
                "Bed Tersedia": u["available_beds"],
                "Permintaan": u["patients_request"],
                "Diterima": u["patients_admitted"],
                "Tidak Tertampung": u["patients_refused"],
                "BOR (%)": f"{u['bor']}%",
                "Kejadian": EVENT_LABELS.get(u["event"], u["event"]),
            })
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    # ──────────────────────────────────────────────────────────────────────────
    #  B. TAMPILAN BULANAN (Rekapitulasi Kinerja 12 Bulan)
    # ──────────────────────────────────────────────────────────────────────────
    elif time_scope == "Bulanan":
        monthly_series = compute_monthly_series(df_weekly)
        avg_monthly_req = monthly_series["total_request"].mean()
        avg_monthly_adm = monthly_series["total_admitted"].mean()
        avg_monthly_bor = monthly_series["bor"].mean()
        peak_month_idx = monthly_series["total_request"].idxmax()
        peak_month_row = monthly_series.loc[peak_month_idx]

        # 4 Kartu KPI Bulanan
        k1, k2, k3, k4 = st.columns(4)
        with k1:
            st.metric(
                label="Rata-rata BOR Bulanan",
                value=f"{avg_monthly_bor:.1f}%",
                delta="Standar 12 Bulan",
                delta_color="off",
            )
        with k2:
            st.metric(
                label="Rata-rata Permintaan / Bulan",
                value=f"{avg_monthly_req:,.0f} pasien",
                delta="Volume Bulanan",
                delta_color="off",
            )
        with k3:
            st.metric(
                label="Rata-rata Diterima / Bulan",
                value=f"{avg_monthly_adm:,.0f} pasien",
                delta="Kapasitas Bulanan",
                delta_color="off",
            )
        with k4:
            st.metric(
                label="Bulan Permintaan Puncak",
                value=f"{peak_month_row['month_name']}",
                delta=f"{peak_month_row['total_request']:,} pasien",
                delta_color="off",
            )

        st.markdown("<div style='height: 12px;'></div>", unsafe_allow_html=True)

        # Dual Bento Charts Bulanan
        c1, c2 = st.columns(2)
        with c1:
            st.plotly_chart(chart_monthly_trends(monthly_series), use_container_width=True, config=PLOT_CONFIG)
        with c2:
            st.plotly_chart(chart_monthly_bor(monthly_series), use_container_width=True, config=PLOT_CONFIG)

        # Tabel Rekapitulasi 12 Bulan
        st.markdown(
            "<div class='section-title'>"
            "<span>Tabel Rekapitulasi Kinerja Bulanan (Januari - Desember)</span>"
            "</div>",
            unsafe_allow_html=True,
        )

        display_monthly = monthly_series[["month_name", "total_request", "total_admitted", "total_refused", "total_beds", "bor", "avg_satisfaction"]].copy()
        display_monthly.columns = ["Bulan", "Permintaan", "Diterima", "Tidak Tertampung", "Total Bed", "BOR (%)", "Kepuasan"]
        display_monthly["BOR (%)"] = display_monthly["BOR (%)"].astype(str) + "%"
        st.dataframe(display_monthly, use_container_width=True, hide_index=True)

    # ──────────────────────────────────────────────────────────────────────────
    #  C. TAMPILAN TAHUNAN (Makro Akumulasi 52 Minggu)
    # ──────────────────────────────────────────────────────────────────────────
    else:
        annual = compute_annual_summary(df_weekly)
        weekly_series = compute_weekly_series(df_weekly)
        service_summary = compute_service_summary(df_weekly)

        # 4 Kartu KPI Tahunan
        k1, k2, k3, k4 = st.columns(4)
        with k1:
            st.metric(
                label="Rata-rata BOR Tahunan",
                value=f"{annual['overall_bor']}%",
                delta="Akumulasi 52 Minggu",
                delta_color="off",
            )
        with k2:
            st.metric(
                label="Total Permintaan Pasien",
                value=f"{annual['total_request']:,}",
                delta=f"Rata-rata {annual['avg_weekly_req']:.0f}/mgg",
                delta_color="off",
            )
        with k3:
            st.metric(
                label="Total Pasien Diterima",
                value=f"{annual['total_admitted']:,}",
                delta=f"Rata-rata {annual['avg_weekly_adm']:.0f}/mgg",
                delta_color="off",
            )
        with k4:
            st.metric(
                label="Total Tidak Tertampung",
                value=f"{annual['total_refused']:,}",
                delta="Defisit Kapasitas Bed",
                delta_color="off",
            )

        st.markdown("<div style='height: 12px;'></div>", unsafe_allow_html=True)

        # Dual Bento Charts Tahunan
        c1, c2 = st.columns(2)
        with c1:
            st.plotly_chart(chart_weekly_trends(weekly_series), use_container_width=True, config=PLOT_CONFIG)
        with c2:
            st.plotly_chart(chart_service_comparison(service_summary), use_container_width=True, config=PLOT_CONFIG)

        # Tabel Rekapitulasi Tahunan per Departemen
        st.markdown(
            "<div class='section-title'>"
            "<span>Rekapitulasi Kinerja per Departemen (Kumulatif Tahunan)</span>"
            "</div>",
            unsafe_allow_html=True,
        )

        display_annual = service_summary[["label", "total_request", "total_admitted", "total_refused", "total_beds", "bor", "avg_satisfaction"]].copy()
        display_annual.columns = ["Departemen", "Total Permintaan", "Total Diterima", "Tidak Tertampung", "Total Bed", "BOR (%)", "Kepuasan"]
        display_annual["BOR (%)"] = display_annual["BOR (%)"].astype(str) + "%"
        st.dataframe(display_annual, use_container_width=True, hide_index=True)


# ══════════════════════════════════════════════════════════════════════════════
#  TAB 2: KINERJA DEPARTEMEN
# ══════════════════════════════════════════════════════════════════════════════
with tab_dept:
    f_col1, f_col2 = st.columns(2)
    with f_col1:
        selected_service = st.selectbox(
            "Departemen",
            options=list(SERVICE_LABELS.keys()),
            format_func=lambda x: SERVICE_LABELS[x],
            key="dept_svc_select",
        )
    with f_col2:
        selected_metric = st.selectbox(
            "Metrik Analisis",
            options=["patients_request", "patients_admitted", "patients_refused", "available_beds", "patient_satisfaction"],
            format_func=lambda x: {
                "patients_request": "Permintaan Pasien Masuk",
                "patients_admitted": "Pasien Diterima Rawat",
                "patients_refused": "Pasien Tidak Tertampung",
                "available_beds": "Kapasitas Tempat Tidur",
                "patient_satisfaction": "Indeks Kepuasan Pasien",
            }[x],
            key="dept_metric_select",
        )

    # Agregasi data departemen
    svc_data = df_weekly[df_weekly["service"] == selected_service]
    total_svc_req = int(svc_data["patients_request"].sum())
    total_svc_adm = int(svc_data["patients_admitted"].sum())
    avg_svc_beds = svc_data["available_beds"].mean()
    svc_bor = (total_svc_adm / svc_data["available_beds"].sum() * 100) if svc_data["available_beds"].sum() > 0 else 0

    dk1, dk2, dk3, dk4 = st.columns(4)
    with dk1:
        st.metric("Rata-rata BOR", f"{svc_bor:.1f}%")
    with dk2:
        st.metric("Total Permintaan", f"{total_svc_req:,}")
    with dk3:
        st.metric("Total Diterima", f"{total_svc_adm:,}")
    with dk4:
        st.metric("Rata-rata Kapasitas Bed", f"{avg_svc_beds:.0f} bed")

    st.markdown("<div style='height: 12px;'></div>", unsafe_allow_html=True)

    g_col1, g_col2 = st.columns(2)
    with g_col1:
        st.plotly_chart(chart_department_timeseries(df_weekly, selected_service, selected_metric), use_container_width=True, config=PLOT_CONFIG)
    with g_col2:
        st.plotly_chart(chart_capacity_gap(df_weekly, selected_service), use_container_width=True, config=PLOT_CONFIG)

    # Catatan Kejadian Khusus
    svc_events = svc_data[svc_data["event"] != "none"].sort_values("week")
    if not svc_events.empty:
        st.markdown(
            f"<div class='section-title'>"
            f"<span>Catatan Kejadian Khusus ({SERVICE_SHORT_LABELS[selected_service]})</span>"
            f"</div>",
            unsafe_allow_html=True,
        )
        ev_df = svc_events[["week", "month", "event", "patients_request", "available_beds", "patients_refused"]].copy()
        ev_df["event"] = ev_df["event"].map(EVENT_LABELS)
        ev_df.columns = ["Minggu Ke-", "Bulan", "Kejadian", "Permintaan", "Bed Tersedia", "Tidak Tertampung"]
        st.dataframe(ev_df, use_container_width=True, hide_index=True)


# ══════════════════════════════════════════════════════════════════════════════
#  TAB 3: TENAGA MEDIS
# ══════════════════════════════════════════════════════════════════════════════
with tab_staff:
    sk1, sk2, sk3, sk4 = st.columns(4)
    with sk1:
        st.metric("Total Tenaga Medis", len(staff))
    with sk2:
        st.metric("Dokter Terdaftar", int((staff["role"] == "doctor").sum()))
    with sk3:
        st.metric("Perawat Terdaftar", int((staff["role"] == "nurse").sum()))
    with sk4:
        st.metric("Asisten Perawat", int((staff["role"] == "nursing_assistant").sum()))

    st.markdown("<div style='height: 12px;'></div>", unsafe_allow_html=True)

    staff_ratios = compute_staff_ratios(df_master)

    st_col1, st_col2 = st.columns(2)
    with st_col1:
        st.plotly_chart(chart_staff_composition(staff_ratios), use_container_width=True, config=PLOT_CONFIG)

    with st_col2:
        st.markdown(
            "<div class='section-title'>"
            "<span>Rasio Pasien per Tenaga Medis (Dokter + Perawat)</span>"
            "</div>",
            unsafe_allow_html=True,
        )
        display_ratios = staff_ratios[["label", "avg_dokter", "avg_perawat", "avg_rasio", "max_rasio"]].copy()
        display_ratios.columns = ["Departemen", "Rata-rata Dokter", "Rata-rata Perawat", "Rasio Rata-rata", "Rasio Puncak"]
        st.dataframe(display_ratios, use_container_width=True, hide_index=True)


# ══════════════════════════════════════════════════════════════════════════════
#  TAB 4: PREDIKSI & SIMULASI
# ══════════════════════════════════════════════════════════════════════════════
with tab_analytics:
    best_model = get_best_model_summary(model_results)

    if best_model:
        bm1, bm2, bm3, bm4 = st.columns(4)
        with bm1:
            st.metric(
                label="Model Terpilih",
                value=f"{best_model['model'].upper()} ({best_model['run_id']})",
                delta="Hasil Uji",
                delta_color="off",
            )
        with bm2:
            st.metric(
                label="Mean Absolute Error (MAE)",
                value=f"{best_model['metrics']['test']['MAE']:.2f} pasien",
                delta="Akurasi Rata-rata",
                delta_color="off",
            )
        with bm3:
            st.metric(
                label="Root Mean Squared Error",
                value=f"{best_model['metrics']['test']['RMSE']:.2f}",
                delta=f"R²: {best_model['metrics']['test']['R2']:.3f}",
                delta_color="off",
            )
        with bm4:
            st.metric(
                label="Mean Absolute Percentage Error",
                value=f"{best_model['metrics']['test']['MAPE']:.1f}%",
                delta="Deviasi Rata-rata",
                delta_color="off",
            )

        st.markdown("<div style='height: 12px;'></div>", unsafe_allow_html=True)

        st.plotly_chart(chart_model_benchmark(model_results), use_container_width=True, config=PLOT_CONFIG)

        st.markdown("<div style='height: 12px;'></div>", unsafe_allow_html=True)

        # Validasi Kurva Prediksi Model
        val_c1, val_c2 = st.columns([1, 3])
        with val_c1:
            val_svc = st.selectbox(
                "Pilih Departemen Evaluasi",
                options=list(SERVICE_LABELS.keys()),
                format_func=lambda x: SERVICE_SHORT_LABELS[x],
                key="val_svc_bento",
            )

            pred_file_path = ROOT / "results" / f"{best_model['model']}_{best_model['run_id']}_pred.csv"
            if not pred_file_path.exists():
                pred_file_path = ROOT / "results" / "rf_run01_pred.csv"

            if pred_file_path.exists():
                pred_df = pd.read_csv(pred_file_path)
                svc_test = pred_df[(pred_df["service"] == val_svc) & (pred_df["split"] == "test")]
                svc_mae = (svc_test["y_raw"] - svc_test["y_pred"]).abs().mean()
                st.markdown(f"""
                <div style="background:#ffffff; border:1px solid #e2e8f0; border-radius:14px; padding:16px; margin-top:10px;">
                    <div style="font-size:11px; font-weight:600; color:#64748b; text-transform:uppercase;">MAE Departemen Ini</div>
                    <div style="font-size:22px; font-weight:700; color:#0f172a; margin-top:2px;">{svc_mae:.2f} <span style="font-size:12px; font-weight:400; color:#64748b;">pasien</span></div>
                    <div style="font-size:12px; color:#64748b; margin-top:4px;">Deviasi prediksi per minggu pada {SERVICE_SHORT_LABELS[val_svc]}.</div>
                </div>
                """, unsafe_allow_html=True)

        with val_c2:
            if pred_file_path.exists():
                st.plotly_chart(chart_test_predictions(pred_df, val_svc), use_container_width=True, config=PLOT_CONFIG)

    st.markdown("<div style='height: 20px; border-bottom: 1px solid #e2e8f0; margin-bottom: 20px;'></div>", unsafe_allow_html=True)

    # ── Simulator Perencanaan Kapasitas (What-If Analysis)
    st.markdown(
        "<div class='section-title'>"
        "<span>Simulator Perencanaan Kapasitas (What-If Analysis)</span>"
        "</div>",
        unsafe_allow_html=True,
    )

    sim_c1, sim_c2 = st.columns(2)
    with sim_c1:
        sim_unit = st.selectbox(
            "Departemen Simulasi",
            options=list(SERVICE_LABELS.keys()),
            format_func=lambda x: SERVICE_LABELS[x],
            key="sim_unit_bento",
        )
        sim_demand_delta = st.slider(
            "Perubahan Permintaan Pasien (%)",
            min_value=-40, max_value=100, value=20, step=5,
        )

    with sim_c2:
        sim_bed_delta = st.slider(
            "Penyesuaian Kapasitas Bed (%)",
            min_value=-30, max_value=50, value=0, step=5,
        )
        sim_staff_delta = st.slider(
            "Penyesuaian Jumlah Tenaga Medis (%)",
            min_value=-30, max_value=50, value=0, step=5,
        )

    # Kalkulasi Matematika Murni
    unit_baseline = df_weekly[df_weekly["service"] == sim_unit]
    base_req = unit_baseline["patients_request"].mean()
    base_beds = unit_baseline["available_beds"].mean()

    proj_req = base_req * (1 + sim_demand_delta / 100)
    proj_beds = base_beds * (1 + sim_bed_delta / 100)
    proj_adm = min(proj_req, proj_beds)
    proj_ref = max(0, proj_req - proj_beds)
    proj_bor = (proj_adm / proj_beds * 100) if proj_beds > 0 else 0

    unit_nakes = df_master[(df_master["service"] == sim_unit) & (df_master["n_dokter"] > 0)]
    base_nakes = (unit_nakes["n_dokter"] + unit_nakes["n_perawat"]).mean()
    proj_nakes = base_nakes * (1 + sim_staff_delta / 100)
    proj_ratio = (proj_adm / proj_nakes) if proj_nakes > 0 else 0

    st.markdown("<div style='height: 12px;'></div>", unsafe_allow_html=True)

    sc1, sc2, sc3, sc4 = st.columns(4)
    with sc1:
        st.metric("Proyeksi Permintaan", f"{proj_req:.0f} pasien/mgg", delta=f"{sim_demand_delta:+d}% vs baseline", delta_color="off")
    with sc2:
        st.metric("Kapasitas Bed Efektif", f"{proj_beds:.0f} bed", delta=f"{sim_bed_delta:+d}% alokasi", delta_color="off")
    with sc3:
        st.metric("Proyeksi BOR", f"{proj_bor:.1f}%", delta="Keterisian Relatif", delta_color="off")
    with sc4:
        st.metric("Estimasi Selisih Kapasitas", f"{abs(proj_ref):.0f} pasien/mgg", delta="Tidak Tertampung" if proj_ref > 0 else "Tertampung Penuh", delta_color="off")

    st.markdown(
        f"<div style='background:#ffffff; border:1px solid #e2e8f0; border-radius:14px; padding:16px 20px; margin-top:16px; font-size:13px; color:#334155; line-height:1.6;'>"
        f"<strong>Ringkasan Kalkulasi Skenario:</strong> Pada departemen <strong>{SERVICE_SHORT_LABELS[sim_unit]}</strong>, "
        f"dengan asumsi perubahan permintaan sebesar {sim_demand_delta:+d}%, estimasi permintaan adalah <strong>{proj_req:.0f} pasien/minggu</strong>. "
        f"Dengan kapasitas {proj_beds:.0f} tempat tidur, pasien yang tertampung adalah <strong>{proj_adm:.0f} pasien</strong> (BOR {proj_bor:.1f}%), "
        f"dengan rasio <strong>{proj_ratio:.2f} pasien per tenaga medis</strong>."
        f"</div>",
        unsafe_allow_html=True,
    )
