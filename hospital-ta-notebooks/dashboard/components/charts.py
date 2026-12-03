"""
charts.py — Visualisasi Data RS Maranatha (Bento Box Style)
Font: Poppins
Prinsip: Spacing lapang, bebas tumpang tindih teks, legend terstruktur rapi di bawah plot.
"""

import plotly.graph_objects as go
import pandas as pd
import numpy as np

# ── Design Tokens ────────────────────────────────────────────────────────────
FONT_FAMILY = "Poppins, -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif"
COLOR_TEXT = "#0f172a"
COLOR_MUTED = "#64748b"
COLOR_GRID = "#f1f5f9"
COLOR_BORDER = "#e2e8f0"

# Contextual Palette:
COLOR_MARANATHA = "#0a5c36"     # Hijau RS Maranatha (Pasien Diterima / Utama)
COLOR_SLATE_DARK = "#1e293b"    # Slate Gelap (Permintaan Masuk)
COLOR_BLUE = "#0284c7"          # Ocean Blue (BOR & Aliran)
COLOR_INDIGO = "#6366f1"        # Indigo (Dokter)
COLOR_AMBER = "#f59e0b"         # Amber (Catatan Event & Asisten)
COLOR_CORAL = "#f43f5e"         # Coral (Pasien Ditolak)
COLOR_SLATE_LIGHT = "#94a3b8"   # Slate Lembut


def _base_layout(**overrides) -> dict:
    """
    Layout dasar dengan margin lapang:
    - Judul berada di kiri atas (tanpa tabrakan)
    - Legend diposisikan teratur di bawah grafik (tidak menumpuk judul)
    - Margin memadai di semua sisi (t=48, b=64, l=56, r=24)
    """
    layout = dict(
        font=dict(family=FONT_FAMILY, color=COLOR_TEXT, size=12),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=56, r=28, t=54, b=62),
        legend=dict(
            orientation="h",
            yanchor="top",
            y=-0.22,
            xanchor="center",
            x=0.5,
            font=dict(size=11, color=COLOR_MUTED, family=FONT_FAMILY),
        ),
        xaxis=dict(
            gridcolor=COLOR_GRID,
            linecolor=COLOR_BORDER,
            tickfont=dict(size=11, color=COLOR_MUTED, family=FONT_FAMILY),
            title=dict(font=dict(size=11, color=COLOR_MUTED, family=FONT_FAMILY), standoff=10),
            showgrid=True,
            zeroline=False,
        ),
        yaxis=dict(
            gridcolor=COLOR_GRID,
            linecolor=COLOR_BORDER,
            tickfont=dict(size=11, color=COLOR_MUTED, family=FONT_FAMILY),
            title=dict(font=dict(size=11, color=COLOR_MUTED, family=FONT_FAMILY), standoff=12),
            showgrid=True,
            zeroline=False,
        ),
        hoverlabel=dict(
            bgcolor="#ffffff",
            font_size=12,
            font_family=FONT_FAMILY,
            bordercolor=COLOR_BORDER,
        ),
    )
    layout.update(overrides)
    return layout


# ── 1. Tren Mingguan: Permintaan vs Penerimaan Pasien ─────────────────────────
def chart_weekly_trends(weekly_df: pd.DataFrame) -> go.Figure:
    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=weekly_df["week"],
        y=weekly_df["total_request"],
        name="Permintaan Pasien",
        mode="lines",
        line=dict(color=COLOR_SLATE_DARK, width=2.2),
        hovertemplate="Minggu %{x}: %{y} pasien<extra></extra>",
    ))

    fig.add_trace(go.Scatter(
        x=weekly_df["week"],
        y=weekly_df["total_admitted"],
        name="Pasien Diterima",
        mode="lines",
        line=dict(color=COLOR_MARANATHA, width=2.2),
        hovertemplate="Minggu %{x}: %{y} pasien<extra></extra>",
    ))

    fig.update_layout(**_base_layout(
        title=dict(
            text="Tren Permintaan vs Penerimaan Pasien (52 Minggu)",
            x=0, y=1, xanchor="left", yanchor="bottom",
            font=dict(size=14, color=COLOR_TEXT, family=FONT_FAMILY),
        ),
        xaxis=dict(title=dict(text="Minggu Ke-", standoff=10), range=[0, 53], dtick=4),
        yaxis=dict(title=dict(text="Jumlah Pasien", standoff=12)),
        height=330,
    ))
    return fig


# ── 2. Tren Keterisian Tempat Tidur (BOR) Mingguan ────────────────────────────
def chart_bor_trend(weekly_df: pd.DataFrame) -> go.Figure:
    fig = go.Figure()

    fig.add_hline(
        y=85,
        line_dash="dash",
        line_color=COLOR_SLATE_LIGHT,
        line_width=1.5,
        annotation_text="Batas Standar BOR (85%)",
        annotation_position="top left",
        annotation_font=dict(size=10, color=COLOR_MUTED, family=FONT_FAMILY),
    )

    fig.add_trace(go.Scatter(
        x=weekly_df["week"],
        y=weekly_df["bor"],
        name="BOR Aktual",
        mode="lines",
        line=dict(color=COLOR_BLUE, width=2.2),
        hovertemplate="Minggu %{x}: %{y:.1f}%<extra></extra>",
    ))

    fig.update_layout(**_base_layout(
        title=dict(
            text="Tingkat Keterisian Bed (BOR) Mingguan",
            x=0, y=1, xanchor="left", yanchor="bottom",
            font=dict(size=14, color=COLOR_TEXT, family=FONT_FAMILY),
        ),
        xaxis=dict(title=dict(text="Minggu Ke-", standoff=10), range=[0, 53], dtick=4),
        yaxis=dict(title=dict(text="Keterisian (%)", standoff=12), range=[30, 105]),
        height=330,
    ))
    return fig


# ── 3. Rekapitulasi Bulanan: Volume Pasien per Bulan (1-12) ───────────────────
def chart_monthly_trends(monthly_df: pd.DataFrame) -> go.Figure:
    fig = go.Figure()

    fig.add_trace(go.Bar(
        name="Permintaan Masuk",
        x=monthly_df["month_name"],
        y=monthly_df["total_request"],
        marker_color=COLOR_SLATE_DARK,
        marker_line_width=0,
        hovertemplate="%{x}<br>Permintaan: %{y:,} pasien<extra></extra>",
    ))

    fig.add_trace(go.Bar(
        name="Pasien Diterima",
        x=monthly_df["month_name"],
        y=monthly_df["total_admitted"],
        marker_color=COLOR_MARANATHA,
        marker_line_width=0,
        hovertemplate="%{x}<br>Diterima: %{y:,} pasien<extra></extra>",
    ))

    fig.update_layout(**_base_layout(
        title=dict(
            text="Rekapitulasi Volume Pasien per Bulan (12 Bulan)",
            x=0, y=1, xanchor="left", yanchor="bottom",
            font=dict(size=14, color=COLOR_TEXT, family=FONT_FAMILY),
        ),
        barmode="group",
        xaxis=dict(title=dict(text="Bulan", standoff=10)),
        yaxis=dict(title=dict(text="Jumlah Pasien", standoff=12)),
        height=330,
    ))
    return fig


# ── 4. Rekapitulasi Bulanan: Tren BOR Bulanan ─────────────────────────────────
def chart_monthly_bor(monthly_df: pd.DataFrame) -> go.Figure:
    fig = go.Figure()

    fig.add_hline(
        y=85,
        line_dash="dash",
        line_color=COLOR_SLATE_LIGHT,
        line_width=1.5,
        annotation_text="Batas Standar 85%",
        annotation_position="top left",
        annotation_font=dict(size=10, color=COLOR_MUTED, family=FONT_FAMILY),
    )

    fig.add_trace(go.Scatter(
        name="Rata-rata BOR",
        x=monthly_df["month_name"],
        y=monthly_df["bor"],
        mode="lines+markers",
        line=dict(color=COLOR_BLUE, width=2.2),
        marker=dict(size=7, color=COLOR_BLUE),
        hovertemplate="%{x}: %{y:.1f}%<extra></extra>",
    ))

    fig.update_layout(**_base_layout(
        title=dict(
            text="Rata-rata Keterisian Bed (BOR) per Bulan",
            x=0, y=1, xanchor="left", yanchor="bottom",
            font=dict(size=14, color=COLOR_TEXT, family=FONT_FAMILY),
        ),
        xaxis=dict(title=dict(text="Bulan", standoff=10)),
        yaxis=dict(title=dict(text="BOR (%)", standoff=12), range=[70, 100]),
        height=330,
    ))
    return fig


# ── 5. Perbandingan Volume per Departemen ─────────────────────────────────────
def chart_service_comparison(service_df: pd.DataFrame) -> go.Figure:
    fig = go.Figure()

    fig.add_trace(go.Bar(
        name="Permintaan Masuk",
        x=service_df["label"],
        y=service_df["total_request"],
        marker_color=COLOR_SLATE_DARK,
        marker_line_width=0,
        hovertemplate="%{x}<br>Permintaan: %{y:,}<extra></extra>",
    ))

    fig.add_trace(go.Bar(
        name="Pasien Diterima",
        x=service_df["label"],
        y=service_df["total_admitted"],
        marker_color=COLOR_MARANATHA,
        marker_line_width=0,
        hovertemplate="%{x}<br>Diterima: %{y:,}<extra></extra>",
    ))

    fig.add_trace(go.Bar(
        name="Kapasitas Bed",
        x=service_df["label"],
        y=service_df["total_beds"],
        marker_color=COLOR_BLUE,
        marker_line_width=0,
        hovertemplate="%{x}<br>Kapasitas: %{y:,}<extra></extra>",
    ))

    fig.update_layout(**_base_layout(
        title=dict(
            text="Perbandingan Volume & Kapasitas per Departemen",
            x=0, y=1, xanchor="left", yanchor="bottom",
            font=dict(size=14, color=COLOR_TEXT, family=FONT_FAMILY),
        ),
        barmode="group",
        yaxis=dict(title=dict(text="Akumulasi Pasien", standoff=12)),
        height=330,
    ))
    return fig


# ── 6. Detail Unit Layanan: Dinamika Mingguan & Event ─────────────────────────
def chart_department_timeseries(df: pd.DataFrame, service: str, metric: str = "patients_request") -> go.Figure:
    svc_df = df[df["service"] == service].sort_values("week")

    metric_labels = {
        "patients_request": "Permintaan Pasien",
        "patients_admitted": "Pasien Diterima",
        "patients_refused": "Pasien Tidak Tertampung",
        "available_beds": "Kapasitas Tempat Tidur",
        "patient_satisfaction": "Kepuasan Pasien",
    }
    label = metric_labels.get(metric, metric)

    color_map = {
        "patients_request": COLOR_SLATE_DARK,
        "patients_admitted": COLOR_MARANATHA,
        "patients_refused": COLOR_CORAL,
        "available_beds": COLOR_BLUE,
        "patient_satisfaction": COLOR_MARANATHA,
    }
    line_color = color_map.get(metric, COLOR_MARANATHA)

    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=svc_df["week"],
        y=svc_df[metric],
        name=label,
        mode="lines",
        line=dict(color=line_color, width=2.2),
        hovertemplate="Minggu %{x}: %{y}<extra></extra>",
    ))

    # Event marker (tanpa menumpuk judul)
    events = svc_df[svc_df["event"] != "none"]
    if not events.empty:
        fig.add_trace(go.Scatter(
            x=events["week"],
            y=events[metric],
            mode="markers",
            marker=dict(size=8, color=COLOR_AMBER, line=dict(color="#ffffff", width=1.5)),
            name="Kejadian Khusus",
            hovertemplate="Minggu %{x}: " + events["event"].astype(str) + " (%{y})<extra></extra>",
        ))

    fig.update_layout(**_base_layout(
        title=dict(
            text=f"Tren {label} per Minggu",
            x=0, y=1, xanchor="left", yanchor="bottom",
            font=dict(size=14, color=COLOR_TEXT, family=FONT_FAMILY),
        ),
        xaxis=dict(title=dict(text="Minggu Ke-", standoff=10), range=[0, 53], dtick=4),
        yaxis=dict(title=dict(text=label, standoff=12)),
        height=320,
    ))
    return fig


# ── 7. Keseimbangan Kapasitas Bed vs Permintaan ──────────────────────────────
def chart_capacity_gap(df: pd.DataFrame, service: str) -> go.Figure:
    svc_df = df[df["service"] == service].sort_values("week")

    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=svc_df["week"],
        y=svc_df["available_beds"],
        name="Kapasitas Bed",
        mode="lines",
        line=dict(color=COLOR_BLUE, width=1.8, dash="dash"),
        hovertemplate="Kapasitas: %{y} bed<extra></extra>",
    ))

    fig.add_trace(go.Scatter(
        x=svc_df["week"],
        y=svc_df["patients_request"],
        name="Permintaan Pasien",
        mode="lines",
        line=dict(color=COLOR_SLATE_DARK, width=2.2),
        hovertemplate="Permintaan: %{y} pasien<extra></extra>",
    ))

    fig.update_layout(**_base_layout(
        title=dict(
            text="Kapasitas Bed vs Permintaan Masuk",
            x=0, y=1, xanchor="left", yanchor="bottom",
            font=dict(size=14, color=COLOR_TEXT, family=FONT_FAMILY),
        ),
        xaxis=dict(title=dict(text="Minggu Ke-", standoff=10), range=[0, 53], dtick=4),
        yaxis=dict(title=dict(text="Jumlah", standoff=12)),
        height=320,
    ))
    return fig


# ── 8. Komposisi Tenaga Medis per Unit ───────────────────────────────────────
def chart_staff_composition(staff_df: pd.DataFrame) -> go.Figure:
    fig = go.Figure()

    fig.add_trace(go.Bar(
        name="Dokter",
        x=staff_df["label"],
        y=staff_df["avg_dokter"],
        marker_color=COLOR_INDIGO,
    ))

    fig.add_trace(go.Bar(
        name="Perawat",
        x=staff_df["label"],
        y=staff_df["avg_perawat"],
        marker_color=COLOR_MARANATHA,
    ))

    fig.add_trace(go.Bar(
        name="Asisten Perawat",
        x=staff_df["label"],
        y=staff_df["avg_asisten"],
        marker_color=COLOR_AMBER,
    ))

    fig.update_layout(**_base_layout(
        title=dict(
            text="Rata-rata Tenaga Medis per Unit",
            x=0, y=1, xanchor="left", yanchor="bottom",
            font=dict(size=14, color=COLOR_TEXT, family=FONT_FAMILY),
        ),
        barmode="stack",
        yaxis=dict(title=dict(text="Jumlah Tenaga Medis", standoff=12)),
        height=330,
    ))
    return fig


# ── 9. Evaluasi Akurasi Model (Benchmark MAE) ────────────────────────────────
def chart_model_benchmark(results: list[dict]) -> go.Figure:
    if not results:
        return go.Figure()

    models = []
    maes = []
    colors = []

    sorted_res = sorted(results, key=lambda r: r["metrics"]["test"]["MAE"], reverse=True)
    min_mae = min(r["metrics"]["test"]["MAE"] for r in results)

    for r in sorted_res:
        name = f"{r.get('model', '').upper()} {r.get('run_id', '')}"
        mae = r["metrics"]["test"]["MAE"]
        models.append(name)
        maes.append(round(mae, 2))
        colors.append(COLOR_MARANATHA if abs(mae - min_mae) < 1e-4 else COLOR_SLATE_LIGHT)

    fig = go.Figure(go.Bar(
        x=maes,
        y=models,
        orientation="h",
        marker_color=colors,
        text=maes,
        textposition="outside",
        hovertemplate="%{y}<br>Test MAE: %{x} pasien<extra></extra>",
    ))

    fig.update_layout(**_base_layout(
        title=dict(
            text="Evaluasi Akurasi Model pada Test Set (MAE)",
            x=0, y=1, xanchor="left", yanchor="bottom",
            font=dict(size=14, color=COLOR_TEXT, family=FONT_FAMILY),
        ),
        xaxis=dict(title=dict(text="Mean Absolute Error (Pasien)", standoff=10)),
        yaxis=dict(title=dict(text="", standoff=10)),
        showlegend=False,
        height=340,
    ))
    return fig


# ── 10. Validasi Prediksi vs Aktual Test Set (Minggu 42-52) ──────────────────
def chart_test_predictions(pred_df: pd.DataFrame, service: str) -> go.Figure:
    svc_pred = pred_df[(pred_df["service"] == service) & (pred_df["split"] == "test")].sort_values("week")

    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=svc_pred["week"],
        y=svc_pred["y_raw"],
        name="Permintaan Aktual",
        mode="lines+markers",
        line=dict(color=COLOR_SLATE_DARK, width=2.2),
        marker=dict(size=6, symbol="circle"),
        hovertemplate="Minggu %{x}: %{y} pasien<extra></extra>",
    ))

    fig.add_trace(go.Scatter(
        x=svc_pred["week"],
        y=svc_pred["y_pred"],
        name="Prediksi Model",
        mode="lines+markers",
        line=dict(color=COLOR_MARANATHA, width=2.2, dash="dash"),
        marker=dict(size=6, symbol="diamond"),
        hovertemplate="Minggu %{x}: %{y:.1f} pasien<extra></extra>",
    ))

    fig.update_layout(**_base_layout(
        title=dict(
            text="Prediksi Model vs Data Aktual (Minggu 42-52)",
            x=0, y=1, xanchor="left", yanchor="bottom",
            font=dict(size=14, color=COLOR_TEXT, family=FONT_FAMILY),
        ),
        xaxis=dict(title=dict(text="Minggu Ke-", standoff=10), dtick=1),
        yaxis=dict(title=dict(text="Permintaan Pasien", standoff=12)),
        height=330,
    ))
    return fig
