"""
data_loader.py — Modul pemuat dan pemroses data RS Maranatha.
Menyediakan agregasi tingkat tahunan, bulanan, dan snapshot mingguan.
"""

import pandas as pd
import numpy as np
import json
from pathlib import Path
from functools import lru_cache

ROOT = Path(__file__).resolve().parent.parent.parent
RAW_DIR = ROOT / "data" / "raw"
PROC_DIR = ROOT / "data" / "processed"
RESULTS_DIR = ROOT / "results"

# ── Label Mapping ────────────────────────────────────────────────────────────
SERVICE_LABELS = {
    "ICU": "ICU (Intensive Care Unit)",
    "emergency": "IGD (Instalasi Gawat Darurat)",
    "general_medicine": "Rawat Inap Penyakit Dalam",
    "surgery": "Instalasi Bedah",
}

SERVICE_SHORT_LABELS = {
    "ICU": "ICU",
    "emergency": "IGD",
    "general_medicine": "Penyakit Dalam",
    "surgery": "Bedah",
}

EVENT_LABELS = {
    "none": "Normal",
    "flu": "Outbreak Flu",
    "donation": "Bakti Sosial / Donasi",
    "strike": "Mogok Kerja Nakes",
}

MONTH_NAMES = {
    1: "Jan", 2: "Feb", 3: "Mar", 4: "Apr",
    5: "Mei", 6: "Jun", 7: "Jul", 8: "Agu",
    9: "Sep", 10: "Okt", 11: "Nov", 12: "Des"
}


@lru_cache(maxsize=1)
def load_services_weekly() -> pd.DataFrame:
    """Data operasional mingguan per layanan (52 minggu, 4 layanan)."""
    df = pd.read_csv(RAW_DIR / "services_weekly.csv")
    return df


@lru_cache(maxsize=1)
def load_df_master() -> pd.DataFrame:
    """Data master gabungan dengan jumlah kehadiran staf dokter & perawat."""
    df = pd.read_csv(PROC_DIR / "df_master.csv")
    return df


@lru_cache(maxsize=1)
def load_patients() -> pd.DataFrame:
    """Data transaksi individual pasien."""
    df = pd.read_csv(RAW_DIR / "patients.csv")
    df["arrival_date"] = pd.to_datetime(df["arrival_date"])
    df["departure_date"] = pd.to_datetime(df["departure_date"])
    df["los_days"] = (df["departure_date"] - df["arrival_date"]).dt.days
    return df


@lru_cache(maxsize=1)
def load_staff() -> pd.DataFrame:
    """Master data staf medis rumah sakit."""
    return pd.read_csv(RAW_DIR / "staff.csv")


# ── 1. Rekapitulasi Tahunan (Makro 52 Minggu) ─────────────────────────────────
def compute_annual_summary(df: pd.DataFrame) -> dict:
    """Ringkasan akumulasi setahun penuh (52 minggu)."""
    total_request = int(df["patients_request"].sum())
    total_admitted = int(df["patients_admitted"].sum())
    total_refused = int(df["patients_refused"].sum())
    total_beds = int(df["available_beds"].sum())
    overall_bor = (total_admitted / total_beds * 100) if total_beds > 0 else 0
    avg_sat = float(df["patient_satisfaction"].mean())
    avg_weekly_req = total_request / 52
    avg_weekly_adm = total_admitted / 52

    return {
        "total_request": total_request,
        "total_admitted": total_admitted,
        "total_refused": total_refused,
        "overall_bor": round(overall_bor, 1),
        "avg_satisfaction": round(avg_sat, 1),
        "avg_weekly_req": round(avg_weekly_req, 0),
        "avg_weekly_adm": round(avg_weekly_adm, 0),
        "total_weeks": 52,
    }


# ── 2. Rekapitulasi Bulanan (12 Bulan) ────────────────────────────────────────
def compute_monthly_series(df: pd.DataFrame) -> pd.DataFrame:
    """Agregasi rekapitulasi data per bulan (Bulan 1 - 12)."""
    monthly = df.groupby("month").agg(
        total_request=("patients_request", "sum"),
        total_admitted=("patients_admitted", "sum"),
        total_refused=("patients_refused", "sum"),
        total_beds=("available_beds", "sum"),
        avg_satisfaction=("patient_satisfaction", "mean"),
    ).reset_index()

    monthly["month_name"] = monthly["month"].map(MONTH_NAMES)
    monthly["bor"] = (monthly["total_admitted"] / monthly["total_beds"] * 100).round(1)
    monthly["avg_satisfaction"] = monthly["avg_satisfaction"].round(1)
    return monthly


# ── 3. Detail Operasional Mingguan (Snapshot) ─────────────────────────────────
def compute_week_snapshot(df: pd.DataFrame, week_num: int) -> dict:
    """
    Menghitung metrik snapshot untuk satu minggu tertentu dan delatanya terhadap minggu sebelumnya.
    """
    curr = df[df["week"] == week_num]
    prev = df[df["week"] == (week_num - 1)] if week_num > 1 else None

    req_curr = int(curr["patients_request"].sum())
    adm_curr = int(curr["patients_admitted"].sum())
    ref_curr = int(curr["patients_refused"].sum())
    beds_curr = int(curr["available_beds"].sum())
    bor_curr = (adm_curr / beds_curr * 100) if beds_curr > 0 else 0
    sat_curr = float(curr["patient_satisfaction"].mean())

    if prev is not None and not prev.empty:
        req_prev = int(prev["patients_request"].sum())
        adm_prev = int(prev["patients_admitted"].sum())
        ref_prev = int(prev["patients_refused"].sum())
        beds_prev = int(prev["available_beds"].sum())
        bor_prev = (adm_prev / beds_prev * 100) if beds_prev > 0 else 0
        sat_prev = float(prev["patient_satisfaction"].mean())

        req_delta = req_curr - req_prev
        bor_delta = bor_curr - bor_prev
        ref_delta = ref_curr - ref_prev
        sat_delta = sat_curr - sat_prev
    else:
        req_delta = 0
        bor_delta = 0.0
        ref_delta = 0
        sat_delta = 0.0

    unit_status = []
    for _, row in curr.iterrows():
        svc = row["service"]
        svc_beds = row["available_beds"]
        svc_adm = row["patients_admitted"]
        svc_req = row["patients_request"]
        svc_ref = row["patients_refused"]
        svc_bor = (svc_adm / svc_beds * 100) if svc_beds > 0 else 0
        unit_status.append({
            "service": svc,
            "label": SERVICE_SHORT_LABELS.get(svc, svc),
            "available_beds": svc_beds,
            "patients_admitted": svc_adm,
            "patients_request": svc_req,
            "patients_refused": svc_ref,
            "bor": round(svc_bor, 1),
            "event": row["event"],
        })

    return {
        "week": week_num,
        "patients_request": req_curr,
        "patients_admitted": adm_curr,
        "patients_refused": ref_curr,
        "available_beds": beds_curr,
        "bor": round(bor_curr, 1),
        "patient_satisfaction": round(sat_curr, 1),
        "req_delta": req_delta,
        "bor_delta": round(bor_delta, 1),
        "ref_delta": ref_delta,
        "sat_delta": round(sat_delta, 1),
        "unit_status": unit_status,
    }


def compute_weekly_series(df: pd.DataFrame) -> pd.DataFrame:
    """Time-series agregasi rumah sakit secara mingguan (1-52)."""
    weekly = df.groupby("week").agg(
        total_request=("patients_request", "sum"),
        total_admitted=("patients_admitted", "sum"),
        total_refused=("patients_refused", "sum"),
        total_beds=("available_beds", "sum"),
        avg_satisfaction=("patient_satisfaction", "mean"),
    ).reset_index()

    weekly["bor"] = (weekly["total_admitted"] / weekly["total_beds"] * 100).round(1)
    weekly["refusal_rate"] = (weekly["total_refused"] / weekly["total_request"] * 100).round(1)
    return weekly


def compute_service_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Agregasi kinerja per unit layanan selama 52 minggu."""
    summary = df.groupby("service").agg(
        total_request=("patients_request", "sum"),
        total_admitted=("patients_admitted", "sum"),
        total_refused=("patients_refused", "sum"),
        total_beds=("available_beds", "sum"),
        avg_satisfaction=("patient_satisfaction", "mean"),
        avg_morale=("staff_morale", "mean"),
    ).reset_index()

    summary["bor"] = (summary["total_admitted"] / summary["total_beds"] * 100).round(1)
    summary["refusal_rate"] = (summary["total_refused"] / summary["total_request"] * 100).round(1)
    summary["label"] = summary["service"].map(SERVICE_SHORT_LABELS)
    return summary


def compute_staff_ratios(df_master: pd.DataFrame) -> pd.DataFrame:
    """Rasio beban kerja pasien terhadap tenaga medis (dokter dan perawat aktif)."""
    df_active = df_master[df_master["n_dokter"] > 0].copy()
    df_active["total_nakes"] = df_active["n_dokter"] + df_active["n_perawat"]
    df_active["rasio_pasien_nakes"] = df_active["patients_admitted"] / df_active["total_nakes"]

    res = df_active.groupby("service").agg(
        avg_dokter=("n_dokter", "mean"),
        avg_perawat=("n_perawat", "mean"),
        avg_asisten=("n_asisten", "mean"),
        avg_rasio=("rasio_pasien_nakes", "mean"),
        max_rasio=("rasio_pasien_nakes", "max"),
    ).reset_index()

    res["label"] = res["service"].map(SERVICE_SHORT_LABELS)
    for c in ["avg_dokter", "avg_perawat", "avg_asisten", "avg_rasio", "max_rasio"]:
        res[c] = res[c].round(1)
    return res


def load_model_results() -> list[dict]:
    """Membaca berkas JSON hasil training dari folder results/."""
    results = []
    if RESULTS_DIR.exists():
        for f in sorted(RESULTS_DIR.glob("*.json")):
            with open(f, "r", encoding="utf-8") as fp:
                data = json.load(fp)
                data["_file"] = f.name
                results.append(data)
    return results


def get_best_model_summary(results: list[dict]) -> dict | None:
    if not results:
        return None
    return min(results, key=lambda r: r["metrics"]["test"]["MAE"])
