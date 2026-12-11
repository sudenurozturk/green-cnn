"""
common.py — Tüm notebook'ların ortak kullandığı küçük yardımcılar.

İçerik:
  - PATHS        : proje klasör yolları (notebooks/ içinden çalıştırılır)
  - set_seed     : random / numpy / torch seed'lerini sabitler
  - tracked      : her koşuyu CodeCarbon ile ölçen context manager
                   (başarısız koşular da kaydedilir)
  - regression_metrics : MAE, RMSE, R² (tüm modeller için tek değerlendirme kodu)
  - upsert_result      : results/results.csv tablosuna satır ekler/günceller
"""
from __future__ import annotations

import os
import random
import time
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

# ---------------------------------------------------------------- yollar
_here = Path.cwd()
ROOT = _here.parent if _here.name == "notebooks" else _here
PATHS = {
    "root": ROOT,
    "data": ROOT / "data",
    "cache": ROOT / "data" / "cache",
    "logs": ROOT / "logs",
    "results": ROOT / "results",
    "figures": ROOT / "results" / "figures",
    "weights": ROOT / "weights",
}
for _p in PATHS.values():
    _p.mkdir(parents=True, exist_ok=True)

SEED = 42


# ---------------------------------------------------------------- seed
def set_seed(seed: int = SEED, deterministic: bool = True) -> None:
    """Python, NumPy ve PyTorch rastgeleliğini aynı seed'e bağlar."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        if deterministic:
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
    except ImportError:
        pass


# ---------------------------------------------------------------- CodeCarbon
RUNS_CSV = PATHS["logs"] / "runs.csv"          # bizim koşu kaydımız (model / tür / durum)
EMISSIONS_CSV = PATHS["logs"] / "emissions.csv"  # CodeCarbon'un kendi ham çıktısı


@contextmanager
def tracked(run_name: str, model_tag: str, kind: str, notes: str = ""):
    """
    Her koşuyu CodeCarbon ile ölçer.

    run_name  : benzersiz koşu adı, ör. "owncnn_res128_run03"
    model_tag : hangi modele sayılacak, ör. "data_prep", "baseline", "owncnn", "resnet18"
    kind      : "prep" | "baseline" | "search" | "train" | "eval" | "ablation"

    Kullanım:
        with tracked("data_prep_v1", "data_prep", "prep") as run:
            ... iş ...
        print(run["kwh"], run["kg_co2"])

    Koşu hata verse bile tracker durdurulur ve logs/runs.csv'ye
    status="failed" olarak yazılır (başarısız koşular da toplama dahildir).
    """
    from codecarbon import OfflineEmissionsTracker

    tracker = OfflineEmissionsTracker(
        project_name=run_name,
        country_iso_code="TUR",          # Türkiye elektrik şebekesi karbon yoğunluğu
        output_dir=str(PATHS["logs"]),
        output_file="emissions.csv",     # tüm koşular aynı dosyaya satır ekler
        tracking_mode="process",         # CPU/RAM payı sadece bu Python sürecine göre
        measure_power_secs=5,            # kısa koşular için daha sık örnekleme
        log_level="error",
    )
    info = {"run_name": run_name, "model_tag": model_tag, "kind": kind}
    status = "ok"
    t0 = time.time()
    tracker.start()
    try:
        yield info
    except BaseException:
        status = "failed"
        raise
    finally:
        kg = tracker.stop() or 0.0
        data = getattr(tracker, "final_emissions_data", None)
        kwh = float(getattr(data, "energy_consumed", float("nan"))) if data else float("nan")
        info.update(
            kg_co2=float(kg),
            kwh=kwh,
            duration_s=round(time.time() - t0, 2),
            status=status,
        )
        row = {
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            **info,
            "cpu_model": getattr(data, "cpu_model", ""),
            "gpu_model": getattr(data, "gpu_model", ""),
            "notes": notes,
        }
        pd.DataFrame([row]).to_csv(
            RUNS_CSV, mode="a", header=not RUNS_CSV.exists(), index=False
        )
        print(
            f"[CodeCarbon] {run_name}: {kwh:.6f} kWh, {kg:.6f} kg CO2eq, "
            f"{info['duration_s']} s, status={status}"
        )


def project_footprint() -> pd.DataFrame:
    """logs/runs.csv'den model bazında toplam kWh ve kg CO2eq (tüm koşular)."""
    if not RUNS_CSV.exists():
        return pd.DataFrame()
    runs = pd.read_csv(RUNS_CSV)
    return (
        runs.groupby("model_tag")
        .agg(n_runs=("run_name", "count"), kwh=("kwh", "sum"), kg_co2=("kg_co2", "sum"))
        .reset_index()
    )


# ---------------------------------------------------------------- metrikler
def regression_metrics(y_true, y_pred) -> dict:
    """MAE, RMSE ve R² — tüm modeller bu fonksiyonla değerlendirilir."""
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    err = y_pred - y_true
    mae = np.mean(np.abs(err))
    rmse = np.sqrt(np.mean(err ** 2))
    ss_res = np.sum(err ** 2)
    ss_tot = np.sum((y_true - y_true.mean()) ** 2)
    r2 = 1.0 - ss_res / ss_tot
    return {"mae": mae, "rmse": rmse, "r2": r2}


# ---------------------------------------------------------------- sonuç tablosu
RESULTS_CSV = PATHS["results"] / "results.csv"
RESULT_COLUMNS = [
    "model", "params", "mflops_per_img", "test_mae", "test_rmse", "test_r2",
    "train_kwh", "train_kg_co2", "project_kg_co2", "ms_per_img",
    "kwh_per_1000_pred", "model_mb", "notes",
]


def upsert_result(row: dict) -> pd.DataFrame:
    """results.csv'de aynı 'model' adlı satırı günceller, yoksa ekler."""
    new = pd.DataFrame([{c: row.get(c, np.nan) for c in RESULT_COLUMNS}])
    if RESULTS_CSV.exists():
        df = pd.read_csv(RESULTS_CSV)
        df = df[df["model"] != row["model"]]
        df = pd.concat([df, new], ignore_index=True)
    else:
        df = new
    df.to_csv(RESULTS_CSV, index=False)
    return df
