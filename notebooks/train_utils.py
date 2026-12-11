"""
train_utils.py — Tüm modeller için ORTAK eğitim, değerlendirme ve ölçüm kodu.

Adil karşılaştırma için 02 (kendi CNN) ve 03 (standart modeller) notebook'ları
aynı fonksiyonları kullanır:
  load_split            : önbellekten X, y (GPU'ya bir kez yüklenir)
  augment               : count-preserving augmentation (flip + 90° döndürme)
  train_model           : AdamW + ReduceLROnPlateau + early stopping + AMP, CodeCarbon ile ölçülür
  lr_search             : küçük alt kümede kısa LR araması (her deneme ölçülür)
  profile_model         : parametre, MACs ve katman tablosu (hook tabanlı)
  evaluate_final        : TEST kümesi (model başına bir kez), enerji / 1000 tahmin, gecikme
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from common import PATHS, SEED, set_seed, tracked, regression_metrics, RUNS_CSV

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
USE_AMP = DEVICE.type == "cuda"
TARGET_SCALE = 100.0          # model y/100 öğrenir; metrikler hücre cinsinden hesaplanır


# ============================================================== veri
def load_split(split: str, size: int):
    """X: (N,1,S,S) float16, y: (N,) float32 — ikisi de doğrudan DEVICE'a yüklenir."""
    X = np.load(PATHS["cache"] / f"X_{split}_{size}.npy")
    y = np.load(PATHS["cache"] / f"y_{split}.npy")
    return torch.from_numpy(X).to(DEVICE), torch.from_numpy(y).to(DEVICE)


def augment(x: torch.Tensor) -> torch.Tensor:
    """
    Hücre sayısını DEĞİŞTİRMEYEN rastgele dönüşümler (kırpma yok!):
    her örneğe rastgele 0/90/180/270° döndürme + %50 yatay çevirme
    → kare görüntünün 8 simetrisinin (dihedral grup D4) hepsi.
    """
    x = x.clone()
    k = torch.randint(0, 4, (x.shape[0],), device=x.device)
    for r in range(1, 4):
        idx = k == r
        if idx.any():
            x[idx] = torch.rot90(x[idx], r, dims=(2, 3))
    flip = torch.rand(x.shape[0], device=x.device) < 0.5
    x[flip] = torch.flip(x[flip], dims=(3,))
    return x


@torch.inference_mode()
def predict(model: nn.Module, X: torch.Tensor, batch_size: int = 256) -> np.ndarray:
    """Hücre cinsinden tahminler (N,)."""
    model.eval()
    out = []
    for i in range(0, len(X), batch_size):
        with torch.autocast(DEVICE.type, dtype=torch.float16, enabled=USE_AMP):
            p = model(X[i:i + batch_size].float())
        out.append(p.float().squeeze(1))
    return (torch.cat(out) * TARGET_SCALE).cpu().numpy()


# ============================================================== eğitim
def _init_output_bias(model: nn.Module, y_train: torch.Tensor):
    """Son Linear katmanın bias'ını hedef ortalamasına ayarla (tüm modellere aynı kural)."""
    last = [m for m in model.modules() if isinstance(m, nn.Linear)][-1]
    with torch.no_grad():
        last.bias.fill_(float(y_train.mean()) / TARGET_SCALE)


def train_model(
    make_model,                 # parametresiz fonksiyon → yeni model (ör. lambda: OwnCNN())
    run_name: str,
    model_tag: str,
    kind: str = "train",
    size: int = 128,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    batch_size: int = 64,
    max_epochs: int = 40,
    patience: int = 6,
    min_delta: float = 0.01,    # hücre cinsinden; bundan küçük iyileşme "iyileşme" sayılmaz
    huber_beta: float = 0.05,   # y/100 ölçeğinde → 5 hücre
    train_frac: float = 1.0,    # LR araması için alt küme oranı
    save_weights: bool = True,
    notes: str = "",
    verbose: bool = True,
):
    set_seed(SEED)
    X_tr, y_tr = load_split("train", size)
    X_va, y_va = load_split("val", size)
    if train_frac < 1.0:
        g = torch.Generator().manual_seed(SEED)
        idx = torch.randperm(len(X_tr), generator=g)[: int(len(X_tr) * train_frac)].to(DEVICE)
        X_tr, y_tr = X_tr[idx], y_tr[idx]
    y_va_np = y_va.cpu().numpy()

    model = make_model().to(DEVICE)
    _init_output_bias(model, y_tr)
    criterion = nn.SmoothL1Loss(beta=huber_beta)          # Huber kaybı
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=2)
    scaler = torch.amp.GradScaler(DEVICE.type, enabled=USE_AMP)

    history, best = [], {"val_mae": float("inf"), "epoch": -1, "state": None}
    g = torch.Generator(device=DEVICE).manual_seed(SEED)

    with tracked(run_name, model_tag=model_tag, kind=kind, notes=notes) as run:
        for epoch in range(1, max_epochs + 1):
            t0 = time.time()
            model.train()
            perm = torch.randperm(len(X_tr), device=DEVICE, generator=g)
            loss_sum, n_seen = 0.0, 0
            for i in range(0, len(perm), batch_size):
                b = perm[i:i + batch_size]
                xb = augment(X_tr[b].float())
                yb = (y_tr[b] / TARGET_SCALE).unsqueeze(1)
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(DEVICE.type, dtype=torch.float16, enabled=USE_AMP):
                    pred = model(xb)
                loss = criterion(pred.float(), yb)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                loss_sum += loss.item() * len(b)
                n_seen += len(b)

            val_mae = regression_metrics(y_va_np, predict(model, X_va))["mae"]
            scheduler.step(val_mae)
            history.append({"epoch": epoch, "train_loss": loss_sum / n_seen, "val_mae": val_mae,
                            "lr": optimizer.param_groups[0]["lr"], "sec": round(time.time() - t0, 2)})
            if verbose:
                print(f"  ep {epoch:>2} | loss {loss_sum / n_seen:.5f} | val MAE {val_mae:6.3f} "
                      f"| lr {optimizer.param_groups[0]['lr']:.1e} | {history[-1]['sec']} s")

            if val_mae < best["val_mae"] - min_delta:
                best = {"val_mae": val_mae, "epoch": epoch,
                        "state": {k: v.detach().clone() for k, v in model.state_dict().items()}}
            elif epoch - best["epoch"] >= patience:
                if verbose:
                    print(f"  early stopping: {patience} epoch boyunca iyileşme yok (en iyi ep {best['epoch']})")
                break

    model.load_state_dict(best["state"])
    hist = pd.DataFrame(history)
    hist.to_csv(PATHS["logs"] / f"history_{run_name}.csv", index=False)
    weights_path = None
    if save_weights:
        weights_path = PATHS["weights"] / f"{run_name}.pt"
        torch.save(model.state_dict(), weights_path)

    return {
        "model": model, "history": hist, "best_val_mae": best["val_mae"], "best_epoch": best["epoch"],
        "epochs_run": len(history), "kwh": run["kwh"], "kg_co2": run["kg_co2"],
        "duration_s": run["duration_s"], "weights_path": weights_path, "lr": lr, "size": size,
    }


def lr_search(make_model, model_tag: str, lrs, size=128, train_frac=0.25, epochs=6, prefix=None, **kw):
    """Küçük alt kümede kısa eğitimlerle LR seçimi. Her deneme ayrı ölçülen bir koşu (kind='search')."""
    prefix = prefix or f"{model_tag}_lrsearch"
    rows = []
    for lr in lrs:
        print(f"--- LR = {lr:g}")
        r = train_model(make_model, run_name=f"{prefix}_lr{lr:g}", model_tag=model_tag, kind="search",
                        size=size, lr=lr, train_frac=train_frac, max_epochs=epochs, patience=epochs,
                        save_weights=False, notes=f"lr search {train_frac:.0%} subset, {epochs} ep",
                        verbose=False, **kw)
        rows.append({"lr": lr, "best_val_mae": r["best_val_mae"], "kwh": r["kwh"], "kg_co2": r["kg_co2"]})
        print(f"    en iyi val MAE = {r['best_val_mae']:.3f}")
    df = pd.DataFrame(rows)
    df.to_csv(PATHS["logs"] / f"{prefix}.csv", index=False)
    return df, float(df.loc[df["best_val_mae"].idxmin(), "lr"])


# ============================================================== profil: parametre, MACs, RF
def profile_model(model: nn.Module, size: int = 128, receptive_field: bool = False) -> dict:
    """
    Her yaprak (leaf) modülün çıkış şekli, parametre sayısı ve MACs değeri forward hook'larla toplanır.
    MACs kuralı (tüm modeller için aynı): yalnızca Conv2d ve Linear sayılır.
      Conv2d : H_out · W_out · C_out · (C_in / groups) · k_h · k_w
      Linear : in_features · out_features
    BN, aktivasyon, pooling ihmal edilir (toplamın %1'inden azı).
    receptive_field=True: katmanlar sıralı (dallanmasız) ise RF ve jump da hesaplanır.
        RF_l = RF_{l-1} + (k - 1) · j_{l-1},   j_l = j_{l-1} · s
    """
    rows, hooks = [], []

    def hook(name):
        def fn(m, inp, out):
            if isinstance(m, nn.Conv2d):
                macs = out.shape[2] * out.shape[3] * m.out_channels * (m.in_channels // m.groups) \
                       * m.kernel_size[0] * m.kernel_size[1]
            elif isinstance(m, nn.Linear):
                macs = m.in_features * m.out_features
            else:
                macs = 0
            rows.append({"layer": name, "type": type(m).__name__,
                         "out_shape": "×".join(str(d) for d in out.shape[1:]),
                         "params": sum(p.numel() for p in m.parameters(recurse=False)),
                         "macs": macs, "_m": m})
        return fn

    for name, m in model.named_modules():
        if len(list(m.children())) == 0:
            hooks.append(m.register_forward_hook(hook(name)))
    was_training = model.training
    model.eval()
    dev = next(model.parameters()).device
    with torch.no_grad():
        model(torch.zeros(1, 1, size, size, device=dev))
    for h in hooks:
        h.remove()
    model.train(was_training)

    if receptive_field:
        rf, j, is_global = 1, 1, False
        for r in rows:
            m = r["_m"]
            if isinstance(m, nn.AdaptiveAvgPool2d):
                is_global = True             # GAP sonrası her nöron tüm görüntüyü görür
            if is_global:
                r["rf"], r["jump"] = "global", "-"
                continue
            if isinstance(m, (nn.Conv2d, nn.MaxPool2d, nn.AvgPool2d)):
                k = m.kernel_size if isinstance(m.kernel_size, int) else m.kernel_size[0]
                s = m.stride if isinstance(m.stride, int) else m.stride[0]
                rf, j = rf + (k - 1) * j, j * s
            r["rf"], r["jump"] = rf, j

    table = pd.DataFrame(rows).drop(columns="_m")
    total_params = sum(p.numel() for p in model.parameters())
    total_macs = int(table["macs"].sum())
    return {"table": table, "params": total_params, "macs": total_macs,
            "mflops": 2 * total_macs / 1e6}      # 1 MAC = 1 çarpma + 1 toplama = 2 FLOP


def model_size_mb(model: nn.Module, path: Path | None = None) -> float:
    path = path or (PATHS["weights"] / "_tmp_size.pt")
    torch.save(model.state_dict(), path)
    mb = path.stat().st_size / 1e6
    if path.name == "_tmp_size.pt":
        path.unlink()
    return mb


# ============================================================== final test değerlendirmesi
TEST_LOG = PATHS["logs"] / "test_evals.csv"


def evaluate_final(model: nn.Module, result_name: str, model_tag: str, size: int = 128,
                   run_suffix: str = "", energy_min_seconds: float = 30.0,
                   latency_iters: int = 200, force: bool = False) -> dict:
    """
    TEST kümesini kullanan TEK fonksiyon. Aynı result_name ile ikinci kez çağrılırsa hata verir
    (kural: test kümesi her final model için yalnızca bir kez kullanılır).

    1) Test tahminleri → MAE / RMSE / R²
    2) Enerji / 1000 tahmin: test kümesi en az 'energy_min_seconds' saniye boyunca tekrar tekrar
       tahmin edilir. Tek geçiş (576 görüntü, GPU'da < 0.1 s) CodeCarbon'un 5 s'lik ölçüm aralığına
       göre çok kısa olurdu. Ölçülen kWh, yapılan toplam tahmin sayısına bölünüp 1000 ile çarpılır.
    3) Gecikme: batch=1, ısınma sonrası 'latency_iters' tekrarın ortalaması (ms / görüntü).
    """
    if TEST_LOG.exists() and not force:
        done = pd.read_csv(TEST_LOG)
        if result_name in set(done["result_name"]):
            raise RuntimeError(f"'{result_name}' test kümesinde zaten değerlendirildi (test_evals.csv).")

    X_te, y_te = load_split("test", size)
    model = model.to(DEVICE).eval()

    with tracked(f"{model_tag}_test_eval{run_suffix}", model_tag=model_tag, kind="eval",
                 notes=f"test metrics + repeated passes >= {energy_min_seconds}s for energy") as run_e:
        y_pred = predict(model, X_te)
        n_passes, t0 = 1, time.time()
        while time.time() - t0 < energy_min_seconds:
            predict(model, X_te)
            n_passes += 1
    n_pred = len(X_te) * n_passes
    metrics = regression_metrics(y_te.cpu().numpy(), y_pred)

    with tracked(f"{model_tag}_latency{run_suffix}", model_tag=model_tag, kind="eval", notes="batch=1 latency") as _:
        x1 = X_te[:1].float()
        with torch.inference_mode():
            for _i in range(20):                                    # ısınma
                model(x1)
            if DEVICE.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _i in range(latency_iters):
                model(x1)
            if DEVICE.type == "cuda":
                torch.cuda.synchronize()
            ms = (time.perf_counter() - t0) / latency_iters * 1000

    out = {"result_name": result_name, "test_mae": metrics["mae"], "test_rmse": metrics["rmse"],
           "test_r2": metrics["r2"], "kwh_per_1000_pred": run_e["kwh"] / n_pred * 1000,
           "ms_per_img": ms, "n_energy_pred": n_pred, "y_pred": y_pred, "y_true": y_te.cpu().numpy()}
    log = {k: v for k, v in out.items() if k not in ("y_pred", "y_true")}
    pd.DataFrame([{"timestamp": pd.Timestamp.now().isoformat(timespec="seconds"), **log}]).to_csv(
        TEST_LOG, mode="a", header=not TEST_LOG.exists(), index=False)
    pd.DataFrame({"y_true": out["y_true"], "y_pred": y_pred}).to_csv(
        PATHS["results"] / f"test_predictions_{result_name.replace(' ', '_')}.csv", index=False)
    return out


def project_kg(model_tag: str) -> float:
    """Bir modele ait TÜM koşuların (search + train + eval, başarısızlar dahil) kg CO2eq toplamı."""
    runs = pd.read_csv(RUNS_CSV)
    return float(runs.loc[runs["model_tag"] == model_tag, "kg_co2"].sum())
