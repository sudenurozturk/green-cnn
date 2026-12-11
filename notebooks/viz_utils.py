"""
viz_utils.py — Yalnızca görselleştirme. Eğitim / ölçüm / değerlendirme koduna dokunmaz,
test kümesini yeniden tahmin etmez: evaluate_final'ın kaydettiği
results/test_predictions_<model>.csv dosyasını okur.
"""
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tifffile
import io

from common import PATHS

ZIP_PATH = PATHS["data"] / "BBBC005_v1_images.zip"


def load_test_predictions(result_name: str) -> pd.DataFrame:
    """splits.csv'deki test satırları + o modelin kayıtlı tahminleri (sıra: idx_in_split)."""
    pred = pd.read_csv(PATHS["results"] / f"test_predictions_{result_name.replace(' ', '_')}.csv")
    splits = pd.read_csv(PATHS["data"] / "splits.csv")
    test = splits[splits.split == "test"].sort_values("idx_in_split").reset_index(drop=True)
    assert len(test) == len(pred) and np.allclose(test["count"], pred["y_true"]), "sıra uyuşmuyor"
    test["y_pred"] = pred["y_pred"].to_numpy()
    test["err"] = test["y_pred"] - test["count"]           # + fazla sayım, − eksik sayım
    test["abs_err"] = test["err"].abs()
    return test


def show_worst_errors(result_name: str, size: int, k: int = 8, one_per_scene: bool = True,
                      save: bool = True) -> pd.DataFrame:
    """
    En büyük mutlak hatalı k test görüntüsü.
    Üst satır: ham 696×520 görüntü. Alt satır: modelin gördüğü önbellek girişi (size×size).
    one_per_scene=True: aynı (C, s) sahnesinin farklı bulanıklık kopyaları tekrar etmesin diye
    her sahneden yalnızca en kötü bulanıklık seviyesi gösterilir.
    """
    df = load_test_predictions(result_name)
    ranked = df.sort_values("abs_err", ascending=False)
    if one_per_scene:
        ranked = ranked.drop_duplicates(["count", "site"])
    worst = ranked.head(k)
    X = np.load(PATHS["cache"] / f"X_test_{size}.npy", mmap_mode="r")

    fig, axes = plt.subplots(2, k, figsize=(2.6 * k, 5.6))
    axes = np.atleast_2d(axes).reshape(2, k)
    with zipfile.ZipFile(ZIP_PATH) as zf:
        members = {Path(n).name: n for n in zf.namelist()}
        for j, (_, r) in enumerate(worst.iterrows()):
            raw = tifffile.imread(io.BytesIO(zf.read(members[r.filename])))
            axes[0, j].imshow(raw, cmap="gray")
            axes[0, j].set_title(f"C={r['count']} → {r.y_pred:.1f}\nF={r.blur}, s={r.site:02d}, "
                                 f"hata={r.err:+.1f}", fontsize=9)
            axes[1, j].imshow(X[int(r.idx_in_split), 0].astype(np.float32), cmap="gray")
            axes[1, j].set_title(f"model girişi {size}px", fontsize=8)
    for a in axes.ravel():
        a.axis("off")
    fig.suptitle(f"{result_name}: en büyük {k} mutlak hata (test)", y=1.0)
    plt.tight_layout()
    if save:
        fname = f"worst_errors_{result_name.replace(' ', '_').replace('(', '').replace(')', '')}.png"
        plt.savefig(PATHS["figures"] / fname, dpi=110, bbox_inches="tight")
    plt.show()

    cols = ["filename", "count", "y_pred", "err", "blur", "site"]
    print(worst[cols].round(2).to_string(index=False))
    print(f"\nTüm test: ortalama hata (bias) = {df['err'].mean():+.3f} | "
          f"eksik sayım oranı = {(df['err'] < 0).mean():.1%} | "
          f"en kötü {k} içinde C ≥ 70 olanlar: {(worst['count'] >= 70).sum()}/{k}")
    return worst[cols]
