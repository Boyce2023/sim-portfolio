#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""run_part1_concept_corr.py — 5Y & 2Y 60-Concept Correlation, Seesaw Map & Ward Clustering."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, leaves_list, linkage
from scipy.spatial.distance import squareform

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import corr_panel_lib as cpl  # noqa: E402

assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True


def _pair_stats(
    ex_mat: np.ndarray, ex5_mat: np.ndarray, ex_aw_mat: np.ndarray,
    sub_ids: list[str], sub_names: list[str],
    m5: np.ndarray, m2: np.ndarray,
    sub_mask: np.ndarray, cal: np.ndarray,
) -> pd.DataFrame:
    df5 = pd.DataFrame(ex_mat[m5], columns=sub_ids)
    df2 = pd.DataFrame(ex_mat[m2], columns=sub_ids)
    df2_5d = pd.DataFrame(ex5_mat[m2], columns=sub_ids)
    df2_aw = pd.DataFrame(ex_aw_mat[m2], columns=sub_ids)

    c5 = df5.corr(min_periods=100).to_numpy()
    c2 = df2.corr(min_periods=100).to_numpy()
    c2_5d = df2_5d.corr(min_periods=100).to_numpy()
    c2_aw = df2_aw.corr(min_periods=100).to_numpy()

    ti_2y = int(np.searchsorted(cal, "2025-07-01"))
    bits_2y = [(sub_mask[ti_2y] & (np.uint64(1) << np.uint64(s))) != 0 for s in range(len(sub_ids))]
    e2 = ex_mat[m2]
    e5 = ex_mat[m5]
    rows: list[dict[str, Any]] = []
    KS = len(sub_ids)
    for i in range(KS):
        for j in range(i + 1, KS):
            inter = int((bits_2y[i] & bits_2y[j]).sum())
            union = int((bits_2y[i] | bits_2y[j]).sum())
            jacc = round(inter / max(union, 1), 4)
            ok2 = np.isfinite(e2[:, i]) & np.isfinite(e2[:, j])
            x2, y2 = e2[ok2, i], e2[ok2, j]
            surge_any2 = (x2 > 0.02) | (y2 > 0.02)
            co_surge2 = float(((x2 > 0.01) & (y2 > 0.01))[surge_any2].mean()) if surge_any2.any() else 0.0
            co_surge2_strict = float(((x2 > 0.02) & (y2 > 0.02))[surge_any2].mean()) if surge_any2.any() else 0.0
            crash_any2 = (x2 < -0.02) | (y2 < -0.02)
            co_crash2 = float(((x2 < -0.01) & (y2 < -0.01))[crash_any2].mean()) if crash_any2.any() else 0.0
            opp_surge2 = float((((x2 > 0.02) & (y2 < 0.0)) | ((y2 > 0.02) & (x2 < 0.0)))[surge_any2].mean()) if surge_any2.any() else 0.0

            ok5 = np.isfinite(e5[:, i]) & np.isfinite(e5[:, j])
            x5, y5 = e5[ok5, i], e5[ok5, j]
            surge_any5 = (x5 > 0.02) | (y5 > 0.02)
            co_surge5 = float(((x5 > 0.01) & (y5 > 0.01))[surge_any5].mean()) if surge_any5.any() else 0.0
            crash_any5 = (x5 < -0.02) | (y5 < -0.02)
            co_crash5 = float(((x5 < -0.01) & (y5 < -0.01))[crash_any5].mean()) if crash_any5.any() else 0.0
            opp_surge5 = float((((x5 > 0.02) & (y5 < 0.0)) | ((y5 > 0.02) & (x5 < 0.0)))[surge_any5].mean()) if surge_any5.any() else 0.0

            rows.append({
                "id_a": sub_ids[i], "name_a": sub_names[i],
                "id_b": sub_ids[j], "name_b": sub_names[j],
                "jaccard_202507": jacc,
                "corr_5y_1d": round(float(c5[i, j]), 4),
                "corr_2y_1d": round(float(c2[i, j]), 4),
                "corr_2y_5d": round(float(c2_5d[i, j]), 4),
                "corr_2y_aw_1d": round(float(c2_aw[i, j]), 4),
                "shift_2y_minus_5y": round(float(c2[i, j] - c5[i, j]), 4),
                "co_surge_rate_2y": round(co_surge2, 4),
                "co_surge2pct_rate_2y": round(co_surge2_strict, 4),
                "co_crash_rate_2y": round(co_crash2, 4),
                "opp_move_rate_2y": round(opp_surge2, 4),
                "co_surge_rate_5y": round(co_surge5, 4),
                "co_crash_rate_5y": round(co_crash5, 4),
                "opp_move_rate_5y": round(opp_surge5, 4),
                "n_surge_days_2y": int(surge_any2.sum()),
                "n_crash_days_2y": int(crash_any2.sum()),
            })
    return pd.DataFrame(rows)


def _plot_clustered_heatmap(corr_df: pd.DataFrame, sub_ids: list[str], sub_names: list[str], out_png: Path, n_clusters: int = 7) -> pd.DataFrame:
    cmat = corr_df.to_numpy(dtype=np.float64).copy()
    np.fill_diagonal(cmat, 1.0)
    dist_mat = np.sqrt(np.clip(2.0 * (1.0 - cmat), 0.0, 4.0))
    np.fill_diagonal(dist_mat, 0.0)
    Z = linkage(squareform(dist_mat, checks=False), method="ward")
    order = leaves_list(Z)
    cl_raw = fcluster(Z, t=n_clusters, criterion="maxclust")

    # Renumber clusters in leaf order 1..n_clusters
    remap: dict[int, int] = {}
    for idx in order:
        if int(cl_raw[idx]) not in remap:
            remap[int(cl_raw[idx])] = len(remap) + 1
    cl_ord = [remap[int(cl_raw[idx])] for idx in order]

    lbls = [f"[C{cl_ord[k]}] {sub_names[idx]}" for k, idx in enumerate(order)]
    mat_ord = cmat[np.ix_(order, order)]

    plt.rcParams["font.sans-serif"] = ["Hiragino Sans GB", "Arial Unicode MS", "Heiti TC", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    fig, ax = plt.subplots(figsize=(17, 15.5), dpi=220)
    im = ax.imshow(mat_ord, cmap="RdBu_r", vmin=-0.65, vmax=0.85, aspect="equal", interpolation="nearest")

    # Cluster separator lines
    for k in range(1, len(order)):
        if cl_ord[k] != cl_ord[k - 1]:
            ax.axhline(k - 0.5, color="#111111", linewidth=1.6)
            ax.axvline(k - 0.5, color="#111111", linewidth=1.6)

    ax.set_xticks(np.arange(len(lbls)))
    ax.set_yticks(np.arange(len(lbls)))
    ax.set_xticklabels(lbls, rotation=90, fontsize=7.5)
    ax.set_yticklabels(lbls, fontsize=7.5)
    ax.set_title("A股60个核心细分题材 2年超额收益相关性聚类热力图 (2024-12-01 至 2026-12-04, 剔除市场Beta)", fontsize=14, fontweight="bold", pad=16)
    cbar = fig.colorbar(im, ax=ax, fraction=0.032, pad=0.02)
    cbar.set_label("日超额收益 Pearson 相关系数", fontsize=10)
    fig.tight_layout()
    fig.savefig(out_png, dpi=220, bbox_inches="tight")
    plt.close(fig)

    cl_rows = [
        {"cluster_id": cl_ord[k], "leaf_pos": k + 1, "sub_id": sub_ids[idx], "sub_name": sub_names[idx]}
        for k, idx in enumerate(order)
    ]
    return pd.DataFrame(cl_rows)


def main() -> None:
    t0 = time.time()
    print("[1/4] Loading A-share active+delisted price & ST panel (2021-01-04..2026-12-04)...")
    panel = cpl.load_price_and_st_panel("2026-12-04")
    cal, sub_ids, sub_names = panel["cal"], panel["sub_ids"], panel["sub_names"]
    print(f"  cal={cal[0]}..{cal[-1]} (T={len(cal)}, N={len(panel['codes'])})")

    print("[2/4] Building PIT stock->60 subtheme masks (orig + F5A_B6_PURITY60 overlay)...")
    masks = cpl.build_pit_sub_masks(panel, "2026-12-04")
    ret_f5a = cpl.compute_concept_return_panels(panel, masks["sub_mask_f5a"], min_const=3)
    ret_orig = cpl.compute_concept_return_panels(panel, masks["sub_mask_orig"], min_const=3)

    # Save daily panels
    for fn, mat in [
        ("concept_daily_raw_ew.parquet", ret_f5a["r_ew_1d"]),
        ("concept_daily_excess_ew.parquet", ret_f5a["ex_ew_1d"]),
        ("concept_daily_excess_5d_ew.parquet", ret_f5a["ex_ew_5d"]),
        ("concept_daily_excess_aw.parquet", ret_f5a["ex_aw_1d"]),
    ]:
        df_o = pd.DataFrame(mat, columns=sub_ids)
        df_o.insert(0, "trade_date", cal)
        df_o.to_parquet(THIS_DIR / fn, index=False)

    m5 = (cal >= "2021-12-01") & (cal <= "2026-12-04")
    m2 = (cal >= "2024-12-01") & (cal <= "2026-12-04")
    m_pre25 = (cal >= "2021-12-01") & (cal <= "2024-12-31")
    print(f"[3/4] Computing correlations (5Y={int(m5.sum())}d, 2Y={int(m2.sum())}d, Pre2025={int(m_pre25.sum())}d)...")

    c_5y_ex1 = pd.DataFrame(ret_f5a["ex_ew_1d"][m5], columns=sub_ids).corr(min_periods=100)
    c_2y_ex1 = pd.DataFrame(ret_f5a["ex_ew_1d"][m2], columns=sub_ids).corr(min_periods=100)
    c_2y_ex5 = pd.DataFrame(ret_f5a["ex_ew_5d"][m2], columns=sub_ids).corr(min_periods=100)
    c_5y_raw1 = pd.DataFrame(ret_f5a["r_ew_1d"][m5], columns=sub_ids).corr(min_periods=100)
    c_2y_aw1 = pd.DataFrame(ret_f5a["ex_aw_1d"][m2], columns=sub_ids).corr(min_periods=100)
    c_2y_orig1 = pd.DataFrame(ret_orig["ex_ew_1d"][m2], columns=sub_ids).corr(min_periods=100)
    c_pre25_ex1 = pd.DataFrame(ret_f5a["ex_ew_1d"][m_pre25], columns=sub_ids).corr(min_periods=100)

    c_5y_ex1.to_csv(THIS_DIR / "corr_5y_excess_1d.csv")
    c_2y_ex1.to_csv(THIS_DIR / "corr_2y_excess_1d.csv")
    c_2y_ex5.to_csv(THIS_DIR / "corr_2y_excess_5d.csv")
    c_5y_raw1.to_csv(THIS_DIR / "corr_5y_raw_1d.csv")
    c_2y_aw1.to_csv(THIS_DIR / "corr_2y_excess_1d_aw.csv")
    c_2y_orig1.to_csv(THIS_DIR / "corr_2y_excess_1d_origmask.csv")
    c_pre25_ex1.to_csv(THIS_DIR / "corr_pre2025_excess_1d.csv")

    pairs = _pair_stats(ret_f5a["ex_ew_1d"], ret_f5a["ex_ew_5d"], ret_f5a["ex_aw_1d"], sub_ids, sub_names, m5, m2, masks["sub_mask_f5a"], cal)
    pairs.sort_values("corr_2y_1d", ascending=False).head(25).to_csv(THIS_DIR / "top25_comoving_2y.csv", index=False)
    pairs[pairs["jaccard_202507"] < 0.40].sort_values("corr_2y_1d", ascending=False).head(25).to_csv(THIS_DIR / "top25_comoving_2y_disjoint.csv", index=False)
    pairs.sort_values("corr_5y_1d", ascending=False).head(25).to_csv(THIS_DIR / "top25_comoving_5y.csv", index=False)
    pairs.sort_values("corr_2y_1d", ascending=True).head(20).to_csv(THIS_DIR / "top20_seesaw_2y.csv", index=False)
    pairs.sort_values("corr_5y_1d", ascending=True).head(20).to_csv(THIS_DIR / "top20_seesaw_5y.csv", index=False)
    pairs.reindex(pairs["shift_2y_minus_5y"].abs().sort_values(ascending=False).index).to_csv(THIS_DIR / "structural_shifts_5y_to_2y.csv", index=False)
    np.savez_compressed(
        THIS_DIR / "part1_panels_cache.npz",
        cal=cal, codes=panel["codes"], sub_ids=np.array(sub_ids),
        sub_mask_orig=masks["sub_mask_orig"], sub_mask_f5a=masks["sub_mask_f5a"],
        ex_ew_1d_f5a=ret_f5a["ex_ew_1d"], ex_ew_1d_orig=ret_orig["ex_ew_1d"],
        ex_ew_3d_f5a=ret_f5a["ex_ew_3d"], ex_ew_3d_orig=ret_orig["ex_ew_3d"],
        ex_ew_5d_f5a=ret_f5a["ex_ew_5d"], ex_ew_5d_orig=ret_orig["ex_ew_5d"],
        ex_ew_20d_f5a=ret_f5a["ex_ew_20d"], ex_ew_20d_orig=ret_orig["ex_ew_20d"],
    )

    print("[4/4] Clustering (Ward, 7 tribes) & rendering concept_corr_2y_heatmap.png...")
    cl_df = _plot_clustered_heatmap(c_2y_ex1, sub_ids, sub_names, THIS_DIR / "concept_corr_2y_heatmap.png", n_clusters=7)
    cl_df.to_csv(THIS_DIR / "clusters_2y.csv", index=False)

    # Check robustness: corr between upper triangles of 2Y EW vs AW vs OrigMask
    iu = np.triu_indices(60, k=1)
    r_ew_aw = float(np.corrcoef(c_2y_ex1.to_numpy()[iu], c_2y_aw1.to_numpy()[iu])[0, 1])
    r_ew_orig = float(np.corrcoef(c_2y_ex1.to_numpy()[iu], c_2y_orig1.to_numpy()[iu])[0, 1])
    r_1d_5d = float(np.corrcoef(c_2y_ex1.to_numpy()[iu], c_2y_ex5.to_numpy()[iu])[0, 1])

    p1_meta = {
        "T": int(len(cal)), "N": int(len(panel["codes"])),
        "cal_range": [str(cal[0]), str(cal[-1])],
        "n_5y_days": int(m5.sum()), "n_2y_days": int(m2.sum()), "n_pre25_days": int(m_pre25.sum()),
        "f5a_replaced_stock_days": int(masks["rep_flag"].sum()),
        "robustness_pair_corr_2y_ew_vs_aw": round(r_ew_aw, 4),
        "robustness_pair_corr_2y_ew_vs_origmask": round(r_ew_orig, 4),
        "robustness_pair_corr_2y_1d_vs_5d": round(r_1d_5d, 4),
        "elapsed_sec": round(time.time() - t0, 2),
    }
    (THIS_DIR / "part1_meta.json").write_text(json.dumps(p1_meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print("PART 1 META:", json.dumps(p1_meta, ensure_ascii=False))


if __name__ == "__main__":
    main()
