#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""run_track2_paofu.py — W1_B1_PAOFU_0925 plateau, orthogonality vs L2 & paired exits."""
from __future__ import annotations

import json, pickle, sys, time

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd

from _cb_common import CACHE_DIR, JW_DIR, OUT_DIR, load_csi300
from _cb_metrics import eval_all_splits, paired_exit_delta


def _prep_df(df: pd.DataFrame, exit_k: str, fee_k: str) -> pd.DataFrame:
    out = df.copy()
    out["net_ret"] = out[f"{exit_k}_{fee_k}_r"].astype(float)
    out["exit_date"] = out[f"{exit_k}_{fee_k}_ed"].astype(str)
    out["exit_hhmm"] = out[f"{exit_k}_{fee_k}_eh"].astype(int)
    out["mtm"] = out[f"{exit_k}_80_mtm"]
    return out


def _spec_masks(d: pd.DataFrame) -> list[tuple[str, pd.Series, str]]:
    hyg = (~d["t1_zdjk_any"]) & (d["t1_reg_letter_10d"].fillna(0) == 0) & (~d["t1_tox_90d"].fillna(False))
    no_tox = (~d["t1_zdjk_any"]) & (d["t1_reg_letter_10d"].fillna(0) == 0)
    a34 = (d["space_10d100_t1"] > 0.0) & (d["space_30d200_t1"] > 18.0)
    base_core = (d["t1_margin_elig"].fillna(False)) & (d["t1_dist_ma20"] > 0) & (d["t1_amt_ratio_20d"] >= 1.1)
    op_m1_p25 = d["open_ret"].between(-0.01, 0.025)
    b0 = hyg & (d["t1_is_zt"] == 0) & (d["t1_fund_cnt_strict_pit"] >= 5) & (d["t1_mr_rk_nb"] <= 10) & (d["t1_ret20_pct_rk"] >= 0.80) & (d["t1_amt_yi"] >= 8.0) & base_core & op_m1_p25
    return [
        ("B00_BASE_f5_top10nb_rk80_amt8_op1025", b0, "t1_mr_s4_nb"),
        ("B01_top10_s4reflex", hyg & (d["t1_is_zt"] == 0) & (d["t1_fund_cnt_strict_pit"] >= 5) & (d["t1_mr_rk_s4"] <= 10) & (d["t1_ret20_pct_rk"] >= 0.80) & (d["t1_amt_yi"] >= 8.0) & base_core & op_m1_p25, "t1_mr_s4"),
        ("B02_top5_nb", hyg & (d["t1_is_zt"] == 0) & (d["t1_fund_cnt_strict_pit"] >= 5) & (d["t1_mr_rk_nb"] <= 5) & (d["t1_ret20_pct_rk"] >= 0.80) & (d["t1_amt_yi"] >= 8.0) & base_core & op_m1_p25, "t1_mr_s4_nb"),
        ("B03_top15_nb", hyg & (d["t1_is_zt"] == 0) & (d["t1_fund_cnt_strict_pit"] >= 5) & (d["t1_mr_rk_nb"] <= 15) & (d["t1_ret20_pct_rk"] >= 0.80) & (d["t1_amt_yi"] >= 8.0) & base_core & op_m1_p25, "t1_mr_s4_nb"),
        ("B04_no_mainline", hyg & (d["t1_is_zt"] == 0) & (d["t1_fund_cnt_strict_pit"] >= 5) & (d["t1_ret20_pct_rk"] >= 0.80) & (d["t1_amt_yi"] >= 8.0) & base_core & op_m1_p25, "t1_amt_yi"),
        ("B05_fund_ge3", hyg & (d["t1_is_zt"] == 0) & (d["t1_fund_cnt_strict_pit"] >= 3) & (d["t1_mr_rk_nb"] <= 10) & (d["t1_ret20_pct_rk"] >= 0.80) & (d["t1_amt_yi"] >= 8.0) & base_core & op_m1_p25, "t1_mr_s4_nb"),
        ("B06_fund_ge8", hyg & (d["t1_is_zt"] == 0) & (d["t1_fund_cnt_strict_pit"] >= 8) & (d["t1_mr_rk_nb"] <= 10) & (d["t1_ret20_pct_rk"] >= 0.80) & (d["t1_amt_yi"] >= 8.0) & base_core & op_m1_p25, "t1_mr_s4_nb"),
        ("B07_top50pm_ge1", hyg & (d["t1_is_zt"] == 0) & (d["t1_top50_pm_cnt"] >= 1) & (d["t1_mr_rk_nb"] <= 10) & (d["t1_ret20_pct_rk"] >= 0.80) & (d["t1_amt_yi"] >= 8.0) & base_core & op_m1_p25, "t1_mr_s4_nb"),
        ("B08_fund_yoy_pos", b0 & (d["t1_fund_yoy"] > 0), "t1_mr_s4_nb"),
        ("B09_rk75", hyg & (d["t1_is_zt"] == 0) & (d["t1_fund_cnt_strict_pit"] >= 5) & (d["t1_mr_rk_nb"] <= 10) & (d["t1_ret20_pct_rk"] >= 0.75) & (d["t1_amt_yi"] >= 8.0) & base_core & op_m1_p25, "t1_mr_s4_nb"),
        ("B10_rk85", hyg & (d["t1_is_zt"] == 0) & (d["t1_fund_cnt_strict_pit"] >= 5) & (d["t1_mr_rk_nb"] <= 10) & (d["t1_ret20_pct_rk"] >= 0.85) & (d["t1_amt_yi"] >= 8.0) & base_core & op_m1_p25, "t1_mr_s4_nb"),
        ("B11_amt5", hyg & (d["t1_is_zt"] == 0) & (d["t1_fund_cnt_strict_pit"] >= 5) & (d["t1_mr_rk_nb"] <= 10) & (d["t1_ret20_pct_rk"] >= 0.80) & (d["t1_amt_yi"] >= 5.0) & base_core & op_m1_p25, "t1_mr_s4_nb"),
        ("B12_amt10", hyg & (d["t1_is_zt"] == 0) & (d["t1_fund_cnt_strict_pit"] >= 5) & (d["t1_mr_rk_nb"] <= 10) & (d["t1_ret20_pct_rk"] >= 0.80) & (d["t1_amt_yi"] >= 10.0) & base_core & op_m1_p25, "t1_mr_s4_nb"),
        ("B13_t2_ar_ge1", b0 & (d["t2_amt_ratio_20d"] >= 1.0), "t1_mr_s4_nb"),
        ("B14_mild_ar_11_25", b0 & (d["t1_amt_ratio_20d"] <= 2.5), "t1_mr_s4_nb"),
        ("B15_op_0_p3", hyg & (d["t1_is_zt"] == 0) & (d["t1_fund_cnt_strict_pit"] >= 5) & (d["t1_mr_rk_nb"] <= 10) & (d["t1_ret20_pct_rk"] >= 0.80) & (d["t1_amt_yi"] >= 8.0) & base_core & d["open_ret"].between(0.0, 0.03), "t1_mr_s4_nb"),
        ("B16_op_m15_p2", hyg & (d["t1_is_zt"] == 0) & (d["t1_fund_cnt_strict_pit"] >= 5) & (d["t1_mr_rk_nb"] <= 10) & (d["t1_ret20_pct_rk"] >= 0.80) & (d["t1_amt_yi"] >= 8.0) & base_core & d["open_ret"].between(-0.015, 0.02), "t1_mr_s4_nb"),
        ("B17_inc_t1zt", hyg & (d["t1_fund_cnt_strict_pit"] >= 5) & (d["t1_mr_rk_nb"] <= 10) & (d["t1_ret20_pct_rk"] >= 0.80) & (d["t1_amt_yi"] >= 8.0) & base_core & op_m1_p25, "t1_mr_s4_nb"),
        ("B18_allow_tox90", no_tox & (d["t1_is_zt"] == 0) & (d["t1_fund_cnt_strict_pit"] >= 5) & (d["t1_mr_rk_nb"] <= 10) & (d["t1_ret20_pct_rk"] >= 0.80) & (d["t1_amt_yi"] >= 8.0) & base_core & op_m1_p25, "t1_mr_s4_nb"),
        ("B19_with_A3A4", b0 & a34, "t1_mr_s4_nb"),
        ("B20_rank_amt", b0, "t1_amt_yi"),
    ]


def _check_ortho_l2(sub_b0: pd.DataFrame) -> dict:
    sys.path.insert(0, str(JW_DIR))
    import _jw_assembler as jwa, _jw_builders_t3 as jb3  # noqa: E402
    base = jwa.load_joint_base()
    c5 = {"G_A4_18", "L4_F05_sr", "L4_F08_yz20", "L2_rk_slope", "S34_pos20_50"}
    l2_all = pd.concat([jb3.build_20cm_joint(base, False, c5, set(), 0.0, 18.0), jb3.build_20cm_joint(base, True, c5, set(), 0.0, 18.0)], ignore_index=True)
    l2 = l2_all[l2_all["sid"] == "s_20cm_l2_inst"].copy()
    k_l2 = set(zip(l2["buy_date"].astype(str).str[:10], l2["code6"].astype(str).str.zfill(6)))
    k_b0 = set(zip(sub_b0["buy_date"].astype(str).str[:10], sub_b0["code6"].astype(str).str.zfill(6)))
    ov_n = len(k_l2 & k_b0)
    b0_d = _prep_df(sub_b0, "E1", "80").groupby("buy_date")["net_ret"].mean()
    l2_d = l2.groupby("buy_date")["net_ret"].mean()
    cal_u = sorted(set(b0_d.index) | set(l2_d.index))
    corr_zero = float(pd.Series([b0_d.get(x, 0.0) for x in cal_u]).corr(pd.Series([l2_d.get(x, 0.0) for x in cal_u])))
    both_d = sorted(set(b0_d.index) & set(l2_d.index))
    corr_both = float(b0_d.loc[both_d].corr(l2_d.loc[both_d])) if len(both_d) >= 3 else np.nan
    return {"l2_n": len(k_l2), "b0_n": len(k_b0), "overlap_n": ov_n, "jaccard%": round(ov_n / max(len(k_l2 | k_b0), 1) * 100, 2), "same_day_cnt": len(both_d), "corr_union_dates": round(corr_zero, 4), "corr_same_days": round(corr_both, 4) if np.isfinite(corr_both) else None}


def main() -> None:
    t0 = time.time()
    pkg = pickle.load(open(CACHE_DIR / "_enriched_pools.pkl", "rb"))
    cal, d = pkg["cal"], pkg["sup_b1"]
    c300, prev_m, _ = load_csi300()
    rows, paired_rows = [], []
    specs = _spec_masks(d)
    for name, mask, rk in specs:
        sub = d.loc[mask].copy()
        for ex in ("E1", "E3"):
            for fk in ("80", "120"):
                sp = eval_all_splits(_prep_df(sub, ex, fk), cal, c300, prev_m, rk)
                for sp_nm, met in sp.items():
                    rows.append({"variant": name, "exit": ex, "fee_bps": int(fk), "split": sp_nm, **met})
        if name in ("B00_BASE_f5_top10nb_rk80_amt8_op1025", "B02_top5_nb", "B06_fund_ge8", "B07_top50pm_ge1", "B14_mild_ar_11_25"):
            for ex in ("E1", "E2", "E2b", "E3", "E3b"):
                for fk in ("80", "120"):
                    sp = eval_all_splits(_prep_df(sub, ex, fk), cal, c300, prev_m, rk)
                    dl = paired_exit_delta(sub[f"E1_{fk}_r"].to_numpy(float), sub[f"{ex}_{fk}_r"].to_numpy(float)) if ex != "E1" else {"n": len(sub), "mean_bps": 0.0, "med_bps": 0.0, "imp%": 0.0, "hurt%": 0.0, "t_stat": 0.0}
                    for sp_nm, met in sp.items():
                        paired_rows.append({"variant": name, "exit": ex, "fee_bps": int(fk), "split": sp_nm, **{f"d_{k}": v for k, v in dl.items()}, **met})
    ortho = _check_ortho_l2(d.loc[specs[0][1]])
    (OUT_DIR / "track2_ortho_l2.json").write_text(json.dumps(ortho, indent=2), encoding="utf-8")
    pd.DataFrame(rows).to_csv(OUT_DIR / "track2_paofu_grid.csv", index=False)
    pd.DataFrame(paired_rows).to_csv(OUT_DIR / "track2_paofu_paired_exits.csv", index=False)
    print(f"[Track2 DONE in {time.time()-t0:.1f}s] ortho={ortho}")


if __name__ == "__main__":
    main()
