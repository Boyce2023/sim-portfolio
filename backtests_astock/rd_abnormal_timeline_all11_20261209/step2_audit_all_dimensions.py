#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Step 2: Full 3-dimensional audit (All 11 strategies + 5-period timeline on strategies & mother pools + Cat E reg pool)."""
from __future__ import annotations
import os, sys
from pathlib import Path
import numpy as np
import pandas as pd

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

OUT_DIR = Path(__file__).resolve().parent

PERIODS = [
    ("P1_21_22", "2021-01-04", "2022-12-31"),
    ("P2_23_2409", "2023-01-01", "2024-09-23"),
    ("P3_2409_25", "2024-09-24", "2025-12-31"),
    ("P4_2601_2609", "2026-01-01", "2026-09-30"),
    ("P5_2610_12", "2026-10-15", "2026-12-08"),
]


def calc_stats(df: pd.DataFrame, rcol: str = "ret_80", ccol: str = "c300_ret") -> dict:
    sub = df[df[rcol].notna()]
    n = len(sub)
    if n == 0:
        return {"n": 0, "n_days": 0, "wr": np.nan, "avg": np.nan, "ew_avg": np.nan,
                "ew_ex300": np.nan, "payoff": np.nan, "big_loss": np.nan, "med": np.nan}
    r = sub[rcol].to_numpy(float)
    wins = r[r > 0]
    losses = r[r < 0]
    payoff = float(wins.mean() / abs(losses.mean())) if (len(wins) and len(losses)) else (99.0 if len(wins) else 0.0)
    g_r = sub.groupby("buy_date")[rcol].mean()
    ew_avg = float(g_r.mean() * 100.0)
    if ccol in sub.columns:
        g_c = sub.groupby("buy_date")[ccol].mean()
        ew_ex = float((g_r - g_c).mean() * 100.0)
    else:
        ew_ex = np.nan
    return {
        "n": int(n),
        "n_days": int(len(g_r)),
        "wr": round(float((r > 0).mean() * 100.0), 1),
        "avg": round(float(r.mean() * 100.0), 2),
        "ew_avg": round(ew_avg, 2),
        "ew_ex300": round(ew_ex, 2) if np.isfinite(ew_ex) else np.nan,
        "payoff": round(payoff, 2),
        "big_loss": round(float((r < -0.07).mean() * 100.0), 1),
        "med": round(float(np.median(r) * 100.0), 2),
    }


def add_abn_buckets(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    d["B_sp10_bin"] = np.select(
        [d["space_10d100_t1"] <= 0.0, d["space_10d100_t1"] <= 10.0, d["space_10d100_t1"] <= 20.0],
        ["B0_<=0%(已触发)", "B1_0~10%(1板触发)", "B2_10~20%(2板触发)"],
        default="B3_>20%(安全)",
    )
    d["B_near20"] = d["space_10d100_t1"] <= 20.0
    d["B_near10"] = d["space_10d100_t1"] <= 10.0
    d["C_sp30_bin"] = np.select(
        [d["space_30d200_t1"] <= 0.0, d["space_30d200_t1"] <= 15.0],
        ["C0_<=0%(已触发)", "C1_0~15%(临界)"],
        default="C2_>15%(安全)",
    )
    d["C_near15"] = d["space_30d200_t1"] <= 15.0
    d["A_ord_bin"] = np.select(
        [d["ord_cnt_10d"] == 0, d["ord_cnt_10d"] == 1],
        ["A0_0次", "A1_1次"],
        default="A2_>=2次连异动",
    )
    d["A_ord_ge2"] = d["ord_cnt_10d"] >= 2
    d["A_ord_ge4"] = d["ord_cnt_10d"] >= 4
    d["E_risk"] = d["reg_risk_10d"] > 0
    d["E_letter"] = d["reg_letter_10d"] > 0
    d["E_halt"] = d["halt_10d"] > 0
    d["E_any_reg"] = d["E_risk"] | d["E_letter"] | d["E_halt"] | d["zdjk_active"]
    return d


def eval_binary_slices(df: pd.DataFrame, specs: list[tuple[str, str]], rcol: str, ccol: str,
                       group_name: str, extra: dict | None = None) -> list[dict]:
    rows = []
    for fname, col in specs:
        m = df[col].astype(bool)
        for val_lbl, sub in [("TRUE", df[m]), ("FALSE", df[~m])]:
            st = calc_stats(sub, rcol, ccol)
            rows.append({"group": group_name, "factor": fname, "bucket": val_lbl, **(extra or {}), **st})
    return rows


def eval_cat_slices(df: pd.DataFrame, cat_specs: list[tuple[str, str]], rcol: str, ccol: str,
                    group_name: str, extra: dict | None = None) -> list[dict]:
    rows = []
    for fname, col in cat_specs:
        for bkt, sub in df.groupby(col, sort=True):
            st = calc_stats(sub, rcol, ccol)
            rows.append({"group": group_name, "factor": fname, "bucket": str(bkt), **(extra or {}), **st})
    return rows


def run_dim1_all11(u11: pd.DataFrame) -> None:
    up = add_abn_buckets(u11[u11["is_pass"]].copy())
    bin_specs = [
        ("A_当日触普通异动", "ord_trig_today"),
        ("A_10日普通异动>=2次", "A_ord_ge2"),
        ("B_10日100%已触发(<=0%)", "trig_10d100_today"),
        ("B_临近10日100%(<=10%)", "B_near10"),
        ("B_临近10日100%(<=20%)", "B_near20"),
        ("C_临近30日200%(<=15%)", "C_near15"),
        ("D_近10日曾触严重异动", "sev_10d"),
        ("D_近30日曾触严重异动", "sev_30d"),
        ("D_此前10日已触发过严重异动(不含当日)", "sev_prior_10d"),
        ("E_近10日交易风险提示", "E_risk"),
        ("E_近10日监管/关注函", "E_letter"),
        ("E_任一监管动作", "E_any_reg"),
    ]
    cat_specs = [("A_10日普通异动次数", "A_ord_bin"), ("B_10日100%空间分级", "B_sp10_bin"), ("C_30日200%空间分级", "C_sp30_bin")]
    rows = []
    strats = ["s_1to2", "s_2to3", "s_3to4", "s_4to5", "s_high", "s_5ban",
              "s_20cm_l1_lowopen", "s_20cm_l2_inst", "s_20cm_l4_v11", "s_duli_20cm", "s_fangong"]
    groups = [(s, up[up["strategy"] == s]) for s in strats]
    groups.append(("GRP_10cm6策略", up[up["strategy"].isin(["s_1to2", "s_2to3", "s_3to4", "s_4to5", "s_high", "s_5ban"])]))
    groups.append(("GRP_20cm4策略", up[up["strategy"].isin(["s_20cm_l1_lowopen", "s_20cm_l2_inst", "s_20cm_l4_v11", "s_duli_20cm"])]))
    groups.append(("GRP_10进攻策略(不含反攻)", up[up["strategy"] != "s_fangong"]))
    # Also s_fangong Top-3 per wave (by base_score)
    fg_top3 = up[up["strategy"] == "s_fangong"].sort_values(["buy_date", "base_score", "tie_val"], ascending=[True, False, False]).groupby("buy_date").head(3)
    groups.append(("s_fangong_top3篮子", fg_top3))

    for gname, sub in groups:
        base_st = calc_stats(sub, "ret_80", "c300_ret")
        rows.append({"group": gname, "factor": "BASE_ALL", "bucket": "ALL", **base_st})
        rows.extend(eval_binary_slices(sub, bin_specs, "ret_80", "c300_ret", gname))
        rows.extend(eval_cat_slices(sub, cat_specs, "ret_80", "c300_ret", gname))

    out = pd.DataFrame(rows)
    out.to_csv(OUT_DIR / "dim1_all11_strategies_abn.csv", index=False)
    print(f"[Dim1] Saved dim1_all11_strategies_abn.csv ({len(out)} rows)")


def run_dim2_timeline(u11: pd.DataFrame, mp: pd.DataFrame, rp: pd.DataFrame) -> None:
    up = add_abn_buckets(u11[u11["is_pass"]].copy())
    mp = add_abn_buckets(mp)
    bin_specs = [
        ("A_当日触普通异动", "ord_trig_today"),
        ("A_10日普通异动>=2次", "A_ord_ge2"),
        ("A_10日4次同向异动", "A_ord_ge4"),
        ("B_10日100%已触发(<=0%)", "trig_10d100_today"),
        ("B_临近10日100%(<=10%)", "B_near10"),
        ("B_临近10日100%(<=20%)", "B_near20"),
        ("C_100%_vs_30日200%已触发(<=0%)", "trig_30d200_today"),
        ("C_临近30日200%(<=15%)", "C_near15"),
        ("D_近10日曾触严重异动", "sev_10d"),
        ("D_近30日曾触严重异动", "sev_30d"),
        ("D_此前10日已触发(不含当日)", "sev_prior_10d"),
        ("E_近10日交易风险提示", "E_risk"),
        ("E_近10日监管/关注函", "E_letter"),
    ]
    cat_specs = [("A_10日普通异动次数", "A_ord_bin"), ("B_10日100%空间分级", "B_sp10_bin"), ("C_30日200%空间分级", "C_sp30_bin")]

    rows = []
    # 1. Strategy groups across 5 periods (ret_80)
    strat_pools = [
        ("STRAT_10cm6", up[up["strategy"].isin(["s_1to2", "s_2to3", "s_3to4", "s_4to5", "s_high", "s_5ban"])], "ret_80", "c300_ret"),
        ("STRAT_20cm4", up[up["strategy"].isin(["s_20cm_l1_lowopen", "s_20cm_l2_inst", "s_20cm_l4_v11", "s_duli_20cm"])], "ret_80", "c300_ret"),
        ("STRAT_10进攻(不含反攻)", up[up["strategy"] != "s_fangong"], "ret_80", "c300_ret"),
    ]
    # 2. Full-market Mother Pools across 5 periods (both ret_2d_80 and ret_4d_80!)
    m10 = mp[mp["pool_10cm_2b"]].copy()
    m10_4b = m10[m10["sig_streak"] >= 4].copy()
    m20z = mp[mp["pool_20cm_zt"]].copy()
    m20h = mp[mp["pool_20cm_hot"]].copy()
    mother_pools = [
        ("POOL_10cm_2b+(2d)", m10, "ret_2d_80", "c300_2d"),
        ("POOL_10cm_2b+(4d)", m10, "ret_4d_80", "c300_4d"),
        ("POOL_10cm_4b+(2d)", m10_4b, "ret_2d_80", "c300_2d"),
        ("POOL_10cm_SH10_2b+(2d)", m10[m10["board_type"] == "SH10"], "ret_2d_80", "c300_2d"),
        ("POOL_10cm_SZ10_2b+(2d)", m10[m10["board_type"] == "SZ10"], "ret_2d_80", "c300_2d"),
        ("POOL_20cm_zt(2d)", m20z, "ret_2d_80", "c300_2d"),
        ("POOL_20cm_hot(2d)", m20h, "ret_2d_80", "c300_2d"),
        ("POOL_20cm_hot(4d)", m20h, "ret_4d_80", "c300_4d"),
    ]

    for gname, df_g, rc, cc in strat_pools + mother_pools:
        for p_name, p_lo, p_hi in PERIODS + [("ALL_21_26", "2021-01-04", "2026-12-08")]:
            sub = df_g[(df_g["sig_date"] >= p_lo) & (df_g["sig_date"] <= p_hi)]
            if sub.empty:
                continue
            extra = {"period": p_name}
            st = calc_stats(sub, rc, cc)
            rows.append({"group": gname, "factor": "BASE_ALL", "bucket": "ALL", **extra, **st})
            rows.extend(eval_binary_slices(sub, bin_specs, rc, cc, gname, extra))
            rows.extend(eval_cat_slices(sub, cat_specs, rc, cc, gname, extra))

    out = pd.DataFrame(rows)
    out.to_csv(OUT_DIR / "dim2_timeline_periods.csv", index=False)
    print(f"[Dim2] Saved dim2_timeline_periods.csv ({len(out)} rows)")

    # 3. Dedicated Category E Hard Regulatory Actions Audit (on reg_event_and_hot_pool.parquet)
    rp["E_risk"] = rp["reg_risk_10d"] > 0
    rp["E_letter"] = rp["reg_letter_10d"] > 0
    rp["E_halt"] = rp["halt_10d"] > 0
    rp["E_zdjk"] = rp["zdjk_active"].astype(bool)
    reg_rows = []
    # (A) All ZT stocks (both 10cm and 20cm) and All High-Mom (ret_10d >= 30%) across 5 periods
    rp_zt = rp[rp["sig_zt"]].copy()
    rp_hot = rp[rp["ret_10d"] >= 0.30].copy()
    for p_name, p_lo, p_hi in PERIODS + [("ALL_21_26", "2021-01-04", "2026-12-08")]:
        for pname_sub, df_sub in [("ALL_ZT_2d", rp_zt), ("HOT_ret10>=30%_2d", rp_hot)]:
            sub = df_sub[(df_sub["sig_date"] >= p_lo) & (df_sub["sig_date"] <= p_hi)]
            if sub.empty:
                continue
            for col in ["E_risk", "E_letter", "E_halt"]:
                for lbl, ss in [("TRUE", sub[sub[col]]), ("FALSE", sub[~sub[col]])]:
                    reg_rows.append({"universe": pname_sub, "period": p_name, "action": col, "flag": lbl, **calc_stats(ss, "ret_2d_80", "c300_2d")})
                    reg_rows.append({"universe": pname_sub.replace("_2d", "_4d"), "period": p_name, "action": col, "flag": lbl, **calc_stats(ss, "ret_4d_80", "c300_4d")})

    # (B) ALL events unconditionally (including streak==0 stocks) vs matched same-period control (ret_10d >= 30% clean)
    for p_name, p_lo, p_hi in PERIODS + [("ALL_21_26", "2021-01-04", "2026-12-08")]:
        sub_p = rp[(rp["sig_date"] >= p_lo) & (rp["sig_date"] <= p_hi)]
        ctrl = sub_p[(sub_p["ret_10d"] >= 0.30) & (~sub_p["E_risk"]) & (~sub_p["E_letter"]) & (~sub_p["E_halt"]) & (~sub_p["E_zdjk"])]
        reg_rows.append({"universe": "ALL_REG_EVENTS_2d", "period": p_name, "action": "CTRL_hot_clean", "flag": "BASE", **calc_stats(ctrl, "ret_2d_80", "c300_2d")})
        reg_rows.append({"universe": "ALL_REG_EVENTS_4d", "period": p_name, "action": "CTRL_hot_clean", "flag": "BASE", **calc_stats(ctrl, "ret_4d_80", "c300_4d")})
        for col in ["E_risk", "E_letter", "E_halt"]:
            ev = sub_p[sub_p[col]]
            reg_rows.append({"universe": "ALL_REG_EVENTS_2d", "period": p_name, "action": col, "flag": "ALL_EV", **calc_stats(ev, "ret_2d_80", "c300_2d")})
            reg_rows.append({"universe": "ALL_REG_EVENTS_4d", "period": p_name, "action": col, "flag": "ALL_EV", **calc_stats(ev, "ret_4d_80", "c300_4d")})
        # Also SH10 vs SZ10 vs 20cm breakdown for risk & letter
        for bt in ["SH10", "SZ10", "20cm"]:
            ev_r = sub_p[sub_p["E_risk"] & (sub_p["board_type"] == bt)]
            ct_b = ctrl[ctrl["board_type"] == bt]
            reg_rows.append({"universe": f"BOARD_{bt}_2d", "period": p_name, "action": "E_risk", "flag": "ALL_EV", **calc_stats(ev_r, "ret_2d_80", "c300_2d")})
            reg_rows.append({"universe": f"BOARD_{bt}_2d", "period": p_name, "action": "CTRL_hot_clean", "flag": "BASE", **calc_stats(ct_b, "ret_2d_80", "c300_2d")})

    # (C) ZDJK strictly >= 2026-10-19
    zd_win = rp[rp["zdjk_valid"]].copy()
    zd_t = zd_win[zd_win["E_zdjk"]]
    zd_c_hot = zd_win[(~zd_win["E_zdjk"]) & (zd_win["ret_10d"] >= 0.30)]
    zd_c_zt = zd_win[(~zd_win["E_zdjk"]) & zd_win["sig_zt"]]
    for lbl, ss in [("ZDJK_ALL", zd_t), ("ZDJK_SH10", zd_t[zd_t["board_type"] == "SH10"]),
                    ("ZDJK_SZ10", zd_t[zd_t["board_type"] == "SZ10"]), ("ZDJK_20cm", zd_t[zd_t["board_type"] == "20cm"]),
                    ("CTRL_HOT_1019+", zd_c_hot), ("CTRL_ZT_1019+", zd_c_zt)]:
        reg_rows.append({"universe": "ZDJK_WINDOW_2d", "period": "2026-10-19~12-03", "action": lbl, "flag": "ZDJK_AUDIT", **calc_stats(ss, "ret_2d_80", "c300_2d")})
        reg_rows.append({"universe": "ZDJK_WINDOW_4d", "period": "2026-10-19~12-03", "action": lbl, "flag": "ZDJK_AUDIT", **calc_stats(ss, "ret_4d_80", "c300_4d")})

    out_reg = pd.DataFrame(reg_rows)
    out_reg.to_csv(OUT_DIR / "dim2_catE_regulatory_audit.csv", index=False)
    print(f"[Dim2-CatE] Saved dim2_catE_regulatory_audit.csv ({len(out_reg)} rows)")


def main() -> None:
    u11 = pd.read_parquet(OUT_DIR / "unified_all11_with_abn.parquet")
    mp = pd.read_parquet(OUT_DIR / "mother_pools_with_abn.parquet")
    rp = pd.read_parquet(OUT_DIR / "reg_event_and_hot_pool.parquet")
    run_dim1_all11(u11)
    run_dim2_timeline(u11, mp, rp)


if __name__ == "__main__":
    main()
