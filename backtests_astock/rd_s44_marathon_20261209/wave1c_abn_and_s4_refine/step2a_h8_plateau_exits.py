#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step2a_h8_plateau_exits.py — H8 Stress Tests 1-3: Parameter plateau, exits (incl 5m 13:45 & D2 open stop), amt cap & True-Yin."""
from __future__ import annotations

import os
import pickle
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

CUR = Path(__file__).resolve().parent
if str(CUR) not in sys.path:
    sys.path.insert(0, str(CUR))

import _wave1c_lib as wlib  # noqa: E402
import _hd_common as hdc  # noqa: E402

PERIODS_H8 = [
    ("P1_21_24", "2021-01-04", "2024-12-31"),
    ("P2_2025", "2025-01-01", "2025-12-31"),
    ("P3_26_01_09", "2026-01-01", "2026-09-30"),
    ("P4_26_1015", "2026-10-15", "2026-12-08"),
    ("IS_21_25", "2021-01-04", "2025-12-31"),
    ("OOS_2026", "2026-01-01", "2026-12-08"),
    ("ALL_21_26", "2021-01-04", "2026-12-08"),
]


def eval_plateau(df: pd.DataFrame) -> pd.DataFrame:
    """Stress Test 1: 4D parameter plateau on hd_candidates_enriched (strictly >=0 & <=15 covered!)."""
    p_base = (
        (df["t1_max_streak_20d"] >= 3)
        & (df["t1_amt_yi"] >= 8.0)
        & (~df["open_zt"].astype(bool))
        & (~df["t1_zdjk_active"].astype(bool))
        & (df["t1_reg_risk_10d"] > 0)
        & df["ret_zt_ride_93"].notna()
    )
    sub = df[p_base].copy()
    rows = []
    ds_opts = [("ds1_2", (1, 2)), ("ds1_3", (1, 3)), ("ds1_5", (1, 5))]
    rt_opts = [("RT30", 30.0), ("RT35", 35.0), ("RT40", 40.0)]
    op_opts = [("Op_m4_p2", (-0.04, 0.02)), ("Op_m3_p3", (-0.03, 0.03)), ("Op_m5_0", (-0.05, 0.0))]
    ab_opts = [("Abn_0_10", (0.0, 10.0)), ("Abn_0_12", (0.0, 12.0)), ("Abn_0_15", (0.0, 15.0))]

    for let_lbl, let_m in [("NoLet", sub["t1_reg_letter_10d"] == 0), ("AllLet", pd.Series(True, index=sub.index))]:
        for ds_lbl, (dlo, dhi) in ds_opts:
            for rt_lbl, rt_min in rt_opts:
                for op_lbl, (olo, ohi) in op_opts:
                    for ab_lbl, (alo, ahi) in ab_opts:
                        if let_lbl == "AllLet" and not (ab_lbl == "Abn_0_12" and ds_lbl in ("ds1_2", "ds1_3") and rt_lbl in ("RT30", "RT35")):
                            continue
                        m = (
                            let_m
                            & sub["t1_days_since_last_zt"].between(dlo, dhi)
                            & (sub["t1_real_turn_pct"] > rt_min)
                            & sub["open_ret"].between(olo, ohi)
                            & (sub["t1_min_abn_space"] > alo) & (sub["t1_min_abn_space"] <= ahi)
                        )
                        tag = f"{let_lbl}|{ds_lbl}|{rt_lbl}|{op_lbl}|{ab_lbl}"
                        for pn, plo, phi in PERIODS_H8:
                            pm = (sub["buy_d"] >= plo) & (sub["buy_d"] <= phi)
                            st = hdc.eval_slice(sub[m & pm], "ret_zt_ride_93", "hs_zt_ride_93", tag, pn)
                            st.update({"letter": let_lbl, "ds": ds_lbl, "rt": rt_lbl, "open": op_lbl, "abn": ab_lbl})
                            rows.append(st)
    return pd.DataFrame(rows)


def sim_custom_exit_one(
    dc: dict[str, Any], b0: int, mode: str, sh_map: dict, sz_map: dict, hs_map: dict, bars_map: dict
) -> tuple[float, float, str, bool]:
    """Return (gross_ret, hs300_ret, exit_date, used_5m)."""
    n = len(dc["dates"])
    if b0 + 1 >= n:
        return np.nan, 0.0, dc["dates"][b0], False
    buy_adj = float(dc["ao"][b0])
    c6 = dc["code6"]
    lim = 0.195 if c6.startswith(("30", "68")) else 0.095

    def _defer_dt(start_k: int) -> tuple[int, float]:
        k = min(start_k, n - 1)
        if not bool(dc["is_dt"][k]) or k >= n - 1:
            return k, float(dc["close"][k])
        kd = k + 1
        while kd < n - 1 and bool(dc["is_yizi_dt"][kd]):
            kd += 1
        return kd, float(dc["open"][kd])

    def _bar_1345(k: int, pl: float = 99999.0) -> tuple[str, float]:
        dt_k = dc["dates"][k]
        bl = bars_map.get((c6, dt_k))
        if not bl:
            return "NONE", np.nan
        pre = [x for x in bl if x[0] <= 1345]
        if not pre:
            return "NONE", np.nan
        dt_px = float(dc["dt_px"][k])
        ok_p = float(dc["open"][k])
        if max(x[2] for x in pre) >= pl and max(x[2] for x in pre) > dt_px + 0.005:
            return "HIT93", max(ok_p, pl)
        px_1345 = float(pre[-1][1])
        pre_c = float(dc["close"][k - 1]) if k > 0 else ok_p
        zt_px = round(pre_c * (1.0 + (0.20 if c6.startswith(("30", "68")) else 0.10)), 2)
        if (px_1345 < zt_px - 0.005) and (px_1345 > dt_px + 0.005):
            return "SELL1345", px_1345
        return "HOLD", np.nan

    used_5m = False
    if mode == "D1_close":
        ex_k, ex_px = _defer_dt(b0)
    elif mode == "D1_1345_NoZT":
        st_b, p5 = _bar_1345(b0)
        if st_b == "SELL1345":
            ex_k, ex_px, used_5m = b0, p5, True
        elif bool(dc["is_zt"][b0]):
            ex = hdc.sim_causal_exit(dc, b0, "zt_ride_93", 0.0, sh_map, sz_map, None)
            bd_s, ed_s = dc["dates"][max(0, b0 - 1)], ex["exit_date"]
            hs_r = (hs_map.get(ed_s, 0.0) / hs_map.get(bd_s, 1.0) - 1.0) if (ed_s in hs_map and bd_s in hs_map) else 0.0
            return float(ex["net_ret"]), float(hs_r), ed_s, False
        else:
            ex_k, ex_px = _defer_dt(b0)
    elif mode.startswith("D2_OpenStop_"):
        thr = -float(mode.split("_")[-1]) / 100.0
        op2, dtk2, pc1 = float(dc["open"][b0 + 1]), float(dc["dt_px"][b0 + 1]), float(dc["close"][b0])
        if (not bool(dc["is_yizi_dt"][b0 + 1])) and op2 > dtk2 + 0.005 and pc1 > 0 and (op2 / pc1 - 1.0) <= thr:
            ex_k, ex_px = b0 + 1, op2
        else:
            ex = hdc.sim_causal_exit(dc, b0, "zt_ride_93", 0.0, sh_map, sz_map, None)
            bd_s, ed_s = dc["dates"][max(0, b0 - 1)], ex["exit_date"]
            hs_r = (hs_map.get(ed_s, 0.0) / hs_map.get(bd_s, 1.0) - 1.0) if (ed_s in hs_map and bd_s in hs_map) else 0.0
            return float(ex["net_ret"]), float(hs_r), ed_s, False
    elif mode == "D2_1345_NoZT":
        if not bool(dc["is_zt"][b0]):
            st_b, p5 = _bar_1345(b0 + 1, 99999.0)
            if st_b == "SELL1345":
                ex_k, ex_px, used_5m = b0 + 1, p5, True
            else:
                ex_k, ex_px = _defer_dt(b0 + 1)
        else:
            k = b0 + 1
            while k < n - 1 and (k - b0) <= 8:
                pl = hdc.double_dev_px_93(c6, dc, k, sh_map, sz_map)
                ok_p, hk_p, dtk = float(dc["open"][k]), float(dc["high"][k]), float(dc["dt_px"][k])
                if ok_p >= pl and ok_p > dtk + 0.005:
                    ex_k, ex_px = k, ok_p; break
                st_b, p5 = _bar_1345(k, pl)
                if st_b in ("HIT93", "SELL1345"):
                    ex_k, ex_px, used_5m = k, p5, True; break
                if hk_p >= pl and hk_p > dtk + 0.005:
                    ex_k, ex_px = k, max(ok_p, pl); break
                if bool(dc["is_zt"][k]):
                    k += 1; continue
                ex_k, ex_px = _defer_dt(k); break
            else:
                ex_k, ex_px = _defer_dt(min(n - 1, k))
    else:
        ex = hdc.sim_causal_exit(dc, b0, mode, 0.0, sh_map, sz_map, None)
        bd_s, ed_s = dc["dates"][max(0, b0 - 1)], ex["exit_date"]
        hs_r = (hs_map.get(ed_s, 0.0) / hs_map.get(bd_s, 1.0) - 1.0) if (ed_s in hs_map and bd_s in hs_map) else 0.0
        return float(ex["net_ret"]), float(hs_r), ed_s, False

    ex_adj = ex_px * float(dc["adjf"][ex_k])
    g_ret = ex_adj / buy_adj - 1.0
    bd_s, ed_s = dc["dates"][max(0, b0 - 1)], dc["dates"][ex_k]
    hs_r = (hs_map.get(ed_s, 0.0) / hs_map.get(bd_s, 1.0) - 1.0) if (ed_s in hs_map and bd_s in hs_map) else 0.0
    return float(g_ret), float(hs_r), ed_s, used_5m


def eval_exits_and_tiebreak(df_abn: pd.DataFrame, px_bundle: dict, bars_map: dict, hs_map: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    px_dict, sh_map, sz_map = px_bundle["px_dict"], px_bundle["sh_map"], px_bundle["sz_map"]
    m_s4_nolet = (df_abn["t1_min_abn_space"] > 0) & df_abn["t1_days_since_last_zt"].between(1, 2) & (df_abn["t1_real_turn_pct"] > 35.0) & df_abn["open_ret"].between(-0.03, 0.03)
    m_s4_pure = m_s4_nolet & (df_abn["t1_reg_letter_10d"] == 0)
    m_wide = (df_abn["t1_min_abn_space"] > 0) & (df_abn["t1_reg_letter_10d"] == 0) & df_abn["t1_days_since_last_zt"].between(1, 3) & (df_abn["t1_real_turn_pct"] > 30.0) & df_abn["open_ret"].between(-0.04, 0.03)

    exit_modes = ["D1_close", "d2_defer", "zt_ride", "zt_ride_93", "D2_OpenStop_2", "D2_OpenStop_3", "D2_OpenStop_4", "D2_OpenStop_5", "D2_1345_NoZT", "D1_1345_NoZT"]
    ex_rows = []
    for p_nm, p_mask in [("S4_Pure(n42)", m_s4_pure), ("S4_NoLetFilter(n46)", m_s4_nolet), ("S4_Wide(ds13_RT30_Op43)", m_wide), ("Abn12_Base(n110)", pd.Series(True, index=df_abn.index))]:
        sub = df_abn[p_mask].copy()
        for em in exit_modes:
            rets, hs_rets, u5_cnt = [], [], 0
            for r in sub.itertuples(index=False):
                dc = px_dict.get(r.code6)
                b0 = dc["d2i"].get(str(r.buy_d)[:10], -1) if dc else -1
                if dc is None or b0 < 0:
                    rets.append(np.nan); hs_rets.append(0.0)
                else:
                    gr, hr, _, u5 = sim_custom_exit_one(dc, b0, em, sh_map, sz_map, hs_map, bars_map)
                    rets.append(gr); hs_rets.append(hr); u5_cnt += int(u5)
            sub["_r"], sub["_h"] = rets, hs_rets
            for pn, plo, phi in PERIODS_H8:
                pm = (sub["buy_d"] >= plo) & (sub["buy_d"] <= phi)
                st = hdc.eval_slice(sub[pm], "_r", "_h", f"{p_nm}|{em}", pn)
                st.update({"pool": p_nm, "exit_mode": em, "used_5m_cnt": u5_cnt})
                ex_rows.append(st)

    # Stress Test 3: Amt Cap, True-Yin, & Tie-Break Ranking on multi-cand pools
    tb_rows = []
    for p_nm, p_mask in [("S4_Pure(n42)", m_s4_pure), ("S4_Wide", m_wide), ("Abn12_Base(n110)", pd.Series(True, index=df_abn.index))]:
        sub = df_abn[p_mask].copy()
        sub["tie_trueyin_amt"] = np.where(sub["t1_ret"] < 0, 1000.0, 0.0) + sub["t1_amt_yi"]
        sub["tie_neg_abn"] = -sub["t1_min_abn_space"]
        sub["tie_rturn"] = sub["t1_real_turn_pct"]
        sub["tie_trueyin_rturn"] = np.where(sub["t1_ret"] < 0, 1000.0, 0.0) + sub["t1_real_turn_pct"]
        for f_lbl, fm, rcol in [
            ("0_NoCap_RankAmt", pd.Series(True, index=sub.index), "t1_amt_yi"),
            ("1_Amt<25_RankAmt", sub["t1_amt_yi"] < 25.0, "t1_amt_yi"),
            ("2_Amt<30_RankAmt", sub["t1_amt_yi"] < 30.0, "t1_amt_yi"),
            ("3_TrueYinOnly", sub["t1_ret"] < 0, "t1_amt_yi"),
            ("4_Rank_TrueYin+Amt", pd.Series(True, index=sub.index), "tie_trueyin_amt"),
            ("5_Rank_NegAbnSpace", pd.Series(True, index=sub.index), "tie_neg_abn"),
            ("6_Rank_RealTurn", pd.Series(True, index=sub.index), "tie_rturn"),
            ("7_Rank_TrueYin+RTurn", pd.Series(True, index=sub.index), "tie_trueyin_rturn"),
        ]:
            for pn, plo, phi in [("IS_21_25", "2021-01-04", "2025-12-31"), ("OOS_2026", "2026-01-01", "2026-12-08"), ("ALL_21_26", "2021-01-04", "2026-12-08")]:
                pm = (sub["buy_d"] >= plo) & (sub["buy_d"] <= phi)
                st = hdc.eval_slice(sub[fm & pm], "ret_zt_ride_93", "hs_zt_ride_93", f"{p_nm}|{f_lbl}", pn, rank_col=rcol)
                st.update({"pool": p_nm, "rule": f_lbl, "rank_col": rcol})
                tb_rows.append(st)
    return pd.DataFrame(ex_rows), pd.DataFrame(tb_rows)


def main() -> None:
    t0 = time.time()
    df_all = pd.read_parquet(wlib.HD_DIR / "_cache/hd_candidates_enriched.parquet")
    df_abn = pd.read_parquet(wlib.HD_DIR / "_cache/p1_abn12_trades_full.parquet")
    px_bundle = pickle.load(open(wlib.HD_DIR / "_cache/hd_px_dict.pkl", "rb"))
    hs_map, _, _ = hdc.load_hs300_nav()
    b5 = pd.read_parquet(wlib.CACHE_DIR / "abn12_5m_bars.parquet")
    bars_map: dict[tuple[str, str], list[tuple[int, float, float]]] = {}
    for r in b5.itertuples(index=False):
        bars_map.setdefault((str(r.c6).zfill(6), str(r.dt)[:10]), []).append((int(r.hhmm_int), float(r.close), float(r.high)))

    plat = eval_plateau(df_all)
    plat.to_csv(wlib.OUT_DIR / "h8_plateau_4d.csv", index=False)
    ex_df, tb_df = eval_exits_and_tiebreak(df_abn, px_bundle, bars_map, hs_map)
    ex_df.to_csv(wlib.OUT_DIR / "h8_exit_comparison.csv", index=False)
    tb_df.to_csv(wlib.OUT_DIR / "h8_amt_trueyin_tiebreak.csv", index=False)
    print(f"[step2a DONE in {time.time()-t0:.1f}s] plat={len(plat)}, exits={len(ex_df)}, tb={len(tb_df)}")


if __name__ == "__main__":
    main()
