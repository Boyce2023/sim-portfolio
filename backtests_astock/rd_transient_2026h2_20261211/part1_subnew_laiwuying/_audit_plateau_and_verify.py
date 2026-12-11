#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_audit_plateau_and_verify.py — Parameter plateaus, raw 0.0 error audit, regime attribution & S4.5 overlap."""
from __future__ import annotations

import json
import pickle
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

CUR = Path(__file__).resolve().parent
if str(CUR) not in sys.path:
    sys.path.insert(0, str(CUR))

import _lwy_helper as lh  # noqa: E402
import _subnew_data_and_exits as sd  # noqa: E402
import _transient_eval_lib as te  # noqa: E402

SIM = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio")


def run_a2_plateau(sub_df: pd.DataFrame, daily_idx: dict, bars_map: dict, cal: list[str], hs300: dict) -> pd.DataFrame:
    df26 = sub_df[(sub_df["date"] >= "2026-07-01") & (sub_df["mkt"] == "20cm") & sub_df["has_5m"]].copy()
    states = {(str(r.date), str(r.code6)): sd.compute_5m_state(bars_map[(str(r.date), str(r.code6))]) for r in df26.itertuples(index=False)}
    configs = [
        ("BASE_1030_1115_v15_d6_30_dd15_r85", 1030, 1115, 1.5, 6, 30, -0.15, 0.85, "N1C"),
        ("T_1015_1115", 1015, 1115, 1.5, 6, 30, -0.15, 0.85, "N1C"),
        ("T_1030_1130", 1030, 1130, 1.5, 6, 30, -0.15, 0.85, "N1C"),
        ("T_1000_1125", 1000, 1125, 1.5, 6, 30, -0.15, 0.85, "N1C"),
        ("VOL_1.0x", 1030, 1115, 1.0, 6, 30, -0.15, 0.85, "N1C"),
        ("VOL_1.2x", 1030, 1115, 1.2, 6, 30, -0.15, 0.85, "N1C"),
        ("VOL_2.0x", 1030, 1115, 2.0, 6, 30, -0.15, 0.85, "N1C"),
        ("DD_le10", 1030, 1115, 1.5, 6, 30, -0.10, 0.85, "N1C"),
        ("DD_le20", 1030, 1115, 1.5, 6, 30, -0.20, 0.85, "N1C"),
        ("SHR_r70", 1030, 1115, 1.5, 6, 30, -0.15, 0.70, "N1C"),
        ("SHR_r100", 1030, 1115, 1.5, 6, 30, -0.15, 1.00, "N1C"),
        ("DAYS_6_20", 1030, 1115, 1.5, 6, 20, -0.15, 0.85, "N1C"),
        ("DAYS_6_45", 1030, 1115, 1.5, 6, 45, -0.15, 0.85, "N1C"),
        ("DAYS_6_60", 1030, 1115, 1.5, 6, 60, -0.15, 0.85, "N1C"),
        ("EXIT_N1_1030", 1030, 1115, 1.5, 6, 30, -0.15, 0.85, "N1_1030"),
        ("EXIT_N1O", 1030, 1115, 1.5, 6, 30, -0.15, 0.85, "N1O"),
    ]
    rows = []
    for tag, t_lo, t_hi, vmult, d_lo, d_hi, dd_c, r20_c, ex_m in configs:
        pool = df26[df26["listed_days"].between(d_lo, d_hi) & (df26["t1_amt"] >= 5.0) & (df26["t1_dd20"] <= dd_c) & (df26["t1_amt_r20"] <= r20_c)]
        hi_bar = 5 if t_lo <= 1015 else 11
        def _cfn(st, t, pc, t_lo=t_lo, t_hi=t_hi, vmult=vmult, hi_bar=hi_bar):
            h = st["hhmm"][t]
            ref_hi = float(np.max(st["high"][:hi_bar]))
            return (t_lo <= h <= t_hi) and st["prev4_vol"][t] > 0 and st["close"][t] > ref_hi and st["close"][t] > st["cum_vwap"][t] and st["vol"][t] >= vmult * st["prev4_vol"][t]
        c_rows = []
        for r in pool.itertuples(index=False):
            dt_s, c6_s = str(r.date), str(r.code6)
            st, dc = states[(dt_s, c6_s)], daily_idx[c6_s]
            b0 = dc["d2i"][dt_s]
            res = sd.scan_first_signal(st, float(dc["pre_close"][b0]), float(dc["zt_px"][b0]), True, _cfn)
            if res["status"] != "FILLED":
                continue
            sr_d = sd.settle_subnew_exits(dc, c6_s, dt_s, float(res["fill_px"]), [ex_m], bars_map).get(ex_m)
            if sr_d:
                c_rows.append({"buy_date": dt_s, "buy_hhmm": res["buy_hhmm"], "exit_date": sr_d["exit_date"], "exit_hhmm": sr_d["exit_hhmm"], "code6": c6_s, "fill_px": res["fill_px"], "gross_ret": sr_d["gross_ret"], "tie_amt": float(r.t1_amt), "tie_score": float(r.t1_amt)})
        ev = te.eval_transient_fast_h2(pd.DataFrame(c_rows), cal, hs300, daily_idx, is_ret_map=False)
        rows.append({"tag": tag, "h2_n": ev["h2"]["s1_n"], "h2_wr%": ev["h2"]["s1_wr%"], "h2_80x": ev["h2"]["s1_nav80x"], "h2_120x": ev["h2"]["s1_nav120x"], "h2_st1": ev["h2"]["stripTop1_tr_80x"], "s09_80x": ev["s09"]["s1_nav80x"], "s10_80x": ev["s10"]["s1_nav80x"], "r2m_avg": ev["r2m"]["s1_avg80%"], "r1m_avg": ev["r1m"]["s1_avg80%"]})
    return pd.DataFrame(rows)


def run_lwy_plateau(m: pd.DataFrame, stk: dict, cal: list[str], hs300_map: dict) -> pd.DataFrame:
    p5 = pd.read_parquet(SIM / "data/wave2_laiwuying_5m_pit.parquet", columns=["c6", "date", "hhmm_int", "open", "high", "low", "close", "volume", "amount"])
    p5["c6"] = p5["c6"].astype(str).str.zfill(6)
    p5["date"] = p5["date"].astype(str).str[:10]
    p5 = p5[p5["date"] >= "2026-07-01"].sort_values(["c6", "date", "hhmm_int"], kind="mergesort")
    bars_h2 = {(str(c), str(d)): g[["hhmm_int", "open", "high", "low", "close", "volume", "amount"]].to_numpy(np.float64) for (c, d), g in p5.groupby(["c6", "date"], sort=False) if len(g) == 48}

    mh2 = m[(m["date"] >= "2026-07-01") & m["C0_AllQueue"]].copy().reset_index(drop=True)
    mh2["rk_comp"] = (mh2["t1_ret_20d"].groupby(mh2["date"]).rank(pct=True).fillna(0.0) + mh2["t1_amt_ratio_20d"].groupby(mh2["date"]).rank(pct=True).fillna(0.0)).groupby(mh2["date"]).rank(ascending=False, method="first")
    mh2["rk_ret20"] = mh2["t1_ret_20d"].groupby(mh2["date"]).rank(ascending=False, method="first")
    mh2["rk_ar20"] = mh2["t1_amt_ratio_20d"].groupby(mh2["date"]).rank(ascending=False, method="first")

    configs = [
        ("BASE_Top3_E1_m35_p10_1015_X2", "rk_comp", 3, -0.035, 0.01, 1015, "X2_T1_1030"),
        ("Top1_E1_X2", "rk_comp", 1, -0.035, 0.01, 1015, "X2_T1_1030"),
        ("Top2_E1_X2", "rk_comp", 2, -0.035, 0.01, 1015, "X2_T1_1030"),
        ("Top4_E1_X2", "rk_comp", 4, -0.035, 0.01, 1015, "X2_T1_1030"),
        ("Top5_E1_X2", "rk_comp", 5, -0.035, 0.01, 1015, "X2_T1_1030"),
        ("Top6_E1_X2", "rk_comp", 6, -0.035, 0.01, 1015, "X2_T1_1030"),
        ("Top8_E1_X2", "rk_comp", 8, -0.035, 0.01, 1015, "X2_T1_1030"),
        ("Top3_E1_X3Close", "rk_comp", 3, -0.035, 0.01, 1015, "X3_T1Close"),
        ("Top2_E1_X3Close", "rk_comp", 2, -0.035, 0.01, 1015, "X3_T1Close"),
        ("Top4_E1_X3Close", "rk_comp", 4, -0.035, 0.01, 1015, "X3_T1Close"),
        ("Top5_E1_X3Close", "rk_comp", 5, -0.035, 0.01, 1015, "X3_T1Close"),
        ("OP_m050_p020", "rk_comp", 3, -0.050, 0.020, 1015, "X2_T1_1030"),
        ("OP_m025_p005", "rk_comp", 3, -0.025, 0.005, 1015, "X2_T1_1030"),
        ("OP_m050_p000", "rk_comp", 3, -0.050, 0.000, 1015, "X2_T1_1030"),
        ("TIME_0955", "rk_comp", 3, -0.035, 0.01, 955, "X2_T1_1030"),
        ("TIME_1005", "rk_comp", 3, -0.035, 0.01, 1005, "X2_T1_1030"),
        ("TIME_1030", "rk_comp", 3, -0.035, 0.01, 1030, "X2_T1_1030"),
        ("TIME_1100", "rk_comp", 3, -0.035, 0.01, 1100, "X2_T1_1030"),
        ("RANK_PureRet20_Top3", "rk_ret20", 3, -0.035, 0.01, 1015, "X2_T1_1030"),
        ("RANK_PureAR20_Top3", "rk_ar20", 3, -0.035, 0.01, 1015, "X2_T1_1030"),
        ("RANK_PureRet20_Top3_X3", "rk_ret20", 3, -0.035, 0.01, 1015, "X3_T1Close"),
    ]
    rows = []
    for tag, rk_col, topk, op_lo, op_hi, t_cut, ex_m in configs:
        pool = mh2[mh2[rk_col] <= topk]
        c_rows = []
        for r in pool.itertuples(index=False):
            c6, bd, mkt = str(r.c6), str(r.date), str(r.mkt)
            arr, sc_c = bars_h2.get((c6, bd)), stk.get(c6)
            if arr is None or sc_c is None:
                continue
            pc, op0 = float(r.pre_close), float(r.open)
            op_r = op0 / pc - 1.0
            if not (op_lo <= op_r <= op_hi):
                continue
            hh, op, cl, vol, amt = arr[:, 0], arr[:, 1], arr[:, 4], arr[:, 5], arr[:, 6]
            vwap = np.where(np.cumsum(vol) > 0, np.cumsum(amt) / np.maximum(np.cumsum(vol), 1e-12), cl)
            zt_cut = lh.ws.calc_zt_px(pc, mkt) - 0.005
            cap = 0.15 if mkt == "20cm" else 0.08
            for t in range(47):
                ht = int(hh[t])
                if vol[t] <= 0 or ht > t_cut or ht < 935:
                    continue
                rt = cl[t] / pc - 1.0
                if rt > 0.0 and cl[t] > vwap[t] and cl[t] > op[t] and rt <= cap:
                    if cl[t] >= zt_cut or op[t + 1] <= 0 or vol[t + 1] <= 0 or op[t + 1] >= zt_cut:
                        break
                    ex_d = lh.we.sim_6_exits(sc_c, c6, bd, float(op[t + 1]), bars_h2)
                    if ex_d and ex_m in ex_d:
                        ex = ex_d[ex_m]
                        gross = (1.0 + ex["net_ret_080"]) / (1.0 - 0.0080) - 1.0
                        c_rows.append({"buy_date": bd, "buy_hhmm": int(hh[t + 1]), "exit_date": ex["exit_date"], "exit_hhmm": ex["exit_hhmm"], "code6": c6, "fill_px": float(op[t + 1]), "gross_ret": gross, "tie_amt": float(r.t1_amt_yi), "tie_score": float(r.t1_comp_score)})
                    break
        ev = te.eval_transient_fast_h2(pd.DataFrame(c_rows), cal, hs300_map, stk, is_ret_map=True)
        rows.append({"tag": tag, "h2_n": ev["h2"]["s1_n"], "h2_wr%": ev["h2"]["s1_wr%"], "h2_80x": ev["h2"]["s1_nav80x"], "h2_120x": ev["h2"]["s1_nav120x"], "h2_st1": ev["h2"]["stripTop1_tr_80x"], "h2_st3": ev["h2"]["stripTop3_tr_80x"], "s09_80x": ev["s09"]["s1_nav80x"], "s10_80x": ev["s10"]["s1_nav80x"], "s11_80x": ev["s11"]["s1_nav80x"], "r1m_avg": ev["r1m"]["s1_avg80%"], "win_mo": ev["win_months_mtm"]})
    return pd.DataFrame(rows)


def verify_raw_top5_extremes(picked: pd.DataFrame, five_m_pq: Path, fee_bps: float = 80.0, tag: str = "") -> list[dict[str, Any]]:
    if picked.empty:
        return []
    picked = picked.copy()
    if "net_ret" in picked.columns:
        picked["_nr"] = picked["net_ret"].to_numpy(float)
    elif "net_ret_080" in picked.columns:
        picked["_nr"] = picked["net_ret_080"].to_numpy(float)
    else:
        picked["_nr"] = (1.0 + picked["gross_ret"].to_numpy(float)) * (1.0 - fee_bps / 10000.0) - 1.0
    sp = picked.sort_values("_nr", ascending=False)
    extremes = pd.concat([sp.head(5), sp.tail(5)], ignore_index=True).drop_duplicates(["buy_date", "code6"])
    codes = set(extremes["code6"].astype(str).str.zfill(6))
    sfc = pd.read_parquet(SIM / "data/feature_store/stock_flow_chip_pit.parquet", columns=["date", "code6", "open", "close", "qfq_factor", "adj_close"], filters=[("date", ">=", "2026-06-15")])
    sfc["date"] = sfc["date"].astype(str).str[:10]
    sfc["code6"] = sfc["code6"].astype(str).str.zfill(6)
    sfc = sfc[sfc["code6"].isin(codes)].drop_duplicates(["date", "code6"], keep="last").set_index(["date", "code6"])

    p5 = pd.read_parquet(five_m_pq, columns=["date", "c6", "hhmm_int", "open", "close"], filters=[("date", ">=", "2026-06-15")])
    p5["date"] = p5["date"].astype(str).str[:10]
    p5["c6"] = p5["c6"].astype(str).str.zfill(6)
    p5 = p5[p5["c6"].isin(codes)].drop_duplicates(["date", "c6", "hhmm_int"], keep="last").set_index(["date", "c6", "hhmm_int"])

    out = []
    for r in extremes.to_dict("records"):
        bd, ed = str(r["buy_date"]), str(r["exit_date"])
        c6 = str(r["code6"]).zfill(6)
        bh, eh = int(r["buy_hhmm"]), int(r["exit_hhmm"])
        bpx_raw = float(sfc.loc[(bd, c6), "open"]) if bh == 925 else float(p5.loc[(bd, c6, bh), "open"])
        if eh == 925:
            epx_raw = float(sfc.loc[(ed, c6), "open"])
        elif eh == 1500:
            epx_raw = float(sfc.loc[(ed, c6), "close"])
        else:
            # X2_T1_1030 triggers at 1030 and fills at 1035 open
            hh_fill = 1035 if eh == 1030 else eh
            epx_raw = float(p5.loc[(ed, c6, hh_fill), "open"])
        q0 = float(sfc.loc[(bd, c6), "qfq_factor"])
        q1 = float(sfc.loc[(ed, c6), "qfq_factor"])
        raw_net = ((epx_raw / q1) / (bpx_raw / q0)) * (1.0 - fee_bps / 10000.0) - 1.0
        rep_net = float(r["_nr"])
        out.append({
            "tag": tag, "buy_date": bd, "code6": c6, "name": str(r.get("name", "")),
            "buy_hhmm": bh, "exit_date": ed, "exit_hhmm": eh,
            "rep_net%": round(rep_net * 100.0, 4), "raw_net%": round(raw_net * 100.0, 4),
            "abs_diff": round(abs(rep_net - raw_net), 8),
        })
    return out


def check_s45_and_eco(
    p80_a2: pd.DataFrame, p80_lwy: pd.DataFrame, p80_lwy_x3: pd.DataFrame,
    daily_sub: dict, daily_lwy: dict, cal_all: list[str], sub_df: pd.DataFrame, m_lwy: pd.DataFrame,
) -> dict[str, Any]:
    jc = pickle.load(open(SIM / "backtests_astock/rd_s44_boundary_slope_audit_20261210/joint_wide_combo_audit/_cache/_cache_joint.pkl", "rb"))
    rb = jc["rb_l80"]
    s45_tdf = rb["tdf"]
    s45_h2 = s45_tdf[s45_tdf["buy_date"] >= "2026-07-01"].copy()
    s45_cal = [str(d)[:10] for d in rb["cal"]]
    s45_dr = np.array(rb["dr"], dtype=np.float64)
    s45_h2_idx = [i for i, d in enumerate(s45_cal) if "2026-07-01" <= d <= "2026-12-03"]
    s45_h2_dates = [s45_cal[i] for i in s45_h2_idx]
    s45_h2_dr = s45_dr[s45_h2_idx]

    s45_keys = set(zip(s45_h2["code6"].astype(str).str.zfill(6), s45_h2["buy_date"].astype(str).str[:10]))
    s45_dates_occ = set()
    for r in s45_h2.itertuples(index=False):
        s45_dates_occ.update(pd.date_range(str(r.buy_date)[:10], str(r.exit_date)[:10]).strftime("%Y-%m-%d").tolist())

    ov_out = {}
    cal_h2 = [d for d in cal_all if "2026-07-01" <= d <= "2026-12-10"]
    c_to_i = {d: i for i, d in enumerate(cal_h2)}
    ov_idx = [c_to_i[d] for d in s45_h2_dates if d in c_to_i]
    for nm, p_df, didx in [
        ("A2_20cm_BreakAMHigh_N1C", p80_a2, daily_sub),
        ("C5b_Top3_E1_X2_1030", p80_lwy, daily_lwy),
        ("C5a_Top2_E1_X3_Close", p80_lwy_x3, daily_lwy),
    ]:
        pk_sub = p_df[p_df["buy_date"] <= "2026-12-03"]
        k_sub = set(zip(pk_sub["code6"].astype(str).str.zfill(6), pk_sub["buy_date"].astype(str).str[:10]))
        dr_full, _ = te.build_1slot_mtm_series(p_df, cal_h2, didx, 80.0)
        dr_sub = dr_full[ov_idx]
        corr = float(np.corrcoef(s45_h2_dr, dr_sub)[0, 1]) if np.std(dr_sub) > 0 else 0.0
        # 50:50 independent side-slot blend vs S4.5 alone (2026-07-01..12-03)
        nav_s45 = float(np.prod(1.0 + s45_h2_dr))
        nav_sub = float(np.prod(1.0 + dr_sub))
        nav_blend_5050 = float(np.prod(1.0 + 0.5 * s45_h2_dr + 0.5 * dr_sub))
        nav_plus_035 = float(np.prod(1.0 + s45_h2_dr + 0.35 * dr_sub))
        ov_out[nm] = {
            "s45_h2_n": len(s45_keys), "sub_n_to_1203": len(pk_sub),
            "trade_overlap_n": len(s45_keys & k_sub),
            "day_occ_overlap": sum(str(d) in s45_dates_occ for d in pk_sub["buy_date"]),
            "daily_ret_corr": round(corr, 4),
            "s45_h2_nav80x": round(nav_s45, 2), "sub_to1203_nav80x": round(nav_sub, 2),
            "blend_5050_nav80x": round(nav_blend_5050, 2), "s45_plus_035sub_nav80x": round(nav_plus_035, 2),
        }

    # Monthly ecology stats (IPO counts, d6_30_shr 20cm pool size, market breadth/turnover)
    h2_sub = sub_df[sub_df["date"] >= "2026-07-01"].copy()
    h2_sub["ym"] = h2_sub["date"].str[:7]
    d1_mo = h2_sub[h2_sub["listed_days"] == 1].groupby("ym").size().to_dict()
    d1_20_mo = h2_sub[(h2_sub["listed_days"] == 1) & (h2_sub["mkt"] == "20cm")].groupby("ym").size().to_dict()
    shr20 = h2_sub[h2_sub["listed_days"].between(6, 30) & (h2_sub["mkt"] == "20cm") & (h2_sub["t1_amt"] >= 5.0) & (h2_sub["t1_dd20"] <= -0.15) & (h2_sub["t1_amt_r20"] <= 0.85)]
    shr20_mo = shr20.groupby("ym").size().to_dict()
    mb_h2 = m_lwy[m_lwy["date"] >= "2026-07-01"].drop_duplicates("date")
    mb_mo = mb_h2.groupby(mb_h2["date"].str[:7])[["t1_adv_pct", "t1_mkt_amt_ratio_20d"]].mean().round(2).to_dict(orient="index")
    return {"s45_overlap": ov_out, "eco_monthly": {"d1_cnt": d1_mo, "d1_20cm_cnt": d1_20_mo, "a2_shr20_stock_days": shr20_mo, "mkt_breadth": mb_mo}}


def main() -> None:
    t0 = time.time()
    hs300, cal = sd.load_hs300_and_cal()
    sub_df, daily_sub, bars_sub = sd.load_subnew_all()
    a2_plat = run_a2_plateau(sub_df, daily_sub, bars_sub, cal, hs300)
    a2_plat.to_csv(CUR / "a2_plateau.csv", index=False)

    fills_all, _, m_lwy, stk_lwy, cal_lwy, hs300_lwy = lh.load_lwy_pkg_with_extra()
    lwy_plat = run_lwy_plateau(m_lwy, stk_lwy, cal_lwy, hs300_lwy)
    lwy_plat.to_csv(CUR / "lwy_plateau.csv", index=False)

    # Raw 0.0 error verification on picked H2 trades
    pk1 = pickle.load(open(CUR / "subnew_near_pass_cands.pkl", "rb"))["cache_cands"]
    pk2 = pickle.load(open(CUR / "lwy_near_pass_cands.pkl", "rb"))["cache_cands"]
    cal_h2 = [d for d in cal if "2026-07-01" <= d <= "2026-12-10"]
    p80_a2 = te.pick_1slot_fifo(pk1[("A2_d6_30_Shr_20cm", "BreakAMHigh_1030_1115", "N1C")][lambda d: d["buy_date"] >= "2026-07-01"], cal_h2)
    p80_lwy = te.pick_1slot_fifo(pk2[("C5b_Strict_Top3", "E1_DipOpen_TurnRedVWAP", "X2_T1_1030")][lambda d: d["buy_date"] >= "2026-07-01"], cal_h2)
    p80_lwy_x3 = te.pick_1slot_fifo(pk2[("C5a_Strict_Top2", "E1_DipOpen_TurnRedVWAP", "X3_T1Close")][lambda d: d["buy_date"] >= "2026-07-01"], cal_h2)

    raw_checks = (
        verify_raw_top5_extremes(p80_a2, SIM / "data/wave2_intraday_5m_pit.parquet", 80.0, "A2_20cm_BreakAMHigh_N1C")
        + verify_raw_top5_extremes(p80_lwy, SIM / "data/wave2_laiwuying_5m_pit.parquet", 80.0, "C5b_Top3_E1_X2_1030")
        + verify_raw_top5_extremes(p80_lwy_x3, SIM / "data/wave2_laiwuying_5m_pit.parquet", 80.0, "C5a_Top2_E1_X3_Close")
    )
    df_raw = pd.DataFrame(raw_checks)
    df_raw.to_csv(CUR / "raw_top5_extremes_audit.csv", index=False)

    s45_eco = check_s45_and_eco(p80_a2, p80_lwy, p80_lwy_x3, daily_sub, stk_lwy, cal, sub_df, m_lwy)
    (CUR / "s45_and_eco_audit.json").write_text(json.dumps(s45_eco, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"[Deep audit done in {time.time()-t0:.1f}s]")
    print("=== A2 PLATEAU ===")
    print(a2_plat.to_string(index=False))
    print("\n=== LWY PLATEAU ===")
    print(lwy_plat.to_string(index=False))
    print("\n=== RAW 0.0 ERROR AUDIT MAX DIFF ===", df_raw["abs_diff"].max())
    print("=== S4.5 OVERLAP & ECO ===")
    print(json.dumps(s45_eco, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
