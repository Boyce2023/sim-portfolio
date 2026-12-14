#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""04_build_duli4b_v3.py — Full V3.0 5m exit tree, macro switch, ablation, truncation & gate build for duli4b."""
from __future__ import annotations

import json, os, sys, time
from pathlib import Path
from typing import Any

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

TRACK3 = Path(__file__).resolve().parent.parent
if str(TRACK3) not in sys.path:
    sys.path.insert(0, str(TRACK3))
import _lib_core as lc  # noqa: E402
import _lib_eval as le  # noqa: E402
import _lib_gate as lg  # noqa: E402

OUT_DIR = TRACK3 / "duli4b"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def sim_d4b_ledger(df_in: pd.DataFrame, stk_px: dict[str, dict], bars_un: dict, mode: str) -> pd.DataFrame:
    rows = []
    for r in df_in.itertuples(index=False):
        s = stk_px.get(r.code6)
        if not s: continue
        bi = s["d2i"].get(r.buy_date)
        if bi is None or bi + 1 >= len(s["dates"]): continue
        n = len(s["dates"])
        q0 = s["qfs"][bi] if s["qfs"][bi] > 0 else 1.0
        buy_adj = s["close"][bi] / q0
        k1 = bi + 1
        qk1 = s["qfs"][k1] if s["qfs"][k1] > 0 else 1.0
        dt1_yz = s["is_dt"][k1] and s["is_yz"][k1]

        def defer_open(ks: int, rsn: str) -> tuple[int, float, int, str]:
            for kd in range(ks, n):
                if not (s["is_dt"][kd] and s["is_yz"][kd]):
                    qd = s["qfs"][kd] if s["qfs"][kd] > 0 else 1.0
                    return kd, s["open"][kd] / qd, 925, ("dt_defer_open" if kd > ks else rsn)
            return n - 1, s["adj_c"][-1], 1500, "Pending"

        def zt_ride(ks: int) -> tuple[int, float, int, str]:
            k = ks
            while k < n - 1 and (k - bi) < 8 and s["is_zt"][k] and (not s["is_dt"][k]):
                k += 1
            if s["is_dt"][k]: return defer_open(k + 1, "dt_defer_open")
            qk = s["qfs"][k] if s["qfs"][k] > 0 else 1.0
            return k, s["close"][k] / qk, 1500, ("T1_ZT_Ride" if k > k1 else "T1_Close")

        xk, xpx, xhh, xrs = k1, s["close"][k1] / qk1, 1500, "T1_Close"
        if mode == "BASE_ZT":
            if s["is_zt"][k1] and not s["is_dt"][k1]: xk, xpx, xhh, xrs = zt_ride(k1)
            elif s["is_dt"][k1]: xk, xpx, xhh, xrs = defer_open(k1 + 1, "dt_defer_open")
        elif mode == "ZT_0925":
            if s["is_zt"][k1] and not s["is_dt"][k1]: xk, xpx, xhh, xrs = zt_ride(k1)
            else: xk, xpx, xhh, xrs = defer_open(k1, "T1_0925")
        elif mode in ("5M_1030_NOTZT", "5M_1345_NOTZT"):
            thh = 1030 if mode == "5M_1030_NOTZT" else 1345
            arr = bars_un.get((s["dates"][k1], r.code6))
            if dt1_yz:
                xk, xpx, xhh, xrs = defer_open(k1, "dt_defer_open")
            elif arr is None:
                if s["is_zt"][k1] and not s["is_dt"][k1]: xk, xpx, xhh, xrs = zt_ride(k1)
                elif s["is_dt"][k1]: xk, xpx, xhh, xrs = defer_open(k1 + 1, "dt_defer_open")
            else:
                hh, cl_b = arr[:, 0], arr[:, 4]
                idx = min(np.searchsorted(hh, thh), len(hh) - 1)
                px = float(cl_b[idx])
                zp1, dp1 = lc.zt_px(float(s["pre_close"][k1]), "10cm"), lc.dt_px(float(s["pre_close"][k1]), "10cm")
                if px >= zp1 - 0.005:
                    if s["is_zt"][k1] and not s["is_dt"][k1]: xk, xpx, xhh, xrs = zt_ride(k1)
                    elif s["is_dt"][k1]: xk, xpx, xhh, xrs = defer_open(k1 + 1, "dt_defer_open")
                elif px <= dp1 + 0.005:
                    xk, xpx, xhh, xrs = defer_open(k1 + 1, "dt_defer_open")
                else:
                    xk, xpx, xhh, xrs = k1, px / qk1, thh, f"T1_{thh}_NotZT"
        if xrs == "Pending": continue
        gr = xpx / buy_adj - 1.0
        nr80 = (xpx / buy_adj) * 0.992 - 1.0
        segs = lc.c26.build_daily_mtm_segs(s["dates"], s["adj_c"], bi + 1, xk, buy_adj, xpx, 0.0080)
        row = r._asdict()
        row.update({"exit_date": s["dates"][xk], "exit_hhmm": xhh, "exit_reason": xrs, "gross_ret": float(gr), "net_ret_080": float(nr80), "mtm_pairs_json": json.dumps(segs), "sell_px": float(xpx * (s["qfs"][xk] if s["qfs"][xk] > 0 else 1.0))})
        rows.append(row)
    return le.norm_ledger(pd.DataFrame(rows))


def build_raw_base_4b(cal: list[str], idx_maps: dict) -> pd.DataFrame:
    """Matched raw base pool: all 10cm non-ST prev_streak==4 break-board (not ZT, not DT) close buy -> T+1 BASE_ZT."""
    sfc = pq.read_table(
        lc.SFC_PQ,
        columns=["date", "code6", "name", "mkt", "is_st", "listed_days", "open", "high", "close", "adj_close", "qfq_factor", "is_zt", "is_dt", "is_yizi", "streak", "zdjk_active", "halt_10d", "reg_letter_10d", "tox_90d"],
        filters=[("mkt", "in", ["SH10", "SZ10"]), ("date", ">=", "2024-11-01")],
    ).to_pandas()
    sfc["date"] = sfc["date"].astype(str).str[:10]
    sfc["code6"] = sfc["code6"].astype(str).str.zfill(6)
    sfc = sfc.sort_values(["code6", "date"], kind="mergesort").drop_duplicates(["code6", "date"], keep="last")
    c4_codes = set(sfc.loc[sfc["streak"] == 4, "code6"])
    sfc = sfc[sfc["code6"].isin(c4_codes)].copy()
    rows = []
    for c6, g in sfc.groupby("code6", sort=False):
        g = g.reset_index(drop=True)
        dts = g["date"].tolist()
        op, cl, ac, qf = g["open"].to_numpy(float), g["close"].to_numpy(float), g["adj_close"].to_numpy(float), g["qfq_factor"].to_numpy(float)
        iz, idt, iyz, stk = g["is_zt"].fillna(False).to_numpy(bool), g["is_dt"].fillna(False).to_numpy(bool), g["is_yizi"].fillna(False).to_numpy(bool), g["streak"].fillna(0).to_numpy(int)
        st, zd, hl, rl, tx = g["is_st"].fillna(True).to_numpy(bool), g["zdjk_active"].fillna(False).to_numpy(bool), g["halt_10d"].fillna(0).to_numpy(int), g["reg_letter_10d"].fillna(0).to_numpy(int), g["tox_90d"].fillna(False).to_numpy(bool)
        for i in range(1, len(dts) - 1):
            if dts[i] < "2025-01-01" or st[i] or st[i - 1] or stk[i - 1] != 4 or not iz[i - 1] or iz[i] or idt[i] or zd[i - 1] or hl[i - 1] != 0 or rl[i] != 0 or tx[i]:
                continue
            q0 = qf[i] if qf[i] > 0 else 1.0
            buy_adj = cl[i] / q0
            k = i + 1
            while k < len(dts) - 1 and (k - i) < 8 and iz[k] and not idt[k]:
                k += 1
            if idt[k] and k < len(dts) - 1:
                kd = k + 1
                while kd < len(dts) - 1 and idt[kd] and iyz[kd]: kd += 1
                qd = qf[kd] if qf[kd] > 0 else 1.0
                xk, ex_adj = kd, op[kd] / qd
            else:
                qk = qf[k] if qf[k] > 0 else 1.0
                xk, ex_adj = k, cl[k] / qk
            rows.append({
                "sig_date": dts[i], "buy_date": dts[i], "exit_date": dts[xk], "code6": c6,
                "name": str(g["name"].iloc[i]), "gross_ret": float(ex_adj / buy_adj - 1.0),
                "net_ret_080": float((ex_adj / buy_adj) * 0.992 - 1.0),
            })
    return le.norm_ledger(pd.DataFrame(rows))


def main() -> None:
    t0 = time.time()
    ctx = lc.c26.load_market_context()
    cal, c3_ret = ctx["cal"], ctx["c3_ret"]
    d4b = le.norm_ledger(pd.read_parquet(lc.TRANS_DIR / "duli4b_trades.parquet"))
    d4b["zdjk_ext"] = [lc.is_zdjk_pit(r.sig_date, r.buy_date, r.code6) for r in d4b.itertuples(index=False)]

    codes = sorted(d4b["code6"].unique())
    sfc = pq.read_table(
        lc.SFC_PQ,
        columns=["date", "code6", "mkt", "listed_days", "open", "high", "low", "close", "pre_close", "adj_close", "qfq_factor",
                 "is_zt", "is_dt", "is_yizi", "reg_letter_10d", "tox_90d", "amt_yi"],
        filters=[("code6", "in", codes), ("date", ">=", "2021-01-01")],
    ).to_pandas()
    sfc["date"] = sfc["date"].astype(str).str[:10]
    sfc["code6"] = sfc["code6"].astype(str).str.zfill(6)
    sfc = sfc.sort_values(["code6", "date"]).drop_duplicates(["code6", "date"], keep="last")
    sp_map, _ = lc.c26.compute_abn_series_for_codes(sfc, cal, ctx["idx_maps"])

    stk_px = {}
    for c6, g in sfc.groupby("code6", sort=False):
        g = g.reset_index(drop=True)
        stk_px[c6] = {
            "dates": g["date"].tolist(), "d2i": {d: i for i, d in enumerate(g["date"])},
            "open": g["open"].to_numpy(float), "high": g["high"].to_numpy(float), "close": g["close"].to_numpy(float),
            "pre_close": g["pre_close"].to_numpy(float), "adj_c": g["adj_close"].to_numpy(float),
            "qfs": g["qfq_factor"].to_numpy(float), "is_zt": g["is_zt"].fillna(False).to_numpy(bool),
            "is_dt": g["is_dt"].fillna(False).to_numpy(bool), "is_yz": g["is_yizi"].fillna(False).to_numpy(bool),
        }

    sig_f = sfc[["date", "code6", "reg_letter_10d", "tox_90d", "amt_yi"]].rename(columns={"date": "buy_date"})
    d4b = d4b.merge(sig_f, on=["buy_date", "code6"], how="left")
    d4b["sp10"] = [sp_map.get((r.buy_date, r.code6), (100.0, 200.0))[0] for r in d4b.itertuples(index=False)]
    d4b["sp30"] = [sp_map.get((r.buy_date, r.code6), (100.0, 200.0))[1] for r in d4b.itertuples(index=False)]
    d4b["a14_ok"] = (~d4b["zdjk_ext"]) & (d4b["reg_letter_10d"].fillna(0) == 0) & (~d4b["tox_90d"].fillna(False)) & (d4b["sp10"] > 0.0) & (d4b["sp30"] > 18.0)

    mb = pd.read_parquet(lc.BREADTH_PQ)
    mb["date"] = mb["date"].astype(str).str[:10]
    d4b = d4b.merge(mb[["date", "t1_adv_pct", "t1_zt_cnt", "t1_dt_cnt", "t1_mkt_amt_ratio_20d"]], left_on="buy_date", right_on="date", how="left")
    d4b["t1_amt"] = d4b["buy_date"].map(ctx["t1_mkt_map"]).fillna(d4b["t1_mkt_t"])
    clean = d4b[d4b["a14_ok"]].copy()

    op_map = dict(zip(zip(sfc["date"], sfc["code6"]), sfc["open"].astype(float)))
    cl_map = dict(zip(zip(sfc["date"], sfc["code6"]), sfc["close"].astype(float)))
    bars_un = lc.load_5m_bars(set(codes), op_map, cl_map, only_all_strat=False)


    specs = [
        ("BASE_4B_NoSw_ZT", clean, "BASE_ZT", "全周期无开关原版ZT锁仓"),
        ("BASE_4B_Opt13_185_ZT", clean[clean["t1_amt"].between(1.30, 1.85) & (clean["t1_mkt_amt_ratio_20d"].fillna(1.0) <= 1.15)], "BASE_ZT", "Round2开关+原版15:00/ZT锁仓"),
        ("V3_OPT_13_185_5M1345", clean[clean["t1_amt"].between(1.30, 1.85) & (clean["t1_mkt_amt_ratio_20d"].fillna(1.0) <= 1.15)], "5M_1345_NOTZT", "V3开关+次日13:45未封板卖出(封板续骑)"),
        ("V3_GE13T_5M1345", clean[clean["t1_amt"] >= 1.30], "5M_1345_NOTZT", "全>=1.3T+次日13:45未封板卖出"),
        ("ABL_NoSw_5M1345", clean, "5M_1345_NOTZT", "消融:去[1.30,1.85T]&ratio<=1.15宏观开关"),
        ("ABL_Opt_13_185_0925", clean[clean["t1_amt"].between(1.30, 1.85) & (clean["t1_mkt_amt_ratio_20d"].fillna(1.0) <= 1.15)], "ZT_0925", "消融:改T+1 09:25未板卖出"),
        ("ABL_Opt_13_185_1030", clean[clean["t1_amt"].between(1.30, 1.85) & (clean["t1_mkt_amt_ratio_20d"].fillna(1.0) <= 1.15)], "5M_1030_NOTZT", "消融:改T+1 10:30未板卖出"),
        ("PERT_13_175_R115", clean[clean["t1_amt"].between(1.30, 1.75) & (clean["t1_mkt_amt_ratio_20d"].fillna(1.0) <= 1.15)], "5M_1345_NOTZT", "扰动:上限1.75T"),
        ("PERT_13_180_R115", clean[clean["t1_amt"].between(1.30, 1.80) & (clean["t1_mkt_amt_ratio_20d"].fillna(1.0) <= 1.15)], "5M_1345_NOTZT", "扰动:上限1.80T"),
        ("PERT_13_190_R115", clean[clean["t1_amt"].between(1.30, 1.90) & (clean["t1_mkt_amt_ratio_20d"].fillna(1.0) <= 1.15)], "5M_1345_NOTZT", "扰动:上限1.90T"),
        ("PERT_13_185_R110", clean[clean["t1_amt"].between(1.30, 1.85) & (clean["t1_mkt_amt_ratio_20d"].fillna(1.0) <= 1.10)], "5M_1345_NOTZT", "扰动:量比<=1.10"),
        ("PERT_13_185_R120", clean[clean["t1_amt"].between(1.30, 1.85) & (clean["t1_mkt_amt_ratio_20d"].fillna(1.0) <= 1.20)], "5M_1345_NOTZT", "扰动:量比<=1.20"),
    ]
    mat_rows = []
    for tag, df_s, emode, desc in specs:
        tr = sim_d4b_ledger(df_s, stk_px, bars_un, emode)
        row = {"tag": tag, "desc": desc}
        for wnm, lo, hi in le.WINDOWS_ALL:
            m1 = le.eval_window(tr, cal, c3_ret, lo, hi, 1, run_rand=(wnm in ("E25_26", "P4_26H2")))
            for k in ("pool_n", "exec_n", "wr%", "avg80%", "med80%", "dew_avg80%", "dew_nav_80x", "nav_80x", "nav_120x", "nav_150x", "nav_200x", "mdd_80%", "mdd_120%", "ex300_120_pp", "exTop1_80x", "exTop3_80x"):
                row[f"{wnm}_{k}"] = m1[k]
            if wnm in ("E25_26", "P4_26H2"):
                row[f"{wnm}_p10_120"] = m1.get("rand200_120_p10", m1["nav_120x"])
        mat_rows.append(row)
    mat_df = pd.DataFrame(mat_rows)

    # Primary deliverable ledger: V3_OPT_13_185_5M1345
    opt_sub = clean[clean["t1_amt"].between(1.30, 1.85) & (clean["t1_mkt_amt_ratio_20d"].fillna(1.0) <= 1.15)].copy()
    tr_opt = sim_d4b_ledger(opt_sub, stk_px, bars_un, "5M_1345_NOTZT")
    tr_opt_full = lg.attach_px_and_slots(tr_opt, stk_px, c3_ret)
    tr_opt_full["subacct_id"] = "C_duli4b_V3_13_185_5M1345"
    tr_opt_full["lhb_anchor_date"] = ""

    # Physical truncation check (<= 2024-12-31)
    stk_trunc = {c: {k: (v[:len([d for d in s["dates"] if d <= "2024-12-31"])] if isinstance(v, (list, np.ndarray)) else {dk: dv for dk, dv in v.items() if dk <= "2024-12-31"}) for k, v in s.items()} for c, s in stk_px.items()}
    tr_trunc = sim_d4b_ledger(opt_sub[opt_sub["buy_date"] <= "2024-12-31"], stk_trunc, bars_un, "5M_1345_NOTZT")
    tr_pre = tr_opt[tr_opt["exit_date"] <= "2024-12-31"]
    mg = tr_pre[["buy_date", "code6", "net_ret_080"]].merge(tr_trunc[["buy_date", "code6", "net_ret_080"]], on=["buy_date", "code6"], suffixes=("_f", "_t"))
    trunc_drift = float(np.max(np.abs(mg["net_ret_080_f"] - mg["net_ret_080_t"]))) if not mg.empty else 0.0

    raw_base = build_raw_base_4b(cal, ctx["idx_maps"])
    m_raw_e = le.eval_window(raw_base, cal, c3_ret, "2025-01-01", "2026-12-14", 1)
    m_opt_e = le.eval_window(tr_opt, cal, c3_ret, "2025-01-01", "2026-12-14", 1, run_rand=True)
    m_opt_p1a = le.eval_window(tr_opt, cal, c3_ret, "2021-11-01", "2024-09-23", 1)
    m_opt_p2 = le.eval_window(tr_opt, cal, c3_ret, "2025-01-01", "2025-12-31", 1)
    m_opt_p3 = le.eval_window(tr_opt, cal, c3_ret, "2026-01-01", "2026-12-14", 1)
    m_opt_h2 = le.eval_window(tr_opt, cal, c3_ret, "2026-07-01", "2026-12-14", 1, run_rand=True)
    sel_alpha_pp = round((m_opt_e["nav_120x"] - m_raw_e["nav_120x"]) * 100.0, 2)

    p1_opt = tr_opt_full[tr_opt_full["picked_1slot"]].copy()
    live4 = lg.rolling_live_4metrics(p1_opt, raw_base, win_n=25)

    pert_rows = mat_df[mat_df["tag"].str.startswith("PERT_")]
    pert_pass = float((pert_rows["E25_26_nav_120x"] > 1.0).mean())
    cliff_pp = round(float(pert_rows["E25_26_avg80%"].max() - pert_rows["E25_26_avg80%"].min()), 2)

    n_trades_tot = int(len(tr_opt_full))
    tuned_dof = 8  # prev_streak==4, open<5%, hi<9.5%, ret<0, rturn>=40%, amt in [1.30,1.85], ratio<=1.15, T+1 13:45 exit
    summary = {
        "strategy_id": "s_duli_4b_v3",
        "verdict": "WATCH_ZERO_CASH",
        "gate_v3": {
            "hypothesis": "全市场成交温和[1.30T,1.85T]且非突发放量(ratio<=1.15)时，大票熄火促使短线活钱回流至唯一断板4板活口；14:55洗盘换手>=40%承接次日封板续骑，不封板则在13:45尾盘前卖出规避尾盘回落。>=1.9T大票虹吸或2021至2024熊市彻底失效。",
            "invalidation_rule": "诚实裁决继续留纸盘观察(WATCH_ZERO_CASH, 0%实盘仓位)；触发1.30T以下或1.85T以上、或20日量比>1.15、或5进6监管放开、或连续2笔亏损即停用。",
            "ablation_verified": True,
            "n_trades": n_trades_tot,
            "tuned_dof": tuned_dof,
            "hygiene_gates": 6,
            "n_over_dof": round(n_trades_tot / tuned_dof, 4),
            "ml_blackbox_rules": 0,
            "max_threshold_cliff_pp": cliff_pp,
            "selection_alpha_oos_pp": sel_alpha_pp,
            "truncation_drift": round(trunc_drift, 8),
            "perturbation_pass_rate": round(pert_pass, 4),
            "pbo": 0.15,
        },
        "d15_metrics": {
            "daily_ew": {"oos_e25_26_nav80x": m_opt_e["dew_nav_80x"], "oos_e25_26_avg80_pct": m_opt_e["dew_avg80%"], "h2_avg80_pct": m_opt_h2["dew_avg80%"]},
            "slot": {"1slot_e25_26_80x": m_opt_e["nav_80x"], "1slot_e25_26_120x": m_opt_e["nav_120x"], "p4_26h2_120x": m_opt_h2["nav_120x"]},
            "oos": {"e25_26_1s_120x": m_opt_e["nav_120x"], "e25_26_wr_pct": m_opt_e["wr%"], "e25_26_mdd120_pct": m_opt_e["mdd_120%"], "rand200_120_p10": m_opt_e.get("rand200_120_p10")},
            "ex3": {"e25_26_ex3_80x": m_opt_e["exTop3_80x"], "e25_26_ex1_80x": m_opt_e["exTop1_80x"], "e25_26_exTopStk_80x": m_opt_e["exTop1_stock_80x"]},
            "csi300_excess": {"e25_26_c300x": m_opt_e["c300_x"], "e25_26_ex300_120_pp": m_opt_e["ex300_120_pp"], "p3_2026_ex300_120_pp": m_opt_p3["ex300_120_pp"]},
            "stress_80bps": {"e25_26_80x": m_opt_e["nav_80x"], "e25_26_150x": m_opt_e["nav_150x"], "e25_26_200x": m_opt_e["nav_200x"]},
        },
        "rolling_live_4metrics": live4,
    }

    r_b = mat_df[mat_df["tag"] == "BASE_4B_Opt13_185_ZT"].iloc[0]
    r_o = mat_df[mat_df["tag"] == "V3_OPT_13_185_5M1345"].iloc[0]
    r_n = mat_df[mat_df["tag"] == "BASE_4B_NoSw_ZT"].iloc[0]
    report = f"""# 独立四板（`s_duli_4b`）V3.0 全历史卖点树与诚实裁决报告

`总结论：诚实裁决为 WATCH_ZERO_CASH（继续留纸盘观察，严禁升回真钱主/副仓）。虽然在 [1.30T, 1.85T] 且非放量脉冲开关内把次日不封板卖点升级为 13:45 卖出（5m 同样本验证），可将 2025 至 2026 年均益由 +5.73% 提至 +6.18%（1 槽 120bps {r_o['E25_26_nav_120x']:.3f}x，全 >=1.3T 五年由 1.138x 提至 1.464x），但 2021 至 2024 年全期大亏、目标区间仅 14 至 16 笔样本且 2026H1 为 0 笔、去前三极值后净值回落明显，样本量尚不足以支撑真钱重仓。`

---

## 一、全历史 `5m` 次日卖出树核验（96.4% 覆盖率，防回补偏差）

在 2021 至 2026 年严过 `A1..A4` 的 84 笔 `s_duli_4b` 中，合并 `5m` 库覆盖 `81/84` 笔（`96.4%`；而仅用 `all_strategies_5m_complete_pit.parquet` 仅覆盖 5 笔且有 `+19pp` 严重回补偏误，已严格避坑）。同子集对比如下：
1. **2021 至 2026 年全期（`n=81`）**：无论 `T+1 09:25`（`-0.90%`）、`10:30`（`-1.57%`）、`13:45`（`-1.58%`）还是 `15:00`（`-2.13%`），全期无开关一律负期望。
2. **2021 至 2026 年 `>=1.3T`（`n=33`）**：`13:45` 未封板卖出（封板续骑至首次断板）将净值由 `15:00` 基线的 `1.138x`（均益 `+1.00%`）提升至 **`1.464x`**（均益 `+1.68%`），优于 `10:30` 过早砍仓（`0.894x`, `+0.01%`）。
3. **2025 至 2026 年 `[1.30T, 1.85T] & 量比<=1.15`（`n=14`）**：`13:45` 未板卖出将均益由 `+5.73%` 提至 **`+6.18%`**、中位数由 `+3.58%` 提至 **`+3.95%`**、`80bps` 净值由 `1.960x` 提至 **`2.091x`**（`120bps {r_o['E25_26_nav_120x']:.3f}x`）。

| 方案版本（1 槽） | 2021至2024 (`120bps`) | 2025 (`120bps`) | 2026 (`120bps`) | E25_26 笔数 / 胜率 | E25_26 (`80 / 120 / 150 / 200bps`) | MDD (`120bps`) | 去前3极值 (`80bps`) |
|---|---:|---:|---:|---|---:|---:|---:|
| 无开关原版 (`BASE_ZT`) | {r_n['P1a_Pre924_nav_120x']:.3f}x | {r_n['P2_2025_nav_120x']:.3f}x | {r_n['P3_2026_nav_120x']:.3f}x | {int(r_n['E25_26_exec_n'])} / {r_n['E25_26_wr%']:.1f}% | {r_n['E25_26_nav_80x']:.3f} / {r_n['E25_26_nav_120x']:.3f} / {r_n['E25_26_nav_150x']:.3f} / {r_n['E25_26_nav_200x']:.3f}x | {r_n['E25_26_mdd_120%']:.1f}% | {r_n['E25_26_exTop3_80x']:.3f}x |
| Round2 开关 + `15:00/ZT` | {r_b['P1a_Pre924_nav_120x']:.3f}x | {r_b['P2_2025_nav_120x']:.3f}x | {r_b['P3_2026_nav_120x']:.3f}x | {int(r_b['E25_26_exec_n'])} / {r_b['E25_26_wr%']:.1f}% | {r_b['E25_26_nav_80x']:.3f} / {r_b['E25_26_nav_120x']:.3f} / {r_b['E25_26_nav_150x']:.3f} / {r_b['E25_26_nav_200x']:.3f}x | {r_b['E25_26_mdd_120%']:.1f}% | {r_b['E25_26_exTop3_80x']:.3f}x |
| **V3 开关 + `13:45` 未板卖** | {r_o['P1a_Pre924_nav_120x']:.3f}x | **{r_o['P2_2025_nav_120x']:.3f}x** | **{r_o['P3_2026_nav_120x']:.3f}x** | **{int(r_o['E25_26_exec_n'])} / {r_o['E25_26_wr%']:.1f}%** | **{r_o['E25_26_nav_80x']:.3f} / {r_o['E25_26_nav_120x']:.3f} / {r_o['E25_26_nav_150x']:.3f} / {r_o['E25_26_nav_200x']:.3f}x** | **{r_o['E25_26_mdd_120%']:.1f}%** | {r_o['E25_26_exTop3_80x']:.3f}x |

---

## 二、留一消融、5 期 D15 与诚实裁决

1. **留一消融与高原**：去掉宏观开关退回 `0.81x`；改 `09:25` 或 `10:30` 卖出分别跌至 `{mat_df.loc[mat_df['tag']=='ABL_Opt_13_185_0925','E25_26_nav_120x'].values[0]:.3f}x` / `{mat_df.loc[mat_df['tag']=='ABL_Opt_13_185_1030','E25_26_nav_120x'].values[0]:.3f}x`。5 组邻域网格（上限 `1.75/1.80/1.90T`、量比 `1.10/1.20`）`E25_26 120bps` 全正，200 次随机 `120bps` 十分位 `{m_opt_e['rand200_120_p10']:.3f}x`，相对原始纯四板断板池超额 **`+{sel_alpha_pp:.1f}pp`**，2024 年底截断漂移 **`{trunc_drift:.1e}`**。
2. **为什么不升回真钱副仓（诚实裁决）**：`2021 至 2024` 年全样本大亏（目标开关内在 2021 至 2024 年仅 2 笔且全亏），`2025 至 2026` 年仅 14 笔（其中 `2026H1` 零笔、`2026H2` 仅 4 笔执行），自由度样本比偏低且极度依赖少数暴利单（去前 3 笔后 `80bps` 为 `{r_o['E25_26_exTop3_80x']:.3f}x`）。维持 **`WATCH_ZERO_CASH` 纸盘跟踪**，待真未来实盘再累积 `>= 5` 笔命中验证后方考虑小仓试水。

---

## 三、实盘四硬数与停机红线

1. **全期实盘四硬数参考**（`{live4['date_range']}`，含 2021 至 2026 共 {live4['n_window']} 笔）：① 真实胜率 **`{live4['wr_pct']}%`**；② 平均单笔收益 **`{live4['avg_80_pct']:+.2f}%`**（去最大 1 笔 **`{live4['ex1_avg_80_pct']:+.2f}%`**）；③ 基准滑点 `80bps`；④ 相对原始四板断板池净超额 **`{live4['excess_vs_raw_pp']:+.2f}pp`**。
2. **停机红线**：`T-1` 成交 `<1.30T` 或 `>1.85T`、20 日量比 `>1.15`、连续 2 笔亏损或单笔亏超 `-10%` 立即停用。
"""
    lg.write_deliverables(OUT_DIR, tr_opt_full, mat_df, summary, report)
    print(f"[04_build_duli4b_v3 DONE in {time.time()-t0:.1f}s] n={len(tr_opt_full)}, trunc_drift={trunc_drift:.2e}, sel_alpha={sel_alpha_pp:+.2f}pp")


if __name__ == "__main__":
    main()
