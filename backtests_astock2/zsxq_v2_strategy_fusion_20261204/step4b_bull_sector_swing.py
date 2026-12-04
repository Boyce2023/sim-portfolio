#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Task 4B: Standalone Bull Sector Early Solid Swing Strategy (No Static Fund>=30 Wall)."""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

WORK_DIR = Path(__file__).resolve().parent
if str(WORK_DIR) not in sys.path:
    sys.path.insert(0, str(WORK_DIR))

import fusion_common as fc  # noqa: E402
import step1_bull_sector_early_catch as s1  # noqa: E402

assert "yfinance" not in sys.modules, "D12 VIOLATION"


def build_swing_context(cutoff: str = "2026-12-03") -> dict[str, Any]:
    """Load strictly causal (<= cutoff) stock + sector state + V2 lifecycle matrices."""
    hub = fc.load_stock_hub(cutoff, lo_date="2024-11-01")
    th_sm = s1.compute_sector_state_machine(fc.load_theme_panel(cutoff))
    v2 = pd.read_parquet(
        fc.FS_DIR / "zsxq_v2_event_state_pit.parquet",
        columns=[
            "trade_date", "theme_layer", "theme_id", "eod_avail_flag",
            "lifecycle_state", "F4_21_is_state5_break", "F7_10_flash_hard_cnt_1d", "v2_is_blind_composite",
        ],
        filters=[("trade_date", ">=", "2025-02-13"), ("trade_date", "<=", cutoff)],
    )
    v2 = v2[v2["eod_avail_flag"] == 1].drop(columns=["eod_avail_flag"])
    th = th_sm.merge(v2, on=["trade_date", "theme_layer", "theme_id"], how="left")
    th_el = th[th["n_const"] >= 5].copy()
    th_el["rk_sm"] = th_el.groupby(["trade_date", "theme_layer"])["sm_early_score"].rank(ascending=False, method="first")

    T, N = hub["T"], hub["N"]
    d2i, c2j = hub["d2i"], hub["c2j"]
    K2, KS = len(hub["sw2_list"]), len(hub["sub_ids"])
    sw2_map = {s: i for i, s in enumerate(hub["sw2_list"])}
    sub_map = {s: i for i, s in enumerate(hub["sub_ids"])}

    t1_extra = pd.read_parquet(
        fc.FS_DIR / "stock_flow_chip_pit.parquet",
        columns=["date", "code6", "dist_ma60", "real_free_mcap_yi", "turn_20d_mean"],
        filters=[("date", ">=", "2025-02-13"), ("date", "<=", cutoff)],
    )
    t1_extra["ti"] = t1_extra["date"].map(d2i).fillna(-1).to_numpy(np.int32)
    t1_extra["jj"] = t1_extra["code6"].astype(str).str.zfill(6).map(c2j).fillna(-1).to_numpy(np.int32)
    t1_extra = t1_extra[(t1_extra["ti"] >= 0) & (t1_extra["jj"] >= 0)]

    dist_ma60 = np.full((T, N), np.nan, dtype=np.float32)
    mcap = np.zeros((T, N), dtype=np.float32)
    ti_e, jj_e = t1_extra["ti"].to_numpy(), t1_extra["jj"].to_numpy()
    dist_ma60[ti_e, jj_e] = t1_extra["dist_ma60"].to_numpy(np.float32)
    mcap[ti_e, jj_e] = t1_extra["real_free_mcap_yi"].fillna(0.0).to_numpy(np.float32)

    st_z = pd.read_parquet(
        fc.FS_DIR / "zsxq_stock_pit_features.parquet",
        columns=[
            "trade_date", "code6", "eod_avail_flag", "eod_focused_indep_cnt",
            "eod_price_hike_first_surge", "eod_minutes_z60", "eod_broker_z60", "risk_alert_5d_cnt",
        ],
        filters=[("trade_date", ">=", "2025-02-13"), ("trade_date", "<=", cutoff)],
    )
    st_z = st_z[st_z["eod_avail_flag"] == 1]
    st_rk5 = np.zeros((T, N), dtype=bool)
    st_cat = np.zeros((T, N), dtype=np.float32)
    ti_s = st_z["trade_date"].map(d2i).fillna(-1).to_numpy(np.int32)
    jj_s = st_z["code6"].astype(str).str.zfill(6).map(c2j).fillna(-1).to_numpy(np.int32)
    ok_s = (ti_s >= 0) & (jj_s >= 0)
    st_rk5[ti_s[ok_s], jj_s[ok_s]] = st_z["risk_alert_5d_cnt"].fillna(0).to_numpy()[ok_s] >= 1
    st_cat[ti_s[ok_s], jj_s[ok_s]] = (
        0.05 * (st_z["eod_focused_indep_cnt"].fillna(0).to_numpy() >= 1)
        + 0.10 * (
            (st_z["eod_price_hike_first_surge"].fillna(0).to_numpy() == 1)
            | ((st_z["eod_minutes_z60"].fillna(0).to_numpy() >= 1.5) & (st_z["eod_broker_z60"].fillna(0).to_numpy() >= 1.5))
        )
    )[ok_s]

    def _build_t(layer: str, mp: dict[str, int], K: int) -> dict[str, np.ndarray]:
        top8 = np.zeros((T, K), dtype=bool)
        sm = np.zeros((T, K), dtype=np.float32)
        st5 = np.zeros((T, K), dtype=bool)
        st23 = np.zeros((T, K), dtype=bool)
        v2s = np.zeros((T, K), dtype=np.float32)
        for r in th_el[th_el["theme_layer"] == layer].itertuples(index=False):
            ti = d2i.get(str(r.trade_date))
            ki = mp.get(str(r.theme_id))
            if ti is None or ki is None:
                continue
            clean = (r.zsxq_quadrant not in ("Z_Q3_FakeNoise", "Z_Q4_SpiralBreak")) and (r.sm_state != "OVERHEAT")
            top8[ti, ki] = (r.rk_sm <= 8) and clean
            sm[ti, ki] = float(r.sm_early_score)
            st5[ti, ki] = (r.F4_21_is_state5_break == 1)
            st23[ti, ki] = str(r.lifecycle_state) in ("2_首波扎实爆发", "3_多波强主线中继")
            v2s[ti, ki] = float(r.v2_is_blind_composite) if pd.notna(r.v2_is_blind_composite) else 0.0
        return {"top8": top8, "sm": sm, "st5": st5, "st23": st23, "v2s": v2s}

    amt_yi = hub["amt_yi"]
    amt5 = pd.DataFrame(amt_yi).rolling(5, min_periods=3).mean().to_numpy(np.float32)
    up_day = (hub["ret"] > 0) | (hub["dist_ma5"] > 0)
    sticky10 = pd.DataFrame(up_day.astype(np.float32)).rolling(10, min_periods=5).sum().to_numpy(np.float32)

    return {
        "hub": hub, "dist_ma60": dist_ma60, "mcap": mcap, "st_rk5": st_rk5, "st_cat": st_cat,
        "amt5": amt5, "sticky10": sticky10,
        "sw": _build_t("SW2", sw2_map, K2), "sb": _build_t("SUB_THEME", sub_map, KS),
        "K2": K2, "KS": KS,
    }


def run_swing_sim(
    ctx: dict[str, Any], start_date: str, end_date: str,
    H: int = 15, use_v2: bool = False, fund_ge30: bool = False, trail: bool = False,
    start_offset: int = 0,
) -> dict[str, Any]:
    """Run strictly causal 100% single-slot 30bps simulation for Bull Sector Swing."""
    hub = ctx["hub"]
    d2i, T, K2, KS = hub["d2i"], hub["T"], ctx["K2"], ctx["KS"]
    i0 = max(int(np.searchsorted(hub["dates"], start_date, side="left")), d2i["2025-02-13"])
    i1 = min(int(np.searchsorted(hub["dates"], end_date, side="right")) - 1, T - 1)
    bits = np.uint64(1) << np.arange(KS, dtype=np.uint64)
    c_buy, c_sell = 0.00125, 0.00175
    sw, sb = ctx["sw"], ctx["sb"]
    amt5, sticky10, mcap, dist_ma60 = ctx["amt5"], ctx["sticky10"], ctx["mcap"], ctx["dist_ma60"]
    c3_o, c3_c = hub["c300_o"], hub["c300_c"]

    cash, pos, last_ex = 1.0, None, -999
    pret = np.zeros(i1 - i0 + 1, dtype=np.float64)
    ew_list: list[float] = []
    trades: list[dict[str, Any]] = []
    sig_floor = max(d2i["2025-03-03"], i0 + start_offset)

    for wt, t in enumerate(range(i0, i1 + 1)):
        prev_eq = 1.0 if wt == 0 else (cash if pos is None else pos["sh"] * pos["last_ac"])
        if pos is not None and pos["pending"]:
            m = pos["m"]
            if hub["ht"][t, m] and hub["sellable"][t, m] and np.isfinite(hub["ao"][t, m]) and hub["ao"][t, m] > 0:
                ex_px = float(hub["ao"][t, m])
                proc = pos["sh"] * ex_px * (1.0 - c_sell)
                net_r = float(proc / pos["cb"] - 1.0)
                trades.append({
                    "signal_date": str(hub["cal"][pos["sig_t"]]),
                    "entry_date": str(hub["cal"][pos["ent_t"]]),
                    "exit_date": str(hub["cal"][t]),
                    "code": str(hub["codes"][m]),
                    "ret": net_r, "ret_pct": round(net_r * 100.0, 2),
                    "fund_cnt": int(hub["fund_cnt"][pos["sig_t"], m]),
                    "hold_days": int(t - pos["ent_t"]),
                })
                cash = proc; pos = None; last_ex = t
        if t < i1 and t >= sig_floor:
            vs = amt5[t] / np.maximum(hub["amt20"][t], 0.1)
            ok = (
                hub["ht"][t] & (~hub["is_st"][t]) & (hub["listed_days"][t] >= 60)
                & (~hub["reg_bad"][t]) & (~ctx["st_rk5"][t])
                & (hub["amt20"][t] >= 2.0) & (mcap[t] >= 40.0)
                & (vs >= 1.05) & (vs <= 1.85) & (hub["turn_pct"][t] <= 6.0)
                & (hub["dist_ma20"][t] >= -0.02) & (hub["dist_ma20"][t] <= 0.09)
                & (dist_ma60[t] >= 0.0) & (dist_ma60[t] <= 0.18)
                & (hub["dd20"][t] >= -0.08) & (hub["ret20"][t] >= -0.02) & (hub["ret20"][t] <= 0.18)
                & (sticky10[t] >= 5)
                & hub["buyable"][t + 1] & (hub["op_ret"][t + 1] >= -0.02) & (hub["op_ret"][t + 1] <= 0.045)
            )
            if fund_ge30:
                ok &= (hub["fund_cnt"][t] >= 30)
            js = np.flatnonzero(ok)
            if len(js):
                sw_k = hub["stock_sw2"][t, js]
                has_sw = (sw_k >= 0) & (sw_k < K2)
                sk_s = np.maximum(sw_k, 0)
                mem = (hub["sub_mask"][t, js, None] & bits[None, :]) != 0
                if use_v2:
                    in_sw = np.where(has_sw, sw["top8"][t, sk_s] & (~sw["st5"][t, sk_s]) & sw["st23"][t, sk_s], False)
                    sw_sc = np.where(in_sw, sw["sm"][t, sk_s] + 0.05 * sw["v2s"][t, sk_s], 0.0)
                    sb_m = mem & sb["top8"][t][None, :] & (~sb["st5"][t][None, :]) & sb["st23"][t][None, :]
                    in_sb = sb_m.any(axis=1)
                    sb_sc = np.where(sb_m, sb["sm"][t][None, :] + 0.05 * sb["v2s"][t][None, :], 0.0).max(axis=1)
                else:
                    in_sw = np.where(has_sw, sw["top8"][t, sk_s], False)
                    sw_sc = np.where(in_sw, sw["sm"][t, sk_s], 0.0)
                    sb_m = mem & sb["top8"][t][None, :]
                    in_sb = sb_m.any(axis=1)
                    sb_sc = np.where(sb_m, sb["sm"][t][None, :], 0.0).max(axis=1)
                elig = in_sw | in_sb
                if elig.any():
                    je = js[elig]
                    if t + H <= i1 and np.isfinite(c3_o[t + 1]) and np.isfinite(c3_c[t + H]):
                        ex_v = (hub["ac_ff"][t + H, je].astype(float) / hub["ao"][t + 1, je].astype(float) - 1.0 - fc.COST_BPS) - (c3_c[t + H] / c3_o[t + 1] - 1.0)
                        ex_v = ex_v[np.isfinite(ex_v)]
                        if len(ex_v):
                            ew_list.append(float(np.mean(ex_v)))
                    if pos is None and (t - last_ex >= 1):
                        sec_sc = np.maximum(sw_sc[elig], sb_sc[elig])
                        rk_sec = pd.Series(sec_sc).rank(pct=True).to_numpy()
                        rk_mcap = pd.Series(mcap[t, je]).rank(pct=True).to_numpy()
                        rk_lowext = pd.Series(-dist_ma60[t, je]).rank(pct=True).to_numpy()
                        rk_stk = pd.Series(sticky10[t, je] - 5.0 * np.abs(vs[je] - 1.35)).rank(pct=True).to_numpy()
                        tot_sc = 0.35 * rk_sec + 0.25 * rk_mcap + 0.25 * rk_lowext + 0.15 * rk_stk + ctx["st_cat"][t, je]
                        best_m = int(je[int(np.argmax(tot_sc))])
                        px_e = float(hub["ao"][t + 1, best_m])
                        pos = {"m": best_m, "sig_t": t, "ent_t": t + 1, "px_in": px_e, "cb": cash, "sh": (cash / (1.0 + c_buy)) / px_e, "last_ac": px_e, "pk": 0.0, "pending": False}
                        cash = 0.0
        if pos is not None:
            m = pos["m"]
            cur = float(hub["ac_ff"][t, m]) if hub["ht"][t, m] else pos["last_ac"]
            pos["last_ac"] = cur
            cr = cur / pos["px_in"] - 1.0
            pos["pk"] = max(pos["pk"], cr)
            age = t - pos["ent_t"] + 1
            if not pos["pending"] and t >= pos["ent_t"]:
                if trail and age >= 5 and pos["pk"] >= 0.20 and cr < pos["pk"] - 0.08:
                    pos["pending"] = True
                elif age >= H and not (trail and bool(hub["is_zt"][t, m])):
                    pos["pending"] = True
            end_eq = pos["sh"] * cur
        else:
            end_eq = cash
        pret[wt] = end_eq / max(prev_eq, 1e-12) - 1.0
    if pos is not None:
        m = pos["m"]
        ex_px = float(pos["last_ac"])
        proc = pos["sh"] * ex_px * (1.0 - c_sell)
        net_r = float(proc / pos["cb"] - 1.0)
        trades.append({
            "signal_date": str(hub["cal"][pos["sig_t"]]), "entry_date": str(hub["cal"][pos["ent_t"]]),
            "exit_date": str(hub["cal"][i1]), "code": str(hub["codes"][m]),
            "ret": net_r, "ret_pct": round(net_r * 100.0, 2),
            "fund_cnt": int(hub["fund_cnt"][pos["sig_t"], m]), "hold_days": int(i1 - pos["ent_t"]),
        })
    return {
        "dates": hub["dates"][i0 : i1 + 1], "daily_ret": pret,
        "c300": hub["c300_c"][i0 : i1 + 1], "trades": pd.DataFrame(trades),
        "ew_mean_pct": round(float(np.mean(ew_list) * 100.0), 3) if ew_list else 0.0,
    }


def _calc_metrics(res: dict[str, Any], lo: str, hi: str) -> dict[str, Any]:
    dts = res["dates"]
    m = (dts >= lo) & (dts <= hi)
    r = res["daily_ret"][m]
    c3 = res["c300"][m]
    nav = np.cumprod(1.0 + r)
    mult = float(nav[-1])
    mdd = float(np.min(nav / np.maximum.accumulate(nav) - 1.0) * 100.0)
    yrs = max(len(r) / 242.0, 0.05)
    cagr = (mult ** (1.0 / yrs) - 1.0) * 100.0 if mult > 0 else -100.0
    calmar = round(cagr / abs(mdd), 2) if abs(mdd) > 1e-6 else 0.0
    c3_mult = float(c3[-1] / c3[0]) if (len(c3) >= 2 and np.isfinite(c3[0]) and np.isfinite(c3[-1])) else 1.0
    exc = (mult - c3_mult) * 100.0
    tr = res["trades"]
    if not tr.empty:
        ts = tr[(tr["entry_date"] >= lo) & (tr["entry_date"] <= hi)]
    else:
        ts = tr
    n_t = len(ts)
    if n_t > 0:
        rets = ts["ret"].to_numpy(float)
        wr = float((rets > 0).mean() * 100.0)
        wins, loss = rets[rets > 0], rets[rets <= 0]
        pr = float(wins.mean() / abs(loss.mean())) if (len(wins) and len(loss) and abs(loss.mean()) > 1e-9) else 99.9
        ex3 = float(np.prod(1.0 + np.sort(rets)[:-3])) if n_t > 3 else 1.0
        f_med = float(ts["fund_cnt"].median())
    else:
        wr, pr, ex3, f_med = 0.0, 0.0, 1.0, 0.0
    return {
        "mult": round(mult, 4), "ex3_mult": round(ex3, 4), "mdd_pct": round(mdd, 2),
        "calmar": calmar, "c300_exc_pct": round(exc, 2),
        "n": n_t, "wr_pct": round(wr, 2), "pnl_ratio": round(pr, 2), "fund_med": round(f_med, 1),
    }


def run_step4b(cutoff: str = "2026-12-03", save_outputs: bool = True) -> dict[str, Any]:
    t0 = time.time()
    ctx = build_swing_context(cutoff)
    l45_p = fc.CACHE_DIR / "l45_base_daily_20261202.parquet"
    l45_df = pd.read_parquet(l45_p) if l45_p.exists() else None

    specs = [
        ("Swing_10D_EarlyCore", dict(H=10, use_v2=False, fund_ge30=False, trail=False)),
        ("Swing_15D_EarlyCore", dict(H=15, use_v2=False, fund_ge30=False, trail=False)),
        ("Swing_20D_EarlyCore", dict(H=20, use_v2=False, fund_ge30=False, trail=False)),
        ("Swing_10D_V2Stage23", dict(H=10, use_v2=True, fund_ge30=False, trail=False)),
        ("Swing_15D_V2Stage23", dict(H=15, use_v2=True, fund_ge30=False, trail=False)),
        ("Swing_20D_V2Stage23", dict(H=20, use_v2=True, fund_ge30=False, trail=False)),
        ("Swing_15D_Trail", dict(H=15, use_v2=False, fund_ge30=False, trail=True)),
        ("Swing_20D_FundGe30_Abl", dict(H=20, use_v2=False, fund_ge30=True, trail=False)),
    ]

    rows = []
    trades_map: dict[str, pd.DataFrame] = {}
    for vid, kw in specs:
        r_is = run_swing_sim(ctx, fc.IS_LO, fc.IS_HI, **kw)
        m_is = _calc_metrics(r_is, fc.IS_LO, fc.IS_HI)
        r_full = run_swing_sim(ctx, fc.IS_LO, cutoff, **kw)
        m_full = _calc_metrics(r_full, fc.IS_LO, cutoff)
        trades_map[vid] = r_full["trades"]

        row_d: dict[str, Any] = {
            "vid": vid, "H": kw["H"], "use_v2": int(kw["use_v2"]), "fund_ge30": int(kw["fund_ge30"]),
            "is_mult": m_is["mult"], "is_mdd_pct": m_is["mdd_pct"], "is_wr_pct": m_is["wr_pct"],
            "is_n": m_is["n"], "is_ew_pct": r_is["ew_mean_pct"], "is_fund_med": m_is["fund_med"],
        }
        if cutoff > fc.IS_HI:
            r_oos = run_swing_sim(ctx, fc.OOS_LO, cutoff, **kw)
            m_oos = _calc_metrics(r_oos, fc.OOS_LO, cutoff)
            # 5-phase mean/median across start_offset=0,3,6,9,12 to eliminate single-slot phase coincidence
            ph_mults = [
                _calc_metrics(run_swing_sim(ctx, fc.OOS_LO, cutoff, start_offset=off, **kw), fc.OOS_LO, cutoff)["mult"]
                for off in (0, 3, 6, 9, 12)
            ]
            corr_full, corr_oos, blend_mult, blend_mdd = np.nan, np.nan, np.nan, np.nan
            if l45_df is not None:
                df_sw = pd.DataFrame({"trade_date": [str(x) for x in r_full["dates"]], "sw_ret": r_full["daily_ret"]})
                mj = l45_df.merge(df_sw, on="trade_date", how="inner")
                corr_full = round(float(mj["l45_daily_ret"].corr(mj["sw_ret"])), 3)
                mj_o = mj[mj["trade_date"] >= fc.OOS_LO]
                corr_oos = round(float(mj_o["l45_daily_ret"].corr(mj_o["sw_ret"])), 3)
                bl = 0.5 * mj["l45_daily_ret"].to_numpy() + 0.5 * mj["sw_ret"].to_numpy()
                bnav = np.cumprod(1.0 + bl)
                blend_mult = round(float(bnav[-1]), 4)
                blend_mdd = round(float(np.min(bnav / np.maximum.accumulate(bnav) - 1.0) * 100.0), 2)
            row_d.update({
                "oos_mult": m_oos["mult"], "oos_5ph_mean": round(float(np.mean(ph_mults)), 4),
                "oos_5ph_med": round(float(np.median(ph_mults)), 4),
                "oos_ex3": m_oos["ex3_mult"], "oos_mdd_pct": m_oos["mdd_pct"],
                "oos_calmar": m_oos["calmar"], "oos_wr_pct": m_oos["wr_pct"], "oos_pnl_ratio": m_oos["pnl_ratio"],
                "oos_n": m_oos["n"], "oos_c300_exc_pct": m_oos["c300_exc_pct"], "oos_ew_pct": r_oos["ew_mean_pct"],
                "oos_fund_med": m_oos["fund_med"],
                "full_mult": m_full["mult"], "full_mdd_pct": m_full["mdd_pct"], "full_calmar": m_full["calmar"],
                "full_c300_exc_pct": m_full["c300_exc_pct"],
                "corr_l45_full": corr_full, "corr_l45_oos": corr_oos,
                "blend50_full_mult": blend_mult, "blend50_full_mdd_pct": blend_mdd,
            })
        rows.append(row_d)

    df_out = pd.DataFrame(rows)
    if save_outputs:
        df_out.to_csv(WORK_DIR / "standalone_sector_swing.csv", index=False)
        if cutoff > fc.IS_HI and "Swing_15D_EarlyCore" in trades_map:
            trades_map["Swing_15D_EarlyCore"].to_csv(fc.CACHE_DIR / "swing_15d_trades.csv", index=False)
            trades_map["Swing_20D_V2Stage23"].to_csv(fc.CACHE_DIR / "swing_20d_v2_trades.csv", index=False)
    return {"swing_df": df_out, "trades_map": trades_map, "elapsed": round(time.time() - t0, 2)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cutoff", default="2026-12-03")
    args = ap.parse_args()
    res = run_step4b(args.cutoff, save_outputs=True)
    print(f"=== TASK 4B STANDALONE BULL SECTOR SWING ({res['elapsed']}s) ===")
    print(res["swing_df"].to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
