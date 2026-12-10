#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step4_h10_tail_seal_pitfall.py — H10: 5Y full-market & S4.3 tail-seal (first_seal_hhmm & seal_ratio) audit."""
from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

CUR = Path(__file__).resolve().parent
if str(CUR) not in sys.path:
    sys.path.insert(0, str(CUR))

import _w3b_lib as w3  # noqa: E402
import step3_h9_height_breakout as h9_mod  # noqa: E402


def build_market_relay_pool(sfc: pd.DataFrame, hs_map: dict[str, float]) -> pd.DataFrame:
    """Build 5Y PIT relay trades for all 10cm (streak 1..5+) & 20cm prior-day ZT stocks."""
    cal = sorted(sfc["date"].unique())
    prev_map = {cal[i]: cal[i - 1] for i in range(1, len(cal))}
    sfc = sfc.sort_values(["code6", "date"], kind="mergesort").reset_index(drop=True)

    # Vectorize T-1 alignment within code6, then simulate causal T+1 close & ZT-ride only on ZT-next-day open candidates
    same_c = sfc["code6"] == sfc["code6"].shift(1)
    sfc["p_date"] = np.where(same_c, sfc["date"].shift(1), None)
    sfc["p_zt"] = np.where(same_c, sfc["is_zt"].shift(1).fillna(False), False).astype(bool)
    sfc["p_st"] = np.where(same_c, sfc["is_st"].shift(1).fillna(False), False).astype(bool)
    sfc["p_stk"] = np.where(same_c, sfc["streak"].shift(1).fillna(0), 0).astype(int)
    sfc["p_fsh"] = np.where(same_c, pd.to_numeric(sfc["first_seal_hhmm"].shift(1), errors="coerce"), np.nan)
    sfc["p_sr"] = np.where(same_c, pd.to_numeric(sfc["seal_ratio"].shift(1), errors="coerce"), np.nan)
    sfc["p_amt"] = np.where(same_c, sfc["amt_yi"].shift(1), np.nan)

    is_20 = sfc["code6"].str.startswith(("300", "301", "688", "689"))
    is_10 = sfc["mkt"].isin(["SH10", "SZ10"])
    elig_mask = (
        (is_10 | is_20)
        & sfc["p_zt"]
        & (~sfc["p_st"])
        & (~sfc["is_st"].astype(bool))
        & (~sfc["is_yizi"].astype(bool))
        & (sfc["listed_days"] > 10)
        & (sfc["open"] > 0)
        & (sfc["p_date"] == sfc["date"].map(prev_map))
    )
    need_codes = set(sfc.loc[elig_mask, "code6"].unique())
    sfc["elig"] = elig_mask
    sub = sfc[sfc["code6"].isin(need_codes)].copy()

    # Recompute exact causal exits per code6
    rows: list[dict[str, Any]] = []
    for c6, g in sub.groupby("code6", sort=False):
        g = g.reset_index(drop=True)
        dts = g["date"].to_numpy()
        op = g["open"].to_numpy(float)
        hi = g["high"].to_numpy(float)
        cl = g["close"].to_numpy(float)
        pc = g["pre_close"].to_numpy(float)
        qf = np.where(np.isfinite(g["qfq_factor"].to_numpy(float)) & (g["qfq_factor"].to_numpy(float) > 0), g["qfq_factor"].to_numpy(float), 1.0)
        zt = g["is_zt"].to_numpy(bool)
        dt_a = g["is_dt"].to_numpy(bool)
        lim = 0.20 if str(c6).startswith(("300", "301", "688", "689")) else 0.10
        yz_dt = dt_a & (hi <= np.round(pc * (1.0 - lim), 2) + 0.011)
        g_dict = {"dates": dts, "open": op, "close": cl, "qfq": qf, "is_zt": zt, "is_dt": dt_a, "is_yizi_dt": yz_dt}

        el_idx = np.where(g["elig"].to_numpy(bool))[0]
        p_dates = g["p_date"].to_numpy()
        p_stks = g["p_stk"].to_numpy(int)
        p_fshs = g["p_fsh"].to_numpy(float)
        p_srs = g["p_sr"].to_numpy(float)
        p_amts = g["p_amt"].to_numpy(float)
        or_arr = g["open_ret"].to_numpy(float)
        board_cls = "20cm" if str(c6).startswith(("300", "301", "688", "689")) else "10cm"
        n = len(dts)
        for i in el_idx:
            if i + 1 >= n:
                continue
            ex1 = h9_mod.sim_trade_from_sfc(g_dict, int(i), float(op[i]), "t1_close")
            exz = h9_mod.sim_trade_from_sfc(g_dict, int(i), float(op[i]), "zt_ride")
            if not ex1["ok"]:
                continue
            sd = str(p_dates[i])
            hb = hs_map.get(sd, 0.0)
            he1 = hs_map.get(ex1["exit_date"], 0.0)
            hez = hs_map.get(exz.get("exit_date", ""), 0.0)
            rows.append({
                "sig_date": sd, "buy_date": str(dts[i]), "code6": c6, "board": board_cls,
                "sig_streak": int(p_stks[i]), "fsh": float(p_fshs[i]) if np.isfinite(p_fshs[i]) else np.nan,
                "seal_ratio": float(p_srs[i]) if np.isfinite(p_srs[i]) else np.nan,
                "amt_t1": float(p_amts[i]) if np.isfinite(p_amts[i]) else np.nan,
                "open_ret%": float(or_arr[i] * 100.0) if np.isfinite(or_arr[i]) else np.nan,
                "ret_t1": ex1["raw_ret"], "ret_ztr": exz.get("raw_ret", np.nan),
                "hs_t1": (he1 / hb - 1.0) if (hb > 0 and he1 > 0) else 0.0,
                "hs_ztr": (hez / hb - 1.0) if (hb > 0 and hez > 0) else 0.0,
            })
    return pd.DataFrame(rows)


def run_h10() -> None:
    t0 = time.time()
    sfc = pd.read_parquet(
        w3.SFC_PQ,
        columns=["date", "code6", "mkt", "is_st", "listed_days", "open", "high", "close", "pre_close",
                 "qfq_factor", "open_ret", "amt_yi", "is_zt", "is_yizi", "is_dt", "streak", "first_seal_hhmm", "seal_ratio"],
    )
    sfc["date"] = sfc["date"].astype(str).str[:10]
    sfc["code6"] = sfc["code6"].astype(str).str.zfill(6)
    hs_map, _, _ = w3.hdc.load_hs300_nav()

    pool = build_market_relay_pool(sfc, hs_map)
    pool.to_parquet(w3.CACHE_DIR / "h10_mkt_relay_5y.parquet", index=False)

    periods = [
        ("P1_21_24", "2021-01-01", "2024-12-31"),
        ("P2_2025", "2025-01-01", "2025-12-31"),
        ("P3_26_0109", "2026-01-01", "2026-09-30"),
        ("P4_26_1015p", "2026-10-15", "2026-12-08"),
        ("ALL_5Y", "2021-01-01", "2026-12-08"),
    ]
    sub_pools = [
        ("10cm_2to5B", (pool["board"] == "10cm") & pool["sig_streak"].between(2, 5)),
        ("10cm_1B", (pool["board"] == "10cm") & (pool["sig_streak"] == 1)),
        ("20cm_ZT", (pool["board"] == "20cm")),
    ]
    gates = [
        ("ALL", pd.Series(True, index=pool.index)),
        ("FSH_lt1000", pool["fsh"] < 1000),
        ("FSH_1000_1359", pool["fsh"].between(1000, 1359)),
        ("FSH_lt1400", pool["fsh"] < 1400),
        ("FSH_ge1400", pool["fsh"] >= 1400),
        ("FSH_ge1430", pool["fsh"] >= 1430),
        ("FSH_ge1445", pool["fsh"] >= 1445),
        ("SR_lt005", pool["seal_ratio"] < 0.05),
        ("SR_lt010", pool["seal_ratio"] < 0.10),
        ("SR_ge010", pool["seal_ratio"] >= 0.10),
        ("FSH1400_SR_lt010", (pool["fsh"] >= 1400) & (pool["seal_ratio"] < 0.10)),
        ("FSH1430_SR_lt010", (pool["fsh"] >= 1430) & (pool["seal_ratio"] < 0.10)),
        ("FSH1430_SR_lt005", (pool["fsh"] >= 1430) & (pool["seal_ratio"] < 0.05)),
        ("FSH1445_SR_lt010", (pool["fsh"] >= 1445) & (pool["seal_ratio"] < 0.10)),
        ("FSH1430_SR_ge010", (pool["fsh"] >= 1430) & (pool["seal_ratio"] >= 0.10)),
    ]
    mkt_rows = []
    for sp_nm, sp_m in sub_pools:
        for g_nm, g_m in gates:
            for p_nm, lo, hi in periods:
                sub = pool[sp_m & g_m & (pool["buy_date"] >= lo) & (pool["buy_date"] <= hi)]
                for rc, hsc, ex_nm in [("ret_t1", "hs_t1", "T1_Close"), ("ret_ztr", "hs_ztr", "ZT_Ride")]:
                    st80 = w3.calc_pool_stats(sub, rc, hsc, 0.0080)
                    st30 = w3.calc_pool_stats(sub, rc, hsc, 0.0030)
                    st80["avg30%"] = st30["avg%"]
                    st80.update({"pool": sp_nm, "gate": g_nm, "exit": ex_nm, "period": p_nm})
                    mkt_rows.append(st80)
    pd.DataFrame(mkt_rows).to_csv(w3.OUT_DIR / "h10_mkt_tail_seal_5y.csv", index=False)

    # Part B: All 10 offensive strategies (unified_all11 5Y + S4.3+W1 2Y)
    fsh_lu = sfc[["date", "code6", "first_seal_hhmm", "seal_ratio", "is_zt"]].rename(columns={"date": "sig_date", "is_zt": "sig_is_zt"})
    uni = pd.read_parquet(w3.ABN_DIR / "unified_all11_with_abn.parquet")
    uni["sig_date"] = uni["sig_date"].astype(str).str[:10]
    uni["code6"] = uni["code6"].astype(str).str.zfill(6)
    uni = uni.merge(fsh_lu, on=["sig_date", "code6"], how="left")
    uni["fsh"] = pd.to_numeric(uni["first_seal_hhmm"], errors="coerce")

    strat_rows = []
    for stg in sorted(uni["strategy"].unique()):
        u_s = uni[uni["strategy"] == stg]
        for gnm, cond in [
            ("ALL", pd.Series(True, index=u_s.index)),
            ("FSH_lt1400", u_s["fsh"].fillna(0) < 1400),
            ("FSH_ge1400", u_s["fsh"].fillna(0) >= 1400),
            ("FSH_ge1430", u_s["fsh"].fillna(0) >= 1430),
            ("FSH_ge1445", u_s["fsh"].fillna(0) >= 1445),
            ("FSH1400_SR_lt010", (u_s["fsh"].fillna(0) >= 1400) & (u_s["seal_ratio"].fillna(99) < 0.10)),
            ("FSH1430_SR_lt010", (u_s["fsh"].fillna(0) >= 1430) & (u_s["seal_ratio"].fillna(99) < 0.10)),
            ("FSH1430_SR_lt005", (u_s["fsh"].fillna(0) >= 1430) & (u_s["seal_ratio"].fillna(99) < 0.05)),
        ]:
            ss = u_s[cond]
            r = ss["ret_80"].to_numpy(float) if not ss.empty else np.array([])
            strat_rows.append({
                "strategy": stg, "gate": gnm, "n": len(r),
                "wr80%": round(float((r > 0).mean() * 100), 1) if len(r) else 0.0,
                "avg80%": round(float(r.mean() * 100), 2) if len(r) else 0.0,
                "bl7%": round(float((r <= -0.07).mean() * 100), 1) if len(r) else 0.0,
                "nav80_x": round(float(np.prod(1.0 + r)), 2) if len(r) else 1.0,
            })
    pd.DataFrame(strat_rows).to_csv(w3.OUT_DIR / "h10_unified_all11_by_seal.csv", index=False)

    # Test S4.3+W1 ablation vetoing tail-sealed signals
    bundle = w3.w2c.load_s43_base_bundle()
    s43_rows, s43_diffs = [], []
    for scope in ("w1_9", "w1_t0"):
        b30, b80, bp = bundle[scope]
        rk = w3.s2b.make_custom_rank_key(bp, "s4_default", None)
        b30_m = b30.merge(fsh_lu, on=["sig_date", "code6"], how="left")
        b80_m = b80.merge(fsh_lu, on=["sig_date", "code6"], how="left")
        b30_m["fsh"] = pd.to_numeric(b30_m["first_seal_hhmm"], errors="coerce")
        b80_m["fsh"] = pd.to_numeric(b80_m["first_seal_hhmm"], errors="coerce")

        r0_30, r0_80 = w3.s2b.run_9strat_slot_sim(bundle["assets"], b30_m, b80_m, rk, "2025-01-02", "2026-12-03")
        s43_rows.append(w3.eval_s43_curve_ext(r0_30, r0_80, scope, "00_BASE"))
        base_keys = {(r.buy_date, r.sid, r.code6): (r.name, round(r.net_ret * 100, 2)) for r in r0_80["tdf"].itertuples(index=False)}

        def _veto(df_x: pd.DataFrame, mode: str) -> pd.Series:
            is_10 = df_x["sid"].isin(["s_1to2", "s_2to3", "s_3to4", "s_4to5", "s_5ban"])
            is_20 = df_x["sid"].isin(["s_20cm_l1_lowopen", "s_20cm_l2_inst", "s_20cm_l4_v11", "s_duli_20cm"])
            fsh = df_x["fsh"].fillna(0)
            sr = df_x["seal_ratio"].fillna(99.0)
            if mode == "VetoAll_ge1430":
                return (is_10 | is_20) & (fsh >= 1430)
            if mode == "VetoAll_ge1400":
                return (is_10 | is_20) & (fsh >= 1400)
            if mode == "VetoAll_ge1430_SR010":
                return (is_10 | is_20) & (fsh >= 1430) & (sr < 0.10)
            if mode == "VetoAll_ge1400_SR010":
                return (is_10 | is_20) & (fsh >= 1400) & (sr < 0.10)
            if mode == "Veto20cm_ge1430":
                return is_20 & (fsh >= 1430)
            if mode == "Veto20cm_ge1430_SR010":
                return is_20 & (fsh >= 1430) & (sr < 0.10)
            if mode == "Veto10cm_ge1400":
                return is_10 & (fsh >= 1400)
            return pd.Series(False, index=df_x.index)

        for vnm in ("VetoAll_ge1400", "VetoAll_ge1430", "VetoAll_ge1400_SR010", "VetoAll_ge1430_SR010", "Veto20cm_ge1430", "Veto20cm_ge1430_SR010", "Veto10cm_ge1400"):
            m30, m80 = _veto(b30_m, vnm), _veto(b80_m, vnm)
            r30, r80 = w3.s2b.run_9strat_slot_sim(bundle["assets"], b30_m[~m30].copy(), b80_m[~m80].copy(), rk, "2025-01-02", "2026-12-03")
            ck = {(r.buy_date, r.sid, r.code6): (r.name, round(r.net_ret * 100, 2)) for r in r80["tdf"].itertuples(index=False)}
            dr, ad = sorted(set(base_keys) - set(ck)), sorted(set(ck) - set(base_keys))
            s43_rows.append(w3.eval_s43_curve_ext(r30, r80, scope, vnm, {"blk_cands": int(m80[b80_m["buy_date"] >= "2025-01-02"].sum()), "drop_n": len(dr), "add_n": len(ad)}))
            for k in dr:
                s43_diffs.append({"scope": scope, "scheme": vnm, "act": "DROP", "buy_date": k[0], "sid": k[1], "code6": k[2], "name": base_keys[k][0], "ret80%": base_keys[k][1]})
            for k in ad:
                s43_diffs.append({"scope": scope, "scheme": vnm, "act": "ADD", "buy_date": k[0], "sid": k[1], "code6": k[2], "name": ck[k][0], "ret80%": ck[k][1]})
    pd.DataFrame(s43_rows).to_csv(w3.OUT_DIR / "h10_s43_veto_results.csv", index=False)
    pd.DataFrame(s43_diffs).to_csv(w3.OUT_DIR / "h10_s43_veto_diffs.csv", index=False)
    print(f"[H10 DONE in {time.time()-t0:.1f}s]")


if __name__ == "__main__":
    run_h10()
