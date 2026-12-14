#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""audit_pit_and_5m_integrity.py — Red-team PIT, notice timestamp, 5m price & parity audit."""
from __future__ import annotations

import datetime, json, pickle, sys
from pathlib import Path

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
RELAY = SIM / "backtests_astock/rd_cross_ladder_relay_20261214"
CUR = Path(__file__).resolve().parent
sys.path.insert(0, str(SIM / "scripts"))
import fast_2to3_today as f23  # noqa: E402


def main() -> None:
    res = json.loads((RELAY / "relay_buy_sell_results.json").read_text(encoding="utf-8"))
    pkg = pickle.load(open(RELAY / "_cache/relay_master.pkl", "rb"))
    df12, df23, df34 = pkg["df12"], pkg["df23"], pkg["df34"]
    diffs_12 = pd.DataFrame(res["candidate_trade_diffs"]["1to2_L2b_TRUEDEF_0935_WK"])
    diffs_34 = pd.DataFrame(res["candidate_trade_diffs"]["3to4_L3_DEFECT_1030_VWAP"])

    # 1. Audit exact tox_90d timestamps from raw pit_reg_tox_notices_5y_complete.parquet
    df_tox = pd.read_parquet(SIM / "data/pit_reg_tox_notices_5y_complete.parquet")
    df_tox["c6"] = df_tox["sec_code"].astype(str).str.zfill(6)
    df_tox["pdt"] = df_tox["pub_datetime_cst"].astype(str)
    df_tox = df_tox[df_tox["title"].astype(str).str.contains(f23.TOX_RE)].copy()
    tox_by_c6 = {c: g[["pdt", "title"]].to_dict("records") for c, g in df_tox.groupby("c6")}

    # Raw 2to3 clean parquet to check rr["has_tox_90d"]
    raw23 = pd.read_parquet(SIM / "backtests_astock/clean_2to3_v10_20261117/data_pit/clean_2to3_5y.parquet")
    raw23["buy_date"] = raw23["buy_date"].astype(str).str[:10]
    raw23["code"] = raw23["code"].astype(str).str.zfill(6)
    r23_lu = {(r["buy_date"], r["code"]): bool(r["has_tox_90d"]) for r in raw23[["buy_date", "code", "has_tox_90d"]].to_dict("records")}

    # Raw 5m parquet & SFC for all 20 1to2 trades + 3 3to4 trades
    chk_codes = sorted(set(diffs_12["c6"].astype(str).str.zfill(6)) | set(diffs_34["c6"].astype(str).str.zfill(6)))
    m5 = pd.read_parquet(SIM / "data/all_strategies_5m_complete_pit.parquet", filters=[("c6", "in", chk_codes)])
    m5["date"] = m5["date"].astype(str).str[:10]
    m5["c6"] = m5["c6"].astype(str).str.zfill(6)
    m5_lu = {(c, d): g.set_index("hhmm_int") for (c, d), g in m5.groupby(["c6", "date"])}

    sfc = pd.read_parquet(
        SIM / "data/feature_store/stock_flow_chip_pit.parquet",
        columns=["date", "code6", "open", "high", "low", "close", "pre_close", "adj_close", "is_zt", "is_dt"],
        filters=[("code6", "in", chk_codes)],
    )
    sfc["date"] = sfc["date"].astype(str).str[:10]
    sfc["code6"] = sfc["code6"].astype(str).str.zfill(6)
    sfc_lu = {(r["date"], r["code6"]): r for r in sfc.to_dict("records")}

    audit_12 = []
    for r in diffs_12.itertuples(index=False):
        c6, t0, t1 = str(r.c6).zfill(6), str(r.dt)[:10], str(r.t1_dt)[:10]
        d90_lo = f"{(datetime.date.fromisoformat(t1) - datetime.timedelta(days=90)).isoformat()} 00:00:00"
        hits_t1 = [x for x in tox_by_c6.get(c6, []) if d90_lo <= x["pdt"] < f"{t1} 09:25:00"]
        hits_t0 = [x for x in tox_by_c6.get(c6, []) if d90_lo <= x["pdt"] < f"{t0} 09:25:00"]
        hits_leak = [x for x in tox_by_c6.get(c6, []) if f"{t1} 09:25:00" <= x["pdt"] <= f"{t1} 23:59:59"]
        rr_flag = r23_lu.get((t1, c6), None)
        s0, s1 = sfc_lu.get((t0, c6), {}), sfc_lu.get((t1, c6), {})
        b5 = m5_lu.get((c6, t1))
        has_5m = b5 is not None and (935 in b5.index) and (940 in b5.index)
        dt_px = round(float(s1.get("pre_close", 0.0)) * 0.90 + 1e-9, 2)
        zt_px = round(float(s1.get("pre_close", 0.0)) * 1.10 + 1e-9, 2)
        o940 = float(b5.loc[940, "open"]) if has_5m else np.nan
        c935 = float(b5.loc[935, "close"]) if has_5m else np.nan
        sellable_940 = bool(np.isfinite(o940) and o940 > dt_px + 0.005)
        sealed_935 = bool(np.isfinite(c935) and c935 >= zt_px - 0.01)
        # Recompute var_ret80 independently using df12 buy_px
        m12 = df12[(df12["dt"] == t0) & (df12["c6"] == c6)].iloc[0]
        adj0 = float(s0["adj_close"]) / float(s0["close"])
        adj1 = float(s1["adj_close"]) / float(s1["close"])
        indep_ret = ((o940 * adj1) / (float(m12["buy_px"]) * adj0)) * (1.0 - 0.0080) - 1.0 if has_5m else np.nan
        ret_err = abs(indep_ret - float(r.var_ret80)) if np.isfinite(indep_ret) else np.nan
        audit_12.append({
            "dt": t0, "t1": t1, "c6": c6, "name": r.name, "pk12": bool(r.is_picked),
            "tox_pit_t1": len(hits_t1), "tox_pit_t0": len(hits_t0), "tox_t1_post0925": len(hits_leak),
            "rr_tox": rr_flag, "latest_pdt": max((x["pdt"] for x in hits_t1), default="NONE"),
            "has_5m": has_5m, "sell_940": sellable_940, "seal_935": sealed_935,
            "o940": round(o940, 2) if np.isfinite(o940) else -1, "dt_px": dt_px,
            "var_ret": float(r.var_ret80), "indep_ret": round(indep_ret, 4) if np.isfinite(indep_ret) else -9,
            "ret_err": round(ret_err, 5) if np.isfinite(ret_err) else -1,
            "delta_pp": round((float(r.var_ret80) - float(r.base_ret80)) * 100.0, 2),
        })
    adf = pd.DataFrame(audit_12)
    print("=== AUDIT 1to2 L2b_TRUEDEF_0935_WK (20 trades) ===")
    print(adf[["dt", "c6", "name", "pk12", "tox_pit_t1", "tox_pit_t0", "tox_t1_post0925", "has_5m", "sell_940", "seal_935", "ret_err", "delta_pp"]].to_string(index=False))
    print(f"SUMMARY: zero_pit_tox={int((adf['tox_pit_t1']==0).sum())}, t0_known={int((adf['tox_pit_t0']>0).sum())}/20, t1_only_new={int(((adf['tox_pit_t1']>0)&(adf['tox_pit_t0']==0)).sum())}, max_ret_err={adf['ret_err'].max():.5f}, all_sellable_940={bool(adf['sell_940'].all())}, any_sealed_935={bool(adf['seal_935'].any())}")

    # 2. Check why 1to2 W2A (252.90x) vs Relay Sim Base (227.91x) differs
    sys.path.insert(0, str(RELAY))
    import _relay_sim as rsim
    mism = []
    for r in df12[df12["is_picked"]].to_dict("records"):
        sim_b = rsim.sim_10cm_with_relay(r, "1to2", pkg, None, fee_rt=0.0080)
        d = abs(sim_b["net_ret"] - float(r["net_ret_080"]))
        if d > 1e-4:
            mism.append({"dt": r["dt"], "c6": r["c6"], "name": r["name"], "w2a_ret": round(float(r["net_ret_080"]), 4), "sim_ret": round(sim_b["net_ret"], 4), "w2a_ed": r["exit_dt"], "sim_ed": sim_b["exit_dt"], "w2a_eh": r["exit_hhmm"], "sim_eh": sim_b["exit_hhmm"], "rsn": sim_b["exit_reason"]})
    print(f"\n=== 1to2 W2A vs RelaySim BASE PARITY MISMATCHES (n={len(mism)}) ===")
    if mism:
        print(pd.DataFrame(mism).to_string(index=False))

    # 3. Check 3to4 L3_DEFECT_1030_VWAP 3 trades
    print("\n=== AUDIT 3to4 L3_DEFECT_1030_VWAP (3 trades) ===")
    for r in diffs_34.itertuples(index=False):
        c6, t0, t1 = str(r.c6).zfill(6), str(r.dt)[:10], str(r.t1_dt)[:10]
        m34 = df34[(df34["dt"] == t0) & (df34["c6"] == c6)].iloc[0]
        print(f"  {t0}->{t1} {c6} {r.name}: veto_fund={m34.get('nxt_veto_fund')} tox={m34.get('nxt_tox_90d')} reg={m34.get('nxt_reg_10d')} blown={m34.get('nxt_blown_pm')} a1_a4={m34.get('nxt_a1_a4')} base={r.base_ret80:+.4f} var={r.var_ret80:+.4f}")

    adf.to_csv(CUR / "pit_5m_audit_1to2_20trades.csv", index=False)


if __name__ == "__main__":
    main()
