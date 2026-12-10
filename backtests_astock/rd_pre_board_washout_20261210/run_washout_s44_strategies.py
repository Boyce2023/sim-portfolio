#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""run_washout_s44_strategies.py — Exact Overlay Audit of Pre-Board-1 Washout Across ALL 12 Active S4.4 Strategies."""
from __future__ import annotations
import json, os, pickle, sys, time
from pathlib import Path
import numpy as np
import pandas as pd

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

SIM = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio")
W5B = SIM / "backtests_astock/rd_s44_marathon_20261209/wave5b_forward_mirror_audit"
W4A = SIM / "backtests_astock/rd_s44_marathon_20261209/wave4a_s44_final_showdown"
OUT = SIM / "backtests_astock/rd_pre_board_washout_20261210"
OUT.mkdir(parents=True, exist_ok=True)
for p in (W5B, W4A):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import _fm_pit_audit as pa
import _w4a_builder as wb
import run_wave5b_audit as w5


def build_d0_lookup() -> dict[tuple[str, str], dict]:
    """For every (date, code6) in SFC, precompute D0 before wave's Board 1 AND T-1 washout metrics."""
    cols = ["date", "code6", "open", "low", "close", "pre_close", "ret", "is_zt", "is_dt", "streak", "zt_cnt_20d"]
    sfc = pd.read_parquet(SIM / "data/feature_store/stock_flow_chip_pit.parquet", columns=cols)
    sfc["date"] = sfc["date"].astype(str).str[:10]
    sfc["code6"] = sfc["code6"].astype(str).str.zfill(6)
    sfc = sfc.sort_values(["code6", "date"], kind="mergesort")
    lu: dict[tuple[str, str], dict] = {}
    for c6, g in sfc.groupby("code6", sort=False):
        dts = g["date"].tolist()
        pc = g["pre_close"].to_numpy(float)
        lo = g["low"].to_numpy(float)
        ret = g["ret"].fillna(0.0).to_numpy(float)
        is_zt = g["is_zt"].fillna(False).to_numpy(bool)
        is_dt = g["is_dt"].fillna(False).to_numpy(bool)
        stk = g["streak"].fillna(0).to_numpy(int)
        zt20 = g["zt_cnt_20d"].fillna(0).to_numpy(int)
        low_r = np.where(pc > 0, lo / pc - 1.0, 0.0)
        last_zt_i = -999
        for i in range(1, len(dts)):
            if is_zt[i - 1]:
                last_zt_i = i - 1
            # On buy_date = dts[i], signal day is s = i - 1
            s = i - 1
            if dts[i] < "2021-01-01":
                continue
            # Find wave's Board 1: if s is ZT -> b1 = s - (stk[s]-1); else use last_zt_i (within 10d)
            if is_zt[s] and stk[s] >= 1:
                b1 = s - (int(stk[s]) - 1)
                w_k = int(stk[s])
            elif last_zt_i >= 0 and (s - last_zt_i) <= 10 and stk[last_zt_i] >= 1:
                b1 = last_zt_i - (int(stk[last_zt_i]) - 1)
                w_k = int(stk[last_zt_i])
            else:
                b1 = -1
                w_k = 0
            d0 = b1 - 1 if b1 >= 1 else -1
            lu[(dts[i], c6)] = {
                "d0_ok": d0 >= 0,
                "d0_ret": float(ret[d0]) if d0 >= 0 else np.nan,
                "d0_low": float(low_r[d0]) if d0 >= 0 else np.nan,
                "d0_is_dt": bool(is_dt[d0]) if d0 >= 0 else False,
                "d0_zt20": int(zt20[d0]) if d0 >= 0 else 0,
                "t1_ret": float(ret[s]),
                "t1_low": float(low_r[s]),
                "t1_is_zt": bool(is_zt[s]),
                "wave_k": w_k,
            }
    return lu


def summarize_group(sub: pd.DataFrame, lbl: str) -> dict:
    if sub.empty:
        return {"label": lbl, "n": 0}
    r = sub["net_ret"].to_numpy(float) * 100.0
    w, l = r[r > 0], r[r <= 0]
    plr = float(w.mean() / abs(l.mean())) if len(w) and len(l) else (99.0 if len(w) else 0.0)
    g_day = sub.groupby("buy_date")["net_ret"].mean() * 100.0
    return {
        "label": lbl, "n": len(r), "wr%": round(float((r > 0).mean() * 100.0), 1),
        "avg%": round(float(r.mean()), 2), "dew%": round(float(g_day.mean()), 2),
        "plr": round(plr, 2), "bl7%": round(float((r <= -7.0).mean() * 100.0), 1),
        "nav80x": round(float(np.prod(1.0 + r / 100.0)), 2),
    }


def main():
    t0 = time.time()
    print("[TRACK B] Loading all 12 S4.4 uncompeted strategy pools...", flush=True)
    raw_pit = pa.recompute_causal_sfc_tables()
    comp = wb.load_w4a_bundle()
    assets = comp["assets"]
    cal_all = raw_pit["cal_all"]
    prev_all = {cal_all[i]: cal_all[i - 1] for i in range(1, len(cal_all))}
    enr_dfs = pa.enrich_missing_pit_features(
        [comp["pack"]["d30_9"], comp["pack"]["d80_9"], pd.DataFrame(comp["o34_d"][0]), pd.DataFrame(comp["o34_d"][1]), pd.DataFrame(comp["o45_h"][0]), pd.DataFrame(comp["o45_h"][1])],
        prev_all, raw_pit["ice_3d_max"],
    )
    comp["pack"]["d30_9"], comp["pack"]["d80_9"] = enr_dfs[0], enr_dfs[1]
    comp["o34_d"] = (enr_dfs[2].to_dict("records"), enr_dfs[3].to_dict("records"))
    comp["o45_h"] = (enr_dfs[4].to_dict("records"), enr_dfs[5].to_dict("records"))

    cfg_2124 = wb.cfg_full(s6_u5_abn12_p14=False, s7_u6_5ban_lt22t=False)
    cfg_2526 = wb.cfg_full(s6_u5_abn12_p14=False)
    d21, _, _ = w5._build_2124_df(comp, cfg_2124, "080", "2021-01-04")
    d25, _, _ = wb.build_step_dfs(comp, cfg_2526, "TrackB_Tier0_SZ", "080")
    cal_5y_all = sorted({str(d)[:10] for d in assets["ra_full"]["cal_5y"]} | set(assets["cal_full"]))
    abn12_df = pa.build_abn12_with_reset_fix(cal_5y_all)["s4_fixed"][1].copy()
    abn12_df["sid"] = "s_abn12"

    def _norm(df: pd.DataFrame, ep: str) -> pd.DataFrame:
        x = df.copy()
        x["buy_date"] = x["buy_date"].astype(str).str[:10]
        x["code6"] = x["code6"].astype(str).str.zfill(6)
        x["sid"] = x["sid"].astype(str) if "sid" in x.columns else x["strategy"].astype(str)
        x["net_ret"] = x["net_ret"].astype(float)
        x["epoch"] = ep
        return x[["epoch", "buy_date", "code6", "sid", "net_ret"]]

    all_tr = pd.concat([
        _norm(d21[d21["buy_date"] < "2025-01-01"], "21-24"),
        _norm(d25[d25["buy_date"] >= "2025-01-01"], "25-26"),
        _norm(abn12_df, "5Y_abn"),
    ], ignore_index=True)
    all_tr.loc[all_tr["epoch"] == "5Y_abn", "epoch"] = np.where(all_tr.loc[all_tr["epoch"] == "5Y_abn", "buy_date"] < "2025-01-01", "21-24", "25-26")
    # Deduplicate (sid, buy_date, code6)
    all_tr = all_tr.drop_duplicates(["sid", "buy_date", "code6"]).reset_index(drop=True)
    print(f"Total S4.4 uncompeted passed trades across all strategies: {len(all_tr)} ({time.time()-t0:.1f}s)", flush=True)

    lu = build_d0_lookup()
    feats = [lu.get((r.buy_date, r.code6), {}) for r in all_tr.itertuples(index=False)]
    fdf = pd.DataFrame(feats)
    df = pd.concat([all_tr, fdf], axis=1)
    df.to_csv(OUT / "s44_all_strategies_washout_trades.csv", index=False)

    # 1. Summary across ALL strategies combined & per-strategy (5Y + 21-24 + 25-26)
    rows = []
    # Aggregate across all strategies
    for ep_lbl, em in [("21-24", df["epoch"] == "21-24"), ("25-26", df["epoch"] == "25-26"), ("5Y", pd.Series(True, index=df.index))]:
        s = df[em & df["d0_ok"].fillna(False)]
        for nm, m in [
            ("ALL", pd.Series(True, index=s.index)),
            ("D0_low<=-7%(深洗)", s["d0_low"] <= -0.07),
            ("D0_ret<=-7%(收深阴)", s["d0_ret"] <= -0.07),
            ("D0_low<=-7%拉回", (s["d0_low"] <= -0.07) & (s["d0_ret"] > -0.07)),
            ("D0_ret<=-5%(中大阴)", s["d0_ret"] <= -0.05),
            ("D0_low<=-5%", s["d0_low"] <= -0.05),
            ("D0_无深洗(low>-5%)", s["d0_low"] > -0.05),
        ]:
            rows.append(summarize_group(s[m], f"ALL_S44|{ep_lbl}|{nm}"))

    # Per-strategy 5Y breakdown (D0_low <= -7%, D0_ret <= -7%, D0_low <= -5%, vs NO_WASHOUT)
    for sid, g in df.groupby("sid"):
        s = g[g["d0_ok"].fillna(False)]
        if len(s) < 5:
            continue
        for nm, m in [
            ("ALL", pd.Series(True, index=s.index)),
            ("D0_low<=-7%", s["d0_low"] <= -0.07),
            ("D0_ret<=-7%", s["d0_ret"] <= -0.07),
            ("D0_low<=-5%", s["d0_low"] <= -0.05),
            ("D0_无洗盘(low>-5%)", s["d0_low"] > -0.05),
        ]:
            rows.append(summarize_group(s[m], f"{sid}|5Y|{nm}"))
        # For non-ZT pullback/rebound strategies, ALSO check T-1 itself deep washout!
        if (s["t1_is_zt"].mean() < 0.5):
            for nm, m in [
                ("T1_low<=-7%(当日深砸)", s["t1_low"] <= -0.07),
                ("T1_ret<=-7%(当日收深阴)", s["t1_ret"] <= -0.07),
                ("T1_无深砸(low>-7%)", s["t1_low"] > -0.07),
            ]:
                rows.append(summarize_group(s[m], f"{sid}|5Y|{nm}"))

    res = pd.DataFrame(rows)
    res.to_csv(OUT / "s44_all_strategies_washout_summary.csv", index=False)
    print("\n=== [TRACK B] ALL 12 S4.4 STRATEGIES PRE-BOARD-1 WASHOUT OVERLAY (80bps) ===")
    print(res[res["n"] > 0].to_string(index=False))
    print(f"\nDONE Track B in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
