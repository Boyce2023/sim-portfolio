#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step2_high_ice3_upgrade_test.py — Audit s_high (V5.1 + pool_high_full_clean + post-1028) on mkt_ice_3d_max >= 2/3/4."""
from __future__ import annotations
import os, pickle, sys
from pathlib import Path
import numpy as np, pandas as pd

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
OUT_DIR = Path(__file__).resolve().parent
PH_CSV = SIM / "backtests_astock/mkt_water_scoring_audit_20261123/part1_3to4_high/pool_high_full_clean.csv"
C_DIR = SIM / "backtests_astock/rd_s41_11strat_collision_matrix_20261204"
SFC_PQ = SIM / "data/feature_store/stock_flow_chip_pit.parquet"
sys.path.insert(0, str(OUT_DIR))
import _ice_lib as il  # noqa: E402


def conv_fee(r20: pd.Series, fee: float) -> pd.Series:
    return (1.0 + r20.astype(float)) * (1.0 - fee) / (1.0 - 0.0020) - 1.0


def sim_high_standalone(df: pd.DataFrame, mask: np.ndarray, sc_arr: np.ndarray, use_cb: bool = True, ret_col: str = "ret_80") -> pd.DataFrame:
    sub = df[mask].copy()
    if sub.empty:
        return sub
    sub["_sc"] = sc_arr[mask]
    srt = sub.sort_values(["buy_date", "_sc", "code"], ascending=[True, False, True])
    taken, fd, peo, cl, sk = [], "", False, 0, False
    for r in srt.itertuples(index=False):
        if fd == "" or r.buy_date > fd or (r.buy_date == fd and peo and (not bool(r.b_open_h))):
            if use_cb and sk:
                fd, peo = str(r.exit_date), bool(r.eo)
                if float(getattr(r, ret_col)) > 0.0:
                    sk, cl = False, 0
                continue
            taken.append(r._asdict())
            fd, peo = str(r.exit_date), bool(r.eo)
            nr = float(getattr(r, ret_col))
            if nr < -0.02:
                cl += 1
                if cl >= 2:
                    sk = True
            elif nr > 0.0:
                cl = 0
    return pd.DataFrame(taken)


def calc_period_metrics(raw_df: pd.DataFrame, slot_df: pd.DataFrame, c300: dict[str, float], cal: list[str], lo: str, hi: str) -> dict:
    sr = raw_df[(raw_df["buy_date"] >= lo) & (raw_df["buy_date"] <= hi)]
    ss = slot_df[(slot_df["buy_date"] >= lo) & (slot_df["buy_date"] <= hi)] if not slot_df.empty else slot_df
    dts = [d for d in cal if lo <= d <= hi]
    prev_d = [d for d in cal if d < dts[0]][-1] if dts and cal[0] < dts[0] else (dts[0] if dts else lo)
    c3_x = (c300[dts[-1]] / c300[prev_d]) if (dts and dts[-1] in c300 and prev_d in c300) else 1.0
    if ss.empty:
        return {"n": 0, "nav80": 1.0, "nav30": 1.0, "ew80": 1.0, "mdd80": 0.0, "wr80": 0.0, "ex3_80": 1.0, "ex300_x": round(1.0 - c3_x, 3)}
    r80 = ss["ret_80"].to_numpy(float)
    r30 = ss["ret_30"].to_numpy(float)
    nav80 = np.cumprod(1.0 + r80)
    pk = np.maximum.accumulate(np.concatenate([[1.0], nav80]))[1:]
    mdd80 = float(np.min(nav80 / pk - 1.0) * 100.0)
    ew80 = float(np.prod(1.0 + sr.groupby("buy_date")["ret_80"].mean().to_numpy())) if not sr.empty else 1.0
    s80 = np.sort(r80)
    ex3 = float(np.prod(1.0 + s80[:-3])) if len(s80) > 3 else float(nav80[-1])
    return {
        "n": int(len(r80)), "nav80": round(float(nav80[-1]), 3), "nav30": round(float(np.prod(1.0 + r30)), 3),
        "ew80": round(ew80, 3), "mdd80": round(mdd80, 2), "wr80": round(float((r80 > 0).mean() * 100), 1),
        "avg80": round(float(r80.mean() * 100), 2), "ex3_80": round(ex3, 3), "ex300_x": round(float(nav80[-1]) - c3_x, 3),
    }
def main() -> None:
    dm = il.build_or_load_ice_table()
    c300 = il.load_c300_map()
    cal = sorted(dm["date"].astype(str).tolist())
    prev_m = {cal[i]: cal[i - 1] for i in range(1, len(cal))}

    ph = pd.read_csv(PH_CSV, dtype={"code": str})
    ph["code"] = ph["code"].str.zfill(6)
    ph["sig_date"] = ph["buy_date"].map(prev_m)
    assert (ph["sig_date"] < ph["buy_date"]).all()
    ph["ret_30"] = conv_fee(ph["net_ret"], 0.0030)
    ph["ret_80"] = conv_fee(ph["net_ret"], 0.0080)
    ice_cols = ["date", "mkt_ice_streak", "mkt_ice_3d_max", "mkt_up_ratio", "mkt_dt", "mkt_zt"] + [
        c for c in dm.columns if c.startswith("ice_3d_")
    ]
    ph = ph.merge(dm[ice_cols], left_on="sig_date", right_on="date", how="left").drop(columns=["date"])

    bundle = pickle.load(open(C_DIR / "_cache/s41_11strat_datasets.pkl", "rb"))
    d80_h = bundle["df80_9"][(bundle["df80_9"]["sid"] == "s_high") & (~bundle["df80_9"]["is_untrig"].fillna(False))].copy()
    d80_h["code6"] = d80_h["code6"].astype(str).str.zfill(6)
    d30_h = bundle["df30_9"][(bundle["df30_9"]["sid"] == "s_high") & (~bundle["df30_9"]["is_untrig"].fillna(False))].copy()
    d30_h["code6"] = d30_h["code6"].astype(str).str.zfill(6)
    live_keys80 = set(zip(d80_h["buy_date"].astype(str).str[:10], d80_h["code6"]))
    live_keys30 = set(zip(d30_h["buy_date"].astype(str).str[:10], d30_h["code6"]))
    ph["in_s43_live80"] = [k in live_keys80 for k in zip(ph["buy_date"], ph["code"])]
    ph["in_s43_live30"] = [k in live_keys30 for k in zip(ph["buy_date"], ph["code"])]
    ph.to_csv(OUT_DIR / "part2_high_ice_candidates.csv", index=False)

    print("=== POOL_HIGH_FULL_CLEAN (N=62) BY t1_mkt_ice_3d_max ===")
    for k, g in ph.groupby(ph["mkt_ice_3d_max"].clip(upper=3)):
        g88 = g[g["base_score"] >= 88]
        g_lt88 = g[g["base_score"] < 88]
        print(f"  ice3d={int(k)}: all={len(g)} (avg80={g['ret_80'].mean()*100:+.2f}%, wr={(g['ret_80']>0).mean()*100:.1f}%) | "
              f">=88: n={len(g88)} (avg80={g88['ret_80'].mean()*100 if len(g88) else 0:+.2f}%) | "
              f"<88: n={len(g_lt88)} (avg80={g_lt88['ret_80'].mean()*100 if len(g_lt88) else 0:+.2f}%)")
    print("\n--- ALL pool_high rows on t1_mkt_ice_3d_max >= 2 ---")
    print(ph[ph["mkt_ice_3d_max"] >= 2][["buy_date", "code", "name", "base_score", "in_s43_live80", "mkt_ice_3d_max", "mkt_ice_streak", "open_pct", "ret_80"]].to_string(index=False))

    # Standalone tests across V5.1 and S4.3-live filter
    sc0 = ph["base_score"].to_numpy(float)
    ice3 = ph["mkt_ice_3d_max"].to_numpy(int)
    configs = [
        ("V51_BASE_88", sc0 >= 88, sc0),
        ("V51_ICE3_GE80", (sc0 >= 88) | ((ice3 >= 3) & (sc0 >= 80)), sc0),
        ("V51_ICE3_GE70", (sc0 >= 88) | ((ice3 >= 3) & (sc0 >= 70)), sc0),
        ("V51_ICE3_GE60", (sc0 >= 88) | ((ice3 >= 3) & (sc0 >= 60)), sc0),
        ("V51_ICE2_GE80", (sc0 >= 88) | ((ice3 >= 2) & (sc0 >= 80)), sc0),
        ("V51_ICE2_GE60", (sc0 >= 88) | ((ice3 >= 2) & (sc0 >= 60)), sc0),
        ("V51_ICE4_GE60", (sc0 >= 88) | ((ice3 >= 4) & (sc0 >= 60)), sc0),
        ("S43LIVE_BASE", ph["in_s43_live30"].to_numpy(bool), sc0),
        ("S43LIVE_PLUS_ICE3_GE80", ph["in_s43_live30"].to_numpy(bool) | ((ice3 >= 3) & (sc0 >= 80)), sc0),
        ("S43LIVE_PLUS_ICE3_GE60", ph["in_s43_live30"].to_numpy(bool) | ((ice3 >= 3) & (sc0 >= 60)), sc0),
        ("S43LIVE_PLUS_ICE2_GE80", ph["in_s43_live30"].to_numpy(bool) | ((ice3 >= 2) & (sc0 >= 80)), sc0),
        ("S43LIVE_PLUS_ICE2_GE60", ph["in_s43_live30"].to_numpy(bool) | ((ice3 >= 2) & (sc0 >= 60)), sc0),
    ]
    rows = []
    print("\n=== STANDALONE s_high ICE UPGRADE BACKTEST (80bps | CB=True & NoCB) ===")
    for cb in (True, False):
        for nm, msk, sc_use in configs:
            slot = sim_high_standalone(ph, msk, sc_use, use_cb=cb, ret_col="ret_80")
            raw = ph[msk].copy()
            m24 = calc_period_metrics(raw, slot, c300, cal, "2022-01-01", "2024-12-31")
            m25 = calc_period_metrics(raw, slot, c300, cal, "2025-01-01", "2025-12-31")
            m26 = calc_period_metrics(raw, slot, c300, cal, "2026-01-01", "2026-12-08")
            mall = calc_period_metrics(raw, slot, c300, cal, "2022-01-01", "2026-12-08")
            rows.append({"cb": cb, "scheme": nm, "n_raw": int(msk.sum()),
                         "p24_n": m24["n"], "p24_nav80": m24["nav80"], "p25_n": m25["n"], "p25_nav80": m25["nav80"],
                         "p26_n": m26["n"], "p26_nav80": m26["nav80"],
                         "all_n": mall["n"], "all_nav80": mall["nav80"], "all_nav30": mall["nav30"],
                         "all_ew80": mall["ew80"], "all_mdd80": mall["mdd80"], "all_wr80": mall["wr80"],
                         "all_ex3_80": mall["ex3_80"], "all_ex300": mall["ex300_x"]})
            if cb:
                print(f"  {nm:24s} | raw={int(msk.sum()):2d} slot={mall['n']:2d} | 22-24:{m24['nav80']:5.2f}x | 25:{m25['nav80']:5.2f}x | 26:{m26['nav80']:5.2f}x | ALL: {mall['nav80']:6.2f}x (30b {mall['nav30']:6.2f}x ex3={mall['ex3_80']:5.2f}x mdd={mall['mdd80']:6.2f}% wr={mall['wr80']:4.1f}%)")
    pd.DataFrame(rows).to_csv(OUT_DIR / "part2_high_ice_upgrade_standalone.csv", index=False)


if __name__ == "__main__":
    main()
