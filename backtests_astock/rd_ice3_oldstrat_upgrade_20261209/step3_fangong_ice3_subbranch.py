#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step3_fangong_ice3_subbranch.py — Test 10cm broken-dragon true-red dip-buy as s_fangong ice>=3 sub-branch."""
from __future__ import annotations
import json, os, pickle, sys, time
from pathlib import Path
import numpy as np, pandas as pd

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
OUT_DIR = Path(__file__).resolve().parent
SFC_PQ = SIM / "data/feature_store/stock_flow_chip_pit.parquet"
C_DIR = SIM / "backtests_astock/rd_s41_11strat_collision_matrix_20261204"
PQ_CACHE = OUT_DIR / "fangong_ice_candidates.parquet"
sys.path.insert(0, str(OUT_DIR))
import _ice_lib as il  # noqa: E402


def build_10cm_panel(dm: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    t0 = time.time()
    cols = [
        "date", "code6", "name", "is_st", "listed_days", "open", "high", "low", "close",
        "pre_close", "adj_close", "qfq_factor", "ret", "open_ret", "intraday_ret",
        "amt_yi", "turn_pct", "real_free_mcap_yi", "dist_ma5", "is_zt", "is_yizi", "is_dt",
        "streak", "zt_cnt_20d", "reg_risk_10d", "reg_letter_10d", "halt_10d", "zdjk_active", "tox_90d",
    ]
    df = pd.read_parquet(SFC_PQ, columns=cols)
    df["date"] = df["date"].astype(str).str[:10]
    df["code6"] = df["code6"].astype(str).str.zfill(6)
    is_10cm = ~df["code6"].str.startswith(("300", "301", "688", "689", "920", "43", "83", "87"))
    df = df[is_10cm].sort_values(["code6", "date"]).reset_index(drop=True)

    all_dts = sorted(dm["date"].astype(str).tolist())
    d2i = {d: i for i, d in enumerate(all_dts)}
    df["d_idx"] = df["date"].map(d2i).astype(np.int32)
    df["is_yizi_dt"] = df["is_dt"].astype(bool) & (df["open"] <= df["low"] + 1e-6) & (df["high"] <= df["low"] + 1e-6)
    df["ao"] = df["open"].astype(float) / df["qfq_factor"].astype(float)
    df["ac"] = df["adj_close"].astype(float)
    df["zt_px"] = np.round(df["pre_close"].astype(float) * 1.10, 2)
    df["open_zt"] = df["open"].astype(float) >= (df["zt_px"] - 0.011)
    df["real_turn_pct"] = np.where(df["real_free_mcap_yi"] > 0, df["amt_yi"] / df["real_free_mcap_yi"] * 100.0, df["turn_pct"])

    n = len(df)
    idx = np.arange(n, dtype=np.int32)
    code_chg = (df["code6"] != df["code6"].shift(1)).values
    grp_start = np.maximum.accumulate(np.where(code_chg, idx, 0))
    last_zt = np.maximum.accumulate(np.where(df["is_zt"].values, idx, -1))
    df["days_since_last_zt"] = np.where(last_zt >= grp_start, idx - last_zt, 999)
    df["max_streak_20d"] = df.groupby("code6", sort=False)["streak"].rolling(20, min_periods=1).max().to_numpy()

    same_prev = (~code_chg) & (df["d_idx"] == df["d_idx"].shift(1) + 1)
    t1_cols = [
        "date", "is_st", "listed_days", "ret", "intraday_ret", "amt_yi", "turn_pct", "real_turn_pct",
        "dist_ma5", "is_zt", "zt_cnt_20d", "max_streak_20d", "days_since_last_zt",
        "reg_risk_10d", "reg_letter_10d", "halt_10d", "zdjk_active", "tox_90d",
    ]
    for c in t1_cols:
        df[f"t1_{c}"] = df[c].shift(1)

    keep = ["date", "code6", "name", "is_st", "open_ret", "amt_yi", "open_zt"] + [f"t1_{c}" for c in t1_cols]
    cand = df.loc[same_prev, keep].rename(columns={"date": "buy_date"}).reset_index(drop=True)
    cand = cand[
        (~cand["is_st"].astype(bool)) & (~cand["t1_is_st"].astype(bool)) & (cand["t1_listed_days"] > 20)
        & (~cand["open_zt"]) & (cand["t1_amt_yi"] >= 5.0) & (cand["amt_yi"] > 0)
        & (cand["t1_max_streak_20d"] >= 3) & cand["t1_days_since_last_zt"].between(1, 5)
        & (cand["t1_intraday_ret"] > 0) & cand["open_ret"].between(-0.065, 0.055)
    ].copy()
    need_codes = set(cand["code6"].unique())
    sub_px = df[df["code6"].isin(need_codes)]
    px_by_code = {
        c6: {"dates": g["date"].tolist(), "d2i": {d: k for k, d in enumerate(g["date"].tolist())},
             "ao": g["ao"].to_numpy(float), "ac": g["ac"].to_numpy(float),
             "is_zt": g["is_zt"].to_numpy(bool), "is_dt": g["is_dt"].to_numpy(bool),
             "is_yizi_dt": g["is_yizi_dt"].to_numpy(bool)}
        for c6, g in sub_px.groupby("code6", sort=False)
    }
    ice_cols = ["date", "mkt_ice_streak", "mkt_ice_3d_max"] + [c for c in dm.columns if c.startswith(("ice_3d_", "ice_st_"))]
    cand = cand.merge(dm[ice_cols], left_on="t1_date", right_on="date", how="left").drop(columns=["date"])
    assert (cand["t1_date"] < cand["buy_date"]).all()
    print(f"Panel built in {time.time()-t0:.1f}s: {len(cand)} cands ({len(need_codes)} codes)", flush=True)
    return cand.reset_index(drop=True), px_by_code


def sim_physical_exit(dc: dict, bd: str, mode: str, fee: float) -> dict | None:
    if dc is None or bd not in dc["d2i"]:
        return None
    b0 = dc["d2i"][bd]
    n = len(dc["dates"])
    b_px = float(dc["ao"][b0])
    if not np.isfinite(b_px) or b_px <= 0 or b0 + 1 >= n:
        return None
    k = b0 + 1
    if mode == "zt_ride" and bool(dc["is_zt"][b0]):
        while k < n - 1 and (k - b0) < 5 and bool(dc["is_zt"][k]):
            k += 1
    s_hhmm = 1500
    while k < n - 1 and bool(dc["is_dt"][k]):
        k += 1
        if (not bool(dc["is_yizi_dt"][k])) and (float(dc["ao"][k]) > float(dc["ac"][k - 1]) * 0.9005):
            s_hhmm = 925
            break
    s_px = float(dc["ao"][k]) if s_hhmm == 925 else float(dc["ac"][k])
    if not np.isfinite(s_px) or s_px <= 0:
        return None
    pairs, prev_adj = [], b_px
    for tk in range(b0, k + 1):
        dt_s = dc["dates"][tk]
        if tk < k:
            ac_t = float(dc["ac"][tk]) if float(dc["ac"][tk]) > 0 else prev_adj
            pairs.append([dt_s, float(ac_t / prev_adj)])
            prev_adj = ac_t
        else:
            pairs.append([dt_s, float((s_px * (1.0 - fee)) / prev_adj)])
    nr = (s_px / b_px) * (1.0 - fee) - 1.0
    return {"exit_date": dc["dates"][k], "exit_hhmm": s_hhmm, "net_ret": float(nr), "mtm": json.dumps(pairs)}


def build_or_load_candidates(dm: pd.DataFrame, c300: dict[str, float]) -> pd.DataFrame:
    if PQ_CACHE.exists():
        return pd.read_parquet(PQ_CACHE)
    cand, px_by_code = build_10cm_panel(dm)
    out_rows = []
    for r in cand.itertuples(index=False):
        dc = px_by_code.get(r.code6)
        e1_80 = sim_physical_exit(dc, r.buy_date, "t1_close", 0.0080)
        e1_30 = sim_physical_exit(dc, r.buy_date, "t1_close", 0.0030)
        ez_80 = sim_physical_exit(dc, r.buy_date, "zt_ride", 0.0080)
        ez_30 = sim_physical_exit(dc, r.buy_date, "zt_ride", 0.0030)
        if e1_80 is None or ez_80 is None:
            continue
        b0 = dc["d2i"][r.buy_date]
        nxt_ok = (b0 + 1 < len(dc["dates"])) and (not bool(dc["is_yizi_dt"][b0 + 1])) and np.isfinite(dc["ao"][b0 + 1]) and dc["ao"][b0 + 1] > 0
        if nxt_ok and float(dc["ao"][b0 + 1]) <= float(dc["ac"][b0]) * 0.9005:
            nxt_ok = False
        nxt_r80 = ((float(dc["ao"][b0 + 1]) * 0.9970 / float(dc["ao"][b0])) * 0.9920 - 1.0) if nxt_ok else np.nan
        nxt_r30 = ((float(dc["ao"][b0 + 1]) / float(dc["ao"][b0])) * 0.9970 - 1.0) if nxt_ok else np.nan
        c3_t1 = (c300[e1_80["exit_date"]] / c300[r.t1_date] - 1.0) if (e1_80["exit_date"] in c300 and r.t1_date in c300) else 0.0
        c3_zt = (c300[ez_80["exit_date"]] / c300[r.t1_date] - 1.0) if (ez_80["exit_date"] in c300 and r.t1_date in c300) else 0.0
        d = r._asdict()
        d.update({
            "t1_ex_dt": e1_80["exit_date"], "t1_ex_hh": e1_80["exit_hhmm"],
            "t1_ret80": e1_80["net_ret"], "t1_ret30": e1_30["net_ret"],
            "t1_mtm80": e1_80["mtm"], "t1_mtm30": e1_30["mtm"], "t1_c300": c3_t1,
            "zt_ex_dt": ez_80["exit_date"], "zt_ex_hh": ez_80["exit_hhmm"],
            "zt_ret80": ez_80["net_ret"], "zt_ret30": ez_30["net_ret"],
            "zt_mtm80": ez_80["mtm"], "zt_mtm30": ez_30["mtm"], "zt_c300": c3_zt,
            "nxt_ok": bool(nxt_ok), "nxt_dt": dc["dates"][b0 + 1] if b0 + 1 < len(dc["dates"]) else "",
            "nxt_pre80": float(nxt_r80) if np.isfinite(nxt_r80) else np.nan,
            "nxt_pre30": float(nxt_r30) if np.isfinite(nxt_r30) else np.nan,
        })
        out_rows.append(d)
    out = pd.DataFrame(out_rows)
    out.to_parquet(PQ_CACHE, index=False)
    print(f"Saved {PQ_CACHE.name}: {len(out)} rows", flush=True)
    return out


def eval_top1_d15(sub: pd.DataFrame, sort_cols: list[str], asc: list[bool], ex_mode: str = "t1") -> dict:
    r80_c, r30_c, c3_c, ed_c = (f"{ex_mode}_ret80", f"{ex_mode}_ret30", f"{ex_mode}_c300", f"{ex_mode}_ex_dt")
    if sub.empty:
        return {"n": 0}
    top1 = sub.sort_values(["buy_date"] + sort_cols + ["code6"], ascending=[True] + asc + [True]).drop_duplicates("buy_date").sort_values("buy_date")
    # Single-slot non-overlapping compounding (buy_date >= prev exit_date)
    taken, last_ed = [], ""
    for r in top1.itertuples(index=False):
        if (not last_ed) or (r.buy_date >= last_ed):
            taken.append(r)
            last_ed = getattr(r, ed_c)
    slot = pd.DataFrame(taken) if taken else top1.iloc[0:0]
    r80 = top1[r80_c].to_numpy(float)
    r30 = top1[r30_c].to_numpy(float)
    ex = r80 - top1[c3_c].to_numpy(float)
    s80 = np.sort(r80)
    ex3_m = float(s80[:-3].mean() * 100) if len(s80) > 3 else np.nan
    ex3_nav = float(np.prod(1.0 + s80[:-3])) if len(s80) > 3 else np.nan
    sr = slot[r80_c].to_numpy(float) if len(slot) else np.array([])
    nav_s = np.cumprod(1.0 + sr) if len(sr) else np.array([1.0])
    pk = np.maximum.accumulate(np.concatenate([[1.0], nav_s]))[1:]
    mdd = float(np.min(nav_s / pk - 1.0) * 100.0) if len(sr) else 0.0
    sr_s = np.sort(sr)
    s_ex3_nav = float(np.prod(1.0 + sr_s[:-3])) if len(sr_s) > 3 else float(nav_s[-1])
    return {
        "n_days": len(top1), "m80%": round(float(r80.mean() * 100), 2), "m30%": round(float(r30.mean() * 100), 2),
        "ex300%": round(float(ex.mean() * 100), 2), "wr80%": round(float((r80 > 0).mean() * 100), 1),
        "bl7%": round(float((r80 < -0.07).mean() * 100), 1), "ew_nav80": round(float(np.prod(1.0 + r80)), 3),
        "ex3_m80%": round(ex3_m, 2) if pd.notna(ex3_m) else np.nan,
        "ex3_ew_nav": round(ex3_nav, 3) if pd.notna(ex3_nav) else np.nan,
        "slot_n": len(slot), "slot_nav80": round(float(nav_s[-1]), 3), "slot_ex3_nav": round(s_ex3_nav, 3),
        "slot_mdd%": round(mdd, 2),
    }


def main() -> None:
    dm = il.build_or_load_ice_table()
    c300 = il.load_c300_map()
    cand = build_or_load_candidates(dm, c300)
    bundle = pickle.load(open(C_DIR / "_cache/s41_11strat_datasets.pkl", "rb"))
    fg_dates = set(bundle["df80_9"][bundle["df80_9"]["sid"] == "s_fangong"]["buy_date"].astype(str).str[:10])
    cand = cand[~cand["buy_date"].isin(fg_dates)].copy()

    clean = (cand["t1_zdjk_active"] == 0) & (cand["t1_tox_90d"] == 0)
    pools = [
        ("P_Base_Amt8_D15", clean & (cand["t1_amt_yi"] >= 8.0) & cand["open_ret"].between(-0.055, 0.045)),
        ("P_NoReg_Amt8_D15", clean & (cand["t1_reg_risk_10d"] == 0) & (cand["t1_amt_yi"] >= 8.0) & cand["open_ret"].between(-0.055, 0.045)),
        ("P_Amt8_D2to5", clean & (cand["t1_amt_yi"] >= 8.0) & (cand["t1_days_since_last_zt"] >= 2) & cand["open_ret"].between(-0.055, 0.045)),
        ("P_Amt8_D1Only", clean & (cand["t1_amt_yi"] >= 8.0) & (cand["t1_days_since_last_zt"] == 1) & cand["open_ret"].between(-0.055, 0.045)),
        ("P_Mem4_Amt8_D15", clean & (cand["t1_max_streak_20d"] >= 4) & (cand["t1_amt_yi"] >= 8.0) & cand["open_ret"].between(-0.055, 0.045)),
        ("P_Amt5_D15", clean & (cand["t1_amt_yi"] >= 5.0) & cand["open_ret"].between(-0.055, 0.045)),
        ("P_RTurn15_Amt8", clean & (cand["t1_amt_yi"] >= 8.0) & (cand["t1_real_turn_pct"] >= 15.0) & cand["open_ret"].between(-0.055, 0.045)),
    ]
    ranks = [
        ("R1_Amt", ["t1_amt_yi"], [False]),
        ("R2_RTurn", ["t1_real_turn_pct"], [False]),
        ("R3_Streak_Amt", ["t1_max_streak_20d", "t1_amt_yi"], [False, False]),
        ("R4_Zt20_Amt", ["t1_zt_cnt_20d", "t1_amt_yi"], [False, False]),
        ("R5_LowOpen", ["open_ret"], [True]),
    ]
    periods = [
        ("ALL_5Y", "2021-01-01", "2026-12-08"),
        ("P1_21_24", "2021-01-01", "2024-12-31"),
        ("P2_2025", "2025-01-01", "2025-12-31"),
        ("P3_26_01_09", "2026-01-01", "2026-09-30"),
        ("P4_26_1015+", "2026-10-15", "2026-12-08"),
    ]
    rows = []
    for ice_col, ice_th, ice_nm in [("mkt_ice_3d_max", 3, "ice>=3"), ("mkt_ice_3d_max", 2, "ice>=2"), ("mkt_ice_3d_max", 4, "ice>=4"),
                                     ("ice_3d_tight", 3, "tight>=3"), ("ice_3d_loose", 3, "loose>=3"), ("ice_3d_prom15", 3, "prom15>=3")]:
        for pnm, pmsk in pools:
            if ice_nm != "ice>=3" and pnm != "P_Base_Amt8_D15":
                continue
            for rnm, scols, sasc in ranks:
                if ice_nm != "ice>=3" and rnm not in ("R1_Amt", "R2_RTurn", "R3_Streak_Amt"):
                    continue
                for exm in ("t1", "zt"):
                    if ice_nm != "ice>=3" and exm != "t1":
                        continue
                    sub_all = cand[pmsk & (cand[ice_col] >= ice_th)]
                    for pd_nm, lo, hi in periods:
                        st = eval_top1_d15(sub_all[(sub_all["buy_date"] >= lo) & (sub_all["buy_date"] <= hi)], scols, sasc, exm)
                        rows.append({"ice": ice_nm, "pool": pnm, "rank": rnm, "exit": exm, "period": pd_nm, **st})
    rdf = pd.DataFrame(rows)
    rdf.to_csv(OUT_DIR / "part3_fangong_ice_subbranch.csv", index=False)

    print("=== PART 3: FANGONG ICE>=3 TOP-1 ALL-5Y & 4-PERIOD CHECK (80bps) ===")
    a5 = rdf[(rdf["ice"] == "ice>=3") & (rdf["exit"] == "t1") & (rdf["period"] == "ALL_5Y")]
    piv = rdf[(rdf["ice"] == "ice>=3") & (rdf["exit"] == "t1")].pivot(index=["pool", "rank"], columns="period", values="m80%").reset_index()
    m = a5.merge(piv, on=["pool", "rank"])
    for _, r in m.sort_values(["pool", "rank"]).iterrows():
        print(f"  {r['pool']:16s} {r['rank']:13s} | n={int(r['n_days']):2d} m80={r['m80%']:+5.2f}% ex300={r['ex300%']:+5.2f}% wr={r['wr80%']:4.1f}% ex3={r['ex3_m80%']:+5.2f}%(ew{r['ex3_ew_nav']:4.2f}x) slot={r['slot_nav80']:4.2f}x(ex3={r['slot_ex3_nav']:4.2f}x mdd={r['slot_mdd%']:5.1f}%) | 4P: {r['P1_21_24']:+5.2f}/{r['P2_2025']:+5.2f}/{r['P3_26_01_09']:+5.2f}/{r['P4_26_1015+']:+5.2f}")
    print("\n=== PART 3B: EXIT T1 vs ZT_RIDE & ICE THRESHOLD PLATEAU (P_Base_Amt8_D15) ===")
    sub_b = rdf[(rdf["pool"] == "P_Base_Amt8_D15") & (rdf["rank"].isin(["R1_Amt", "R2_RTurn", "R3_Streak_Amt"])) & (rdf["period"] == "ALL_5Y")]
    print(sub_b[["ice", "rank", "exit", "n_days", "m80%", "m30%", "ex300%", "wr80%", "bl7%", "ex3_m80%", "ew_nav80", "ex3_ew_nav", "slot_nav80", "slot_ex3_nav", "slot_mdd%"]].to_string(index=False))


if __name__ == "__main__":
    main()
