#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step2_s62_ablation_and_q8.py — Exact S6.2 ablation (T1/T2/Shadow) + a_daily Q8 independent audit."""
from __future__ import annotations

import json, os, pickle, sys, time
from pathlib import Path
import numpy as np
import pandas as pd

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION"

OUT = Path(__file__).resolve().parent
CACHE = OUT / "_cache"
SIM = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio")
NM_DIR = SIM / "backtests_astock/rd_nearmiss_astock2_multiwindow_20261222"
ADAILY_PQ = SIM / "data/cn_hk_price_db/a_daily.parquet"
if str(NM_DIR) not in sys.path:
    sys.path.insert(0, str(NM_DIR))

from _nm_s62_sim import lib, load_s62_ssot, p3, run_shadow_1slot  # noqa: E402
from _w2_common import STRAT_SCALE  # noqa: E402


def _near_mask(df: pd.DataFrame, pct: float) -> pd.Series:
    scales = df["sid"].map(STRAT_SCALE).fillna(100.0).to_numpy(float)
    sc0 = df["score_fjoint"].to_numpy(float)
    thr = df["thr"].to_numpy(float)
    untrig = df["is_untrig"].fillna(False).to_numpy(bool)
    return pd.Series((sc0 < thr) & (sc0 + pct * scales >= thr) & (~untrig) & np.isfinite(df["net_ret_080"].to_numpy(float)), index=df.index)


def _build_t2(tpool: pd.DataFrame, mask: pd.Series, pct: float, v3_s62: pd.DataFrame, prev_all: dict, mkt_amt_t: dict, ice_3d_max: dict, lo: str, hi: str, strat_tag: str = "s_a2_tech_top2_yield") -> pd.DataFrame:
    sub = tpool[(tpool["buy_date"] >= lo) & (tpool["buy_date"] <= hi)].copy()
    scales = sub["sid"].map(STRAT_SCALE).fillna(100.0).to_numpy(float)
    m = mask.reindex(sub.index).fillna(False).to_numpy(bool) & _near_mask(sub, pct).to_numpy(bool)
    if not m.any():
        return pd.DataFrame()
    exist = set(zip(v3_s62["buy_date"].astype(str).str[:10], v3_s62["code6"].astype(str).str.zfill(6)))
    cand = sub.loc[m].copy()
    cand["score"] = (sub["score_fjoint"].to_numpy(float) + pct * scales)[m]
    cand["gross_ret"] = (1.0 + cand["net_ret_080"].astype(float)) / 0.992 - 1.0
    cand = cand[~cand.apply(lambda r: (str(r["buy_date"])[:10], str(r["code6"]).zfill(6)) in exist, axis=1)]
    if cand.empty:
        return pd.DataFrame()
    return p3.prepare_tier2_candidates(cand, strat_tag, prev_all, mkt_amt_t, ice_3d_max, min_amt_t=0.0, sub_prio=2.0)


def _inject_t1(v3_s62: pd.DataFrame, tpool: pd.DataFrame, mask: pd.Series, pct: float, lo: str, hi: str) -> pd.DataFrame:
    out = v3_s62.copy()
    sub = tpool[(tpool["buy_date"] >= lo) & (tpool["buy_date"] <= hi)].copy()
    scales = sub["sid"].map(STRAT_SCALE).fillna(100.0).to_numpy(float)
    m = mask.reindex(sub.index).fillna(False).to_numpy(bool) & _near_mask(sub, pct).to_numpy(bool)
    if not m.any():
        return out
    exist = set(zip(out["buy_date"].astype(str).str[:10], out["sid"].astype(str), out["code6"].astype(str).str.zfill(6)))
    adds = []
    for r, nsc in zip(sub.loc[m].to_dict("records"), (sub["score_fjoint"].to_numpy(float) + pct * scales)[m]):
        k = (str(r["buy_date"])[:10], str(r["sid"]), str(r["code6"]).zfill(6))
        if k in exist:
            continue
        exist.add(k)
        rec = {c: np.nan for c in out.columns}
        rec.update({
            "buy_date": k[0], "sig_date": str(r["sig_date"])[:10], "t0_date": str(r["sig_date"])[:10],
            "exit_date": str(r["exit_date"])[:10], "buy_hhmm": int(r["buy_hhmm"]), "exit_hhmm": int(r["exit_hhmm"]),
            "code6": k[2], "name": str(r["name"]), "sid": k[1], "strategy": k[1], "tier": str(r["tier"]),
            "score": float(nsc), "net_ret": float(r["net_ret_080"]), "mtm_pairs_json": str(r["mtm_pairs_json"]),
            "is_untrig": False, "tie_amt_bps": float(r.get("tie_amt_bps", 0.0) or 0.0), "is_wide": bool(r.get("is_wide", False)),
            "prio": float(p3.S45_PRIO.get(k[1], 10.0)), "ai_top2": bool(r.get("ai_top2", False)),
        })
        adds.append(rec)
    return pd.concat([out, pd.DataFrame(adds)], ignore_index=True) if adds else out


def _eval_s62(df_t1: pd.DataFrame, df_t2: pd.DataFrame, cal: list[str], ctx: dict, rk, hi_dt: str) -> tuple[dict, pd.DataFrame]:
    r80 = p3.run_s6_forward_mirror(df_t1, df_t2, ctx["stk_map"], rk, cal, ctx["prev_all"], ctx["hs300_map"], 80.0, 30.0, "plan_A", zdjk_fn=ctx["zdjk_fn"], apply_u1_zdjk=True, mkt_amt_map=ctx["mkt_amt_t"])
    r120 = p3.run_s6_forward_mirror(df_t1, df_t2, ctx["stk_map"], rk, cal, ctx["prev_all"], ctx["hs300_map"], 120.0, 30.0, "plan_A", zdjk_fn=ctx["zdjk_fn"], apply_u1_zdjk=True, mkt_amt_map=ctx["mkt_amt_t"])
    tdf = r120["tdf"].copy()
    p_all_80 = p3._compute_perf(r80["cal"], r80["dr"], r80["c300"], "2025-02-13", hi_dt)
    p_all = p3._compute_perf(r120["cal"], r120["dr"], r120["c300"], "2025-02-13", hi_dt)
    p_25 = p3._compute_perf(r120["cal"], r120["dr"], r120["c300"], "2025-02-13", "2025-12-31")
    p_26 = p3._compute_perf(r120["cal"], r120["dr"], r120["c300"], "2026-01-01", hi_dt)
    p_h2 = p3._compute_perf(r120["cal"], r120["dr"], r120["c300"], "2026-07-01", hi_dt)
    rets = tdf["net_ret"].to_numpy(float) if not tdf.empty else np.array([])
    trim2_nav = float(p_all["nav"] / np.prod(1.0 + np.sort(rets)[-2:])) if len(rets) > 2 else p_all["nav"]
    return {
        "n_tr": len(tdf), "wr120": round(float((rets > 0).mean() * 100), 1) if len(rets) else 0.0,
        "nav80": round(p_all_80["nav"], 1), "nav120": round(p_all["nav"], 1),
        "trim2_120": round(trim2_nav, 1), "IS25": round(p_25["nav"], 2),
        "OOS26": round(p_26["nav"], 2), "H2_26": round(p_h2["nav"], 2),
        "MDD": round(p_all["mdd%"], 2), "ex300": round(p_all["ex300_pp"], 1),
    }, tdf


def _audit_a_daily(aud_c: pd.DataFrame) -> pd.DataFrame:
    """Independent Q8 spot-check against raw a_daily.parquet (adj_close == close / qfq_factor verified)."""
    codes = set(aud_c["code6"].astype(str).str.zfill(6))
    ad = pd.read_parquet(ADAILY_PQ, columns=["date", "ticker", "open", "high", "low", "close", "adj_close", "qfq_factor", "volume"])
    ad["dt"] = ad["date"].astype(str).str[:10]
    ad["code6"] = ad["ticker"].astype(str).str[:6].str.zfill(6)
    ad = ad[(ad["dt"] >= "2024-12-15") & (ad["code6"].isin(codes))].sort_values(["code6", "dt"]).copy()
    ad["adj_o"] = ad["open"] / ad["qfq_factor"]
    ad["adj_c_chk"] = ad["close"] / ad["qfq_factor"]
    ad["qfq_err"] = (ad["adj_close"] - ad["adj_c_chk"]).abs()
    ad["prev_adj_c"] = ad.groupby("code6")["adj_c_chk"].shift(1)
    ad["open_ret_pct"] = (ad["adj_o"] / ad["prev_adj_c"] - 1.0) * 100.0
    ad["close_ret_pct"] = (ad["adj_c_chk"] / ad["prev_adj_c"] - 1.0) * 100.0
    ad["is_yizi"] = (ad["high"] == ad["low"]) & (ad["open_ret_pct"] >= 9.5)
    m = aud_c.merge(
        ad[["dt", "code6", "open", "high", "low", "close", "qfq_factor", "qfq_err", "open_ret_pct", "close_ret_pct", "is_yizi"]].rename(columns={"dt": "buy_date"}),
        on=["buy_date", "code6"], how="left",
    )
    cols = ["buy_date", "sig_date", "sid", "code6", "name", "is_tech_a", "pit_plate", "score_fjoint", "thr", "net_ret_080", "net_ret_120", "open_ret_pct", "close_ret_pct", "is_yizi", "qfq_factor", "qfq_err", "mw1_c1_t1_5d_l3", "mw1_c1_t1_5d_ta", "mw1_rd082_t1_5d_ta"]
    return m[cols].sort_values("net_ret_080", ascending=False).reset_index(drop=True)


def main() -> None:
    t0 = time.time()
    pkg = load_s62_ssot(verify_sha=True)
    tpool = pickle.load(open(CACHE / "t1_tagged_pools.pkl", "rb"))["tpool"]
    cal_m3, hi_dt = pkg["cal_m3"], pkg["hi_dt"]
    v3_s62, t2_s62 = pkg["v3_s62"].copy(), pkg["t2_m3_s62"].copy()
    t2_core = t2_s62[t2_s62["strategy"] != "s_a2_tech_top2_yield"].copy().reset_index(drop=True)
    t2_live_yield = t2_s62[t2_s62["strategy"] == "s_a2_tech_top2_yield"].copy().reset_index(drop=True)

    all_codes = set(v3_s62["code6"].astype(str).str.zfill(6)) | set(t2_s62["code6"].astype(str).str.zfill(6)) | set(tpool["code6"].astype(str).str.zfill(6))
    for lj in v3_s62["legs_json"].dropna():
        for lg in json.loads(lj):
            all_codes.add(str(lg["code6"]).zfill(6))
    ctx = {
        "prev_all": pkg["prev_all"], "mkt_amt_t": pkg["mkt_amt_t"],
        "ice_3d_max": pkg["ice_3d_max"], "hs300_map": pkg["hs300_map"],
        "zdjk_fn": p3.pa.make_strict_zdjk_checker(p3.pa.load_zdjk_records()),
        "stk_map": p3.load_universal_stk_map(all_codes, min_date="2024-12-01"),
    }
    rk = lib.make_s62_rank_fn(use_cprot=True)

    m_t1t2_tech = tpool["ai_top2_tech"].fillna(False)
    m_no12 = tpool["sid"] != "s_1to2"
    specs = [
        ("MW1_C1_T1_5d_L3TechA_5pct", tpool["mw1_c1_t1_5d_ta"], 0.05),
        ("MW1_C1_T1_5d_L3TechA_8pct", tpool["mw1_c1_t1_5d_ta"], 0.08),
        ("MW1_C1_T1_5d_L3TechA_10pct", tpool["mw1_c1_t1_5d_ta"], 0.10),
        ("MW1_C1_T1_5d_L3TechA_12pct", tpool["mw1_c1_t1_5d_ta"], 0.12),
        ("MW1_C1_T1_5d_L3All_8pct", tpool["mw1_c1_t1_5d_l3"], 0.08),
        ("MW1_C1_T1_5d_L3All_10pct", tpool["mw1_c1_t1_5d_l3"], 0.10),
        ("MW1_RD082_T1_5d_L3TechA_8pct", tpool["mw1_rd082_t1_5d_ta"], 0.08),
        ("MW1_RD082_0925_5d_L3TechA_8pct", tpool["mw1_rd082_0925_5d_ta"], 0.08),
        ("MW1_C1_0925_5d_L3TechA_8pct", tpool["mw1_c1_0925_5d_ta"], 0.08),
        ("MW3_A2Top2_Mom10_L3TechA_8pct", tpool["mw3_t2_mom10_ma_ta"], 0.08),
        ("REF_Past5d_Top1_L3TechA_8pct", tpool["ref_p5d_t1_ta"], 0.08),
        ("Union_T1Top2_C1T1_5d_L3TA_8pct", m_t1t2_tech | tpool["mw1_c1_t1_5d_ta"], 0.08),
        ("Union_T1Top2_C1T1_5d_L3TA_No12_8pct", (m_t1t2_tech | tpool["mw1_c1_t1_5d_ta"]) & m_no12, 0.08),
        ("Union_T1Top2_C1T1_5d_L3All_8pct", m_t1t2_tech | tpool["mw1_c1_t1_5d_l3"], 0.08),
        ("MW1_C1_T1_5d_BroadL1KPL_8pct", tpool["mw1_c1_t1_5d_b1"], 0.08),
        ("MW1_C1_T1_5d_BroadOnly_8pct", tpool["mw1_c1_t1_5d_b1"] & (~tpool["mw1_c1_t1_5d_l3"]), 0.08),
        ("MW1_C1_T1_5d_B1_EloT1T2_8pct", tpool["mw1_c1_t1_5d_b1"] & tpool["elo_t1t2"], 0.08),
        ("MW2_Strk3_R2d_BroadL1_8pct", tpool["mw2_strk3_r2d_b1"], 0.08),
        ("MW2_Strk4_Cur_BroadL1_8pct", tpool["mw2_strk4_cur_b1"], 0.08),
    ]

    rows, tdfs, sh_rows = [], {}, []
    for lbl, d1, d2 in [("00_S62_LIVE_BASE", v3_s62, t2_s62), ("01_S62_NO_A2YIELD", v3_s62, t2_core)]:
        m, tdf = _eval_s62(d1, d2, cal_m3, ctx, rk, hi_dt)
        rows.append({"variant": lbl, "mode": "BASE", "pct": 0.0, "cand_n": len(d2[d2["strategy"] == "s_a2_tech_top2_yield"]), **m})
        tdfs[lbl] = tdf

    for nm, mk, pct in specs:
        # Mode B1: Tier2 Replace live yield
        t2_new = _build_t2(tpool, mk, pct, v3_s62, ctx["prev_all"], ctx["mkt_amt_t"], ctx["ice_3d_max"], "2025-02-13", hi_dt)
        t2_rep = pd.concat([t2_core, t2_new], ignore_index=True) if not t2_new.empty else t2_core.copy()
        m, tdf = _eval_s62(v3_s62, t2_rep, cal_m3, ctx, rk, hi_dt)
        rows.append({"variant": f"T2Rep_{nm}", "mode": "Tier2_Replace", "pct": pct, "cand_n": len(t2_new), **m})
        tdfs[f"T2Rep_{nm}"] = tdf

        # Mode B2: Tier2 Expand (only for Union / C1_T1_5d / L3All / RD082)
        if nm in ("MW1_C1_T1_5d_L3TechA_8pct", "MW1_C1_T1_5d_L3All_8pct", "MW1_C1_T1_5d_L3TechA_10pct", "MW1_RD082_0925_5d_L3TechA_8pct", "MW1_C1_T1_5d_BroadL1KPL_8pct"):
            t2_exp = pd.concat([t2_s62, t2_new], ignore_index=True).drop_duplicates(subset=["buy_date", "code6"]) if not t2_new.empty else t2_s62.copy()
            m_e, tdf_e = _eval_s62(v3_s62, t2_exp, cal_m3, ctx, rk, hi_dt)
            rows.append({"variant": f"T2Exp_{nm}", "mode": "Tier2_Expand", "pct": pct, "cand_n": len(t2_exp) - len(t2_core), **m_e})
            tdfs[f"T2Exp_{nm}"] = tdf_e

        # Mode A: Tier1 Direct Promotion (key candidates + negative controls)
        if nm in ("MW1_C1_T1_5d_L3TechA_5pct", "MW1_C1_T1_5d_L3TechA_8pct", "MW1_C1_T1_5d_L3TechA_10pct", "MW1_C1_T1_5d_L3All_8pct", "MW1_RD082_T1_5d_L3TechA_8pct", "MW1_RD082_0925_5d_L3TechA_8pct", "Union_T1Top2_C1T1_5d_L3TA_8pct", "MW1_C1_T1_5d_BroadL1KPL_8pct", "MW1_C1_T1_5d_BroadOnly_8pct", "MW2_Strk4_Cur_BroadL1_8pct"):
            v3_p = _inject_t1(v3_s62, tpool, mk, pct, "2025-02-13", hi_dt)
            m_p, tdf_p = _eval_s62(v3_p, t2_core, cal_m3, ctx, rk, hi_dt)
            rows.append({"variant": f"T1_{nm}", "mode": "Tier1_Direct", "pct": pct, "cand_n": len(v3_p) - len(v3_s62), **m_p})
            tdfs[f"T1_{nm}"] = tdf_p

        # Mode C: Dedicated Independent 2nd Slot (never clogs S6.2!)
        c_sh = tpool.loc[_near_mask(tpool, pct) & mk].copy()
        sh_rows.append({"signal": nm, "pct": pct, "pool_n": len(c_sh), **run_shadow_1slot(c_sh, cal_m3, ctx["hs300_map"])})

    res_df = pd.DataFrame(rows)
    res_df.to_csv(OUT / "s62_portfolio_ablation.csv", index=False)
    sh_df = pd.DataFrame(sh_rows)
    sh_df.to_csv(OUT / "shadow_2nd_slot_results.csv", index=False)

    # Trade diffs vs 00_S62_LIVE_BASE
    base_t = tdfs["00_S62_LIVE_BASE"]
    b_keys = {(str(r.buy_date)[:10], str(r.code6).zfill(6)): r for r in base_t.itertuples(index=False)}
    diffs = []
    for vk in [k for k in tdfs if k not in ("00_S62_LIVE_BASE",) and any(x in k for x in ("NO_A2YIELD", "L3TechA_8pct", "L3All_8pct", "L3TA_8pct", "L3TA_No12_8pct", "BroadOnly_8pct", "Strk4_Cur"))]:
        nt = tdfs[vk]
        n_keys = {(str(r.buy_date)[:10], str(r.code6).zfill(6)): r for r in nt.itertuples(index=False)}
        for k in sorted(set(b_keys) ^ set(n_keys)):
            act = "ADDED" if k in n_keys else "DROPPED"
            rec = n_keys[k] if act == "ADDED" else b_keys[k]
            diffs.append({"variant": vk, "action": act, "buy_date": k[0], "exit_date": str(rec.exit_date)[:10], "code6": k[1], "name": rec.name, "sid": rec.sid, "strategy": rec.strategy, "ret120%": round(float(rec.net_ret) * 100, 2)})
    pd.DataFrame(diffs).to_csv(OUT / "s62_trade_diffs.csv", index=False)

    # Layer 3 Q8 Independent a_daily Audit on best rule: Union(T1Top2, C1_T1_5d) L3All 8pct (covers all 11 MW1_C1_T1_5d_L3All + 9 TA + live yield!)
    aud_c = tpool.loc[_near_mask(tpool, 0.08) & (tpool["mw1_c1_t1_5d_l3"] | tpool["mw1_rd082_0925_5d_ta"] | m_t1t2_tech)].copy()
    aud_df = _audit_a_daily(aud_c)
    aud_df.to_csv(OUT / "q8_independent_spotcheck.csv", index=False)

    print(f"Done step2 in {time.time()-t0:.1f}s | aud_n={len(aud_df)} yizi={int(aud_df['is_yizi'].fillna(False).sum())} max_qfq_err={aud_df['qfq_err'].max():.2e}")


if __name__ == "__main__":
    main()
