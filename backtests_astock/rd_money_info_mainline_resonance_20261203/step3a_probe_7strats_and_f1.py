#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step3a_probe_7strats_and_f1.py
==============================
1. Attach strictly-PIT (sig_date <= buy_date-1) mainline reflexivity features to:
   - All 7 active V23.1 strategies (20cm, 3to4, 1to2, 2to3, high, 4to5, fangong)
   - Both full candidate pools (rd038 + fg) AND V23.1 eligible pools (research_assets_full)
   - Reconstructed 5Y (2021-2026) F1 (20cm sealed ZT + LHB Inst >= 0.8yi) + official 2026 F1 CSV
2. Evaluate IS (<= 2024-12-31) FIRST, then blind OOS (2025-01-01..2026-12-02) & Y2026!
"""
from __future__ import annotations

import bisect
import json
import os
import pickle
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.dataset as ds

assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
OUT_DIR = Path(__file__).resolve().parent
CACHE_DIR = OUT_DIR / "_cache"

RD038_PKL = SIM / "backtests_astock2/rd038_grand_bundle_assembly_20261126/_cache/rd038_master_cache.pkl"
RA_PKL = SIM / "backtests_astock/rd_intraday_sell_deepening_20261203/_cache/research_assets_full.pkl"
V231_FEAT_PKL = SIM / "backtests_astock/rd_v231_theme_upgrade_20261203/_cache/pit_features_full.pkl"
F1_CSV = SIM / "backtests_astock/rd_native_monster_archetypes_20261203/trades_F1_20cm_ZT_Inst08.csv"
A_DAILY_PQ = SIM / "data/cn_hk_price_db/a_daily.parquet"
A_DELISTED_PQ = SIM / "data/cn_hk_price_db/a_delisted_daily.parquet"
IDX_CACHE_JSON = SIM / "backtests_astock/sandbox_lab/index_klines_5y_cache.json"


class MainlineFeatureLookup:
    """Strictly PIT lookup of daily_mainline_reflexivity_pit.parquet onto (sig_date, c6)."""

    def __init__(self, cutoff: str = "2026-12-02") -> None:
        tag = cutoff.replace("-", "")
        npz = np.load(CACHE_DIR / f"stock_theme_pit_{tag}.npz", allow_pickle=True)
        self.cal = list(npz["cal"])
        self.d2i = {d: i for i, d in enumerate(self.cal)}
        self.codes = list(npz["codes"])
        self.c2j = {c: j for j, c in enumerate(self.codes)}
        self.sw2_list = list(npz["sw2_list"])
        self.sub_ids = list(npz["sub_ids"])
        self.stock_sw2 = npz["stock_sw2"]
        self.sub_mask = npz["sub_mask"]

        df_sc = pd.read_parquet(OUT_DIR / "daily_mainline_reflexivity_pit.parquet")
        df_sc = df_sc[df_sc["trade_date"] <= cutoff].copy()
        self.sw2_lu: dict[tuple[str, str], dict[str, Any]] = {}
        self.sub_lu: dict[tuple[str, str], dict[str, Any]] = {}
        for r in df_sc.to_dict("records"):
            key = (str(r["trade_date"]), str(r["theme_id"]))
            if r["theme_layer"] == "SW2":
                self.sw2_lu[key] = r
            else:
                self.sub_lu[key] = r

    def attach(self, df: pd.DataFrame, code_col: str = "c6", sig_col: str | None = "sig_date", buy_col: str = "buy_date") -> pd.DataFrame:
        rows = []
        cal, d2i, c2j = self.cal, self.d2i, self.c2j
        for r in df.itertuples(index=False):
            c6 = str(getattr(r, code_col)).split("|")[0].zfill(6)
            bdt = str(getattr(r, buy_col))[:10]
            sdt = str(getattr(r, sig_col))[:10] if (sig_col and hasattr(r, sig_col) and getattr(r, sig_col)) else ""
            if not sdt or sdt >= bdt:
                bi = bisect.bisect_left(cal, bdt) - 1
                sdt = cal[bi] if bi >= 0 else ""
            ti = d2i.get(sdt)
            j = c2j.get(c6)
            if ti is None or j is None:
                rows.append({
                    "ml_ok": 0, "sw2_t4": 50.0, "sw2_t2": 50.0, "sw2_brk": 0, "sw2_q": "Q0_Neutral",
                    "best_sub_t4": 50.0, "best_sub_t4_nobrk": 50.0, "best_sub_t2": 50.0, "best_sub_sp": 0.0,
                    "best_sub_brk": 0, "best_sub_bcn08": 0, "best_sub_bcn05": 0, "best_sub_q": "Q0_Neutral",
                    "all_q3_noise": 0, "any_q1_res": 0, "any_q4_bleed": 0, "any_brk": 0, "any_bcn08": 0, "any_bcn05": 0,
                    "dual_t4": 50.0, "dual_t4_nobrk": 50.0, "dual_t2": 50.0,
                })
                continue

            sw2_i = int(self.stock_sw2[ti, j])
            sw2_nm = self.sw2_list[sw2_i] if sw2_i >= 0 else ""
            sw_r = self.sw2_lu.get((sdt, sw2_nm), {})
            sw_t4 = float(sw_r.get("score_track4_reflex", 50.0))
            sw_t4_nb = float(sw_r.get("score_t4_no_brk_pen", sw_t4))
            sw_t2 = float(sw_r.get("score_track2_money", 50.0))
            sw_brk = int(sw_r.get("F_spiral_break_alert", 0))
            sw_b08 = int(sw_r.get("F_beacon_20cm_08_cnt_2d", 0))
            sw_b05 = int(sw_r.get("F_beacon_20cm_05_cnt_2d", 0))
            sw_q = str(sw_r.get("quadrant", "Q0_Neutral"))

            mval = int(self.sub_mask[ti, j])
            sub_recs = []
            for si, tid in enumerate(self.sub_ids):
                if (mval >> si) & 1:
                    sr = self.sub_lu.get((sdt, tid))
                    if sr:
                        sub_recs.append(sr)
            if sub_recs:
                best_sr = max(sub_recs, key=lambda x: float(x["score_track4_reflex"]))
                best_sr_nb = max(sub_recs, key=lambda x: float(x["score_t4_no_brk_pen"]))
                bs_t4 = float(best_sr["score_track4_reflex"])
                bs_t4_nb = float(best_sr_nb["score_t4_no_brk_pen"])
                bs_t2 = float(max(x["score_track2_money"] for x in sub_recs))
                bs_sp = float(max(x["F_news_to_flow_spiral"] for x in sub_recs))
                bs_brk = int(best_sr["F_spiral_break_alert"])
                bs_b08 = int(max(x["F_beacon_20cm_08_cnt_2d"] for x in sub_recs))
                bs_b05 = int(max(x["F_beacon_20cm_05_cnt_2d"] for x in sub_recs))
                bs_q = str(best_sr["quadrant"])
                all_q3 = int(all(x["quadrant"] == "Q3_EmptyNoise" for x in sub_recs))
                any_q1 = int(any(x["quadrant"] == "Q1_Resonance" for x in sub_recs))
                any_q4 = int(any(x["quadrant"] == "Q4_BleedSource" for x in sub_recs))
                any_brk = int(any(x["F_spiral_break_alert"] == 1 for x in sub_recs) or sw_brk == 1)
                any_b08 = int(bs_b08 >= 1 or sw_b08 >= 1)
                any_b05 = int(bs_b05 >= 1 or sw_b05 >= 1)
                dual_t4 = 0.65 * bs_t4 + 0.35 * sw_t4
                dual_t4_nb = 0.65 * bs_t4_nb + 0.35 * sw_t4_nb
                dual_t2 = 0.65 * bs_t2 + 0.35 * sw_t2
            else:
                bs_t4, bs_t4_nb, bs_t2, bs_sp = sw_t4, sw_t4_nb, sw_t2, float(sw_r.get("F_news_to_flow_spiral", 0.0))
                bs_brk, bs_b08, bs_b05, bs_q = sw_brk, sw_b08, sw_b05, sw_q
                all_q3 = int(sw_q == "Q3_EmptyNoise")
                any_q1 = int(sw_q == "Q1_Resonance")
                any_q4 = int(sw_q == "Q4_BleedSource")
                any_brk = sw_brk
                any_b08 = int(sw_b08 >= 1)
                any_b05 = int(sw_b05 >= 1)
                dual_t4, dual_t4_nb, dual_t2 = sw_t4, sw_t4_nb, sw_t2

            rows.append({
                "ml_ok": 1, "sw2_t4": round(sw_t4, 2), "sw2_t2": round(sw_t2, 2), "sw2_brk": sw_brk, "sw2_q": sw_q,
                "best_sub_t4": round(bs_t4, 2), "best_sub_t4_nobrk": round(bs_t4_nb, 2), "best_sub_t2": round(bs_t2, 2),
                "best_sub_sp": round(bs_sp, 2), "best_sub_brk": bs_brk, "best_sub_bcn08": bs_b08, "best_sub_bcn05": bs_b05,
                "best_sub_q": bs_q, "all_q3_noise": all_q3, "any_q1_res": any_q1, "any_q4_bleed": any_q4,
                "any_brk": any_brk, "any_bcn08": any_b08, "any_bcn05": any_b05,
                "dual_t4": round(dual_t4, 2), "dual_t4_nobrk": round(dual_t4_nb, 2), "dual_t2": round(dual_t2, 2),
            })
        return pd.concat([df.reset_index(drop=True), pd.DataFrame(rows)], axis=1)


def eval_1slot_simple(df: pd.DataFrame, rank_col: str, ret_col: str = "net_ret_030") -> dict[str, Any]:
    if df.empty:
        return {"n": 0, "wr": 0.0, "mean": 0.0, "mult": 1.0, "mdd": 0.0}
    srt = df.sort_values(["buy_date", rank_col, "c6"], ascending=[True, False, True], kind="mergesort")
    kept, free_ex = [], ""
    for bdt, grp in srt.groupby("buy_date", sort=True):
        if free_ex and bdt <= free_ex:
            continue
        row = grp.iloc[0]
        kept.append(row)
        free_ex = str(row["exit_date"])[:10]
    kdf = pd.DataFrame(kept)
    r = kdf[ret_col].to_numpy(float)
    eq = np.cumprod(1.0 + r)
    pk = np.maximum.accumulate(np.r_[1.0, eq])[1:]
    mdd = float(np.max((pk - eq) / pk) * 100.0) if len(eq) else 0.0
    return {
        "n": int(len(r)),
        "wr": round(float((r > 0).mean() * 100.0), 1),
        "mean": round(float(r.mean() * 100.0), 2),
        "mult": round(float(eq[-1]), 3),
        "mdd": round(mdd, 1),
    }


def eval_multi_days(df: pd.DataFrame, base_col: str, new_col: str, ret_col: str = "net_ret_030") -> dict[str, Any]:
    vc = df["buy_date"].value_counts()
    mdts = set(vc[vc >= 2].index)
    sub = df[df["buy_date"].isin(mdts)].copy()
    if sub.empty:
        return {"n_days": 0}
    b_top = sub.sort_values(["buy_date", base_col, "c6"], ascending=[True, False, True], kind="mergesort").groupby("buy_date").head(1)
    n_top = sub.sort_values(["buy_date", new_col, "c6"], ascending=[True, False, True], kind="mergesort").groupby("buy_date").head(1)

    def _sm(g: pd.DataFrame, lo: str, hi: str) -> dict[str, Any]:
        w = g[(g["buy_date"] >= lo) & (g["buy_date"] <= hi)]
        r = w[ret_col].to_numpy(float)
        if not len(r):
            return {"n": 0, "wr": 0.0, "mean": 0.0, "mult": 1.0}
        return {"n": int(len(r)), "wr": round(float((r > 0).mean() * 100.0), 1), "mean": round(float(r.mean() * 100.0), 2), "mult": round(float(np.prod(1.0 + r)), 3)}

    return {
        "n_days": len(mdts),
        "base": {"FULL": _sm(b_top, "2021-01-01", "2026-12-02"), "IS": _sm(b_top, "2021-01-01", "2024-12-31"), "OOS": _sm(b_top, "2025-01-01", "2026-12-02"), "Y26": _sm(b_top, "2026-01-01", "2026-12-02")},
        "new": {"FULL": _sm(n_top, "2021-01-01", "2026-12-02"), "IS": _sm(n_top, "2021-01-01", "2024-12-31"), "OOS": _sm(n_top, "2025-01-01", "2026-12-02"), "Y26": _sm(n_top, "2026-01-01", "2026-12-02")},
        "diffs": int((b_top["c6"].to_numpy() != n_top["c6"].to_numpy()).sum()),
    }


def build_5y_f1_20cm_zt_inst08(ml: MainlineFeatureLookup) -> pd.DataFrame:
    """Reconstruct 5Y (2021-2026) F1: 20cm sealed ZT + LHB Inst >= 0.8yi, D4_Close exit, 30bps."""
    npz = np.load(CACHE_DIR / "stock_theme_pit_20261202.npz", allow_pickle=True)
    cal = list(npz["cal"])
    d2i = {d: i for i, d in enumerate(cal)}
    codes = list(npz["codes"])
    c2j = {c: j for j, c in enumerate(codes)}
    is_20 = npz["is_20"]
    is_zt = npz["is_zt"]
    inst_net = npz["lhb_inst_net_yi"]

    sig_t, sig_j = np.where(is_20[None, :] & is_zt & (inst_net >= 0.8))
    need_c6 = {codes[j] for j in sig_j}

    cols = ["date", "ticker", "open", "high", "low", "close", "adj_close", "volume"]
    p1 = ds.dataset(A_DAILY_PQ).scanner(columns=cols).to_table().to_pandas()
    p2 = ds.dataset(A_DELISTED_PQ).scanner(columns=cols).to_table().to_pandas() if A_DELISTED_PQ.exists() else pd.DataFrame()
    px_df = pd.concat([p1, p2], ignore_index=True)
    px_df["c6"] = px_df["ticker"].astype(str).str[:6]
    px_df = px_df[px_df["c6"].isin(need_c6) & px_df["ticker"].str.endswith((".SH", ".SZ")) & (px_df["close"] > 0)].copy()
    px_df["dt"] = pd.to_datetime(px_df["date"]).dt.strftime("%Y-%m-%d")
    px_df = px_df.sort_values(["c6", "dt"]).drop_duplicates(["c6", "dt"], keep="first")
    by_c = {c6: g.reset_index(drop=True) for c6, g in px_df.groupby("c6")}

    rows = []
    for t_s, j_s in zip(sig_t, sig_j):
        sdt = cal[t_s]
        c6 = codes[j_s]
        g = by_c.get(c6)
        if g is None:
            continue
        idxs = g.index[g["dt"] == sdt].tolist()
        if not idxs:
            continue
        si = idxs[0]
        if si + 1 >= len(g):
            continue
        ei = si + 1
        r_in = g.iloc[ei]
        if float(r_in["volume"]) <= 0 or float(r_in["open"]) <= 0:
            continue
        # Exclude T+1 yizi up/down
        prev_c = float(g.iloc[si]["adj_close"])
        adj_f_in = float(r_in["adj_close"]) / float(r_in["close"])
        op_adj = float(r_in["open"]) * adj_f_in
        hi_adj = float(r_in["high"]) * adj_f_in
        lo_adj = float(r_in["low"]) * adj_f_in
        op_pct = op_adj / prev_c - 1.0
        if (abs(hi_adj - lo_adj) <= max(hi_adj * 1e-4, 1e-4)) and abs(op_pct) >= 0.195:
            continue
        tgt = ei + 3  # D4_Close (entry day = D1)
        if tgt >= len(g):
            continue
        # Check dt_defer
        k = tgt
        while k < len(g):
            rk = g.iloc[k]
            pk = float(g.iloc[k - 1]["adj_close"])
            if float(rk["volume"]) > 0 and (float(rk["adj_close"]) / pk - 1.0 > -0.195):
                px_out = float(rk["adj_close"])
                ex_dt = str(rk["dt"])
                break
            k += 1
        else:
            continue
        net030 = (px_out / op_adj) * (1.0 - 0.0030) - 1.0
        rows.append({
            "c6": c6, "sig_date": sdt, "buy_date": str(r_in["dt"]), "exit_date": ex_dt,
            "inst_net_yi": round(float(inst_net[t_s, j_s]), 3),
            "op_pct": round(op_pct, 4), "net_ret_030": round(float(net030), 6),
        })
    f1_5y = pd.DataFrame(rows).sort_values(["buy_date", "inst_net_yi"], ascending=[True, False]).reset_index(drop=True)
    return ml.attach(f1_5y, code_col="c6", sig_col="sig_date", buy_col="buy_date")


def main() -> None:
    t0 = time.time()
    ml = MainlineFeatureLookup("2026-12-02")
    ra = pickle.load(open(RA_PKL, "rb"))
    rd38 = pickle.load(open(RD038_PKL, "rb"))
    v231_f = pickle.load(open(V231_FEAT_PKL, "rb"))

    # 1. Inspect All 7 Strategies in V23.1 Eligible Pools + Multi-stock Collision Days
    print("=== [PART 1] ALL 7 MAIN STRATEGIES: MULTI-STOCK RANKING & GATE TESTS ===", flush=True)

    # First: 20cm full rd38 (V11>=80, V23_Stack, and V23.1 elig)
    d20 = rd38["pools_ext"]["20cm"].copy()
    d20["c6"] = d20["code"].astype(str).str.zfill(6)
    d20["buy_date"] = d20["buy_date"].astype(str).str[:10]
    d20["sig_date"] = d20["sig_date"].astype(str).str[:10]
    d20["sc_v11"] = d20["orig_score"].astype(float)
    d20["sc_v23"] = np.where(d20["buy_date"] < "2023-01-03", np.where(d20["orig_score"] >= 82.0, d20["orig_score"], -999.0), rd38["sc20_aligned"]["stack_c50_avg"])
    d20_ml = ml.attach(d20, code_col="c6", sig_col="sig_date", buy_col="buy_date")
    # Merge V23.1 delta_thm
    d20_v231 = v231_f["20cm"][["buy_date", "c6", "delta_thm"]].drop_duplicates(["buy_date", "c6"])
    d20_ml = d20_ml.merge(d20_v231, on=["buy_date", "c6"], how="left")
    d20_ml["delta_thm"] = d20_ml["delta_thm"].fillna(0.0)
    d20_ml["sc_v231_pass"] = d20_ml["sc_v23"] + d20_ml["delta_thm"]

    # Test additive mainline rankings on 20cm multi-stock days
    for label, mask, base_c in [
        ("20cm_V11>=80", d20_ml["sc_v11"] >= 80.0, "sc_v11"),
        ("20cm_V23_Stack>=80", d20_ml["sc_v23"] >= 80.0, "sc_v23"),
        ("20cm_V231_Pass>=80", d20_ml["sc_v231_pass"] >= 80.0, "sc_v23"),
    ]:
        sub = d20_ml[mask].copy()
        print(f"\n--- {label} (total={len(sub)}) ---")
        for mult_k in [0.10, 0.20, 0.35]:
            sub["rk_dual_t4"] = sub[base_c] + mult_k * (sub["dual_t4"] - 50.0)
            sub["rk_dual_nb"] = sub[base_c] + mult_k * (sub["dual_t4_nobrk"] - 50.0)
            sub["rk_t2"] = sub[base_c] + mult_k * (sub["dual_t2"] - 50.0)
            for r_nm in ["rk_dual_t4", "rk_dual_nb", "rk_t2"]:
                md = eval_multi_days(sub, base_c, r_nm)
                print(f"  k={mult_k:.2f} {r_nm:10s} | diffs={md['diffs']:2d}/{md['n_days']} | IS:{md['base']['IS']['mult']}->{md['new']['IS']['mult']} | OOS:{md['base']['OOS']['mult']}->{md['new']['OOS']['mult']} | Y26:{md['base']['Y26']['mult']}->{md['new']['Y26']['mult']}")
        # Also pure dual_t4 sorting & pure beacon bonus
        sub["rk_pure_t4"] = sub["dual_t4"]
        sub["rk_bcn"] = sub[base_c] + 5.0 * sub["any_bcn08"]
        for r_nm in ["rk_pure_t4", "rk_bcn"]:
            md = eval_multi_days(sub, base_c, r_nm)
            print(f"  {r_nm:17s} | diffs={md['diffs']:2d}/{md['n_days']} | IS:{md['base']['IS']['mult']}->{md['new']['IS']['mult']} | OOS:{md['base']['OOS']['mult']}->{md['new']['OOS']['mult']} | Y26:{md['base']['Y26']['mult']}->{md['new']['Y26']['mult']}")

        # Gate / Veto tests on 20cm
        for g_nm, gm in [
            ("Base", np.ones(len(sub), dtype=bool)),
            ("Drop_AllQ3Noise", sub["all_q3_noise"] == 0),
            ("Drop_Q4Bleed", sub["any_q4_bleed"] == 0),
            ("Drop_AnyBrk", sub["any_brk"] == 0),
            ("Keep_DualT4>=40", sub["dual_t4"] >= 40.0),
            ("Keep_DualT4>=45", sub["dual_t4"] >= 45.0),
            ("Keep_Q1_or_Q2", (sub["any_q1_res"] == 1) | (sub["best_sub_q"] == "Q2_StealthFlow")),
        ]:
            s_is = eval_1slot_simple(sub[(sub["buy_date"] <= "2024-12-31") & gm], base_c)
            s_oos = eval_1slot_simple(sub[(sub["buy_date"] >= "2025-01-01") & gm], base_c)
            s_26 = eval_1slot_simple(sub[(sub["buy_date"] >= "2026-01-01") & gm], base_c)
            print(f"  Gate {g_nm:16s} | IS:n={s_is['n']:3d} wr={s_is['wr']:4.1f}% {s_is['mult']:6.2f}x | OOS:n={s_oos['n']:2d} wr={s_oos['wr']:4.1f}% {s_oos['mult']:5.2f}x mdd={s_oos['mdd']:4.1f}% | 26:{s_26['mult']:4.2f}x")

    # Test remaining 5 eligible strategies in research_assets_full: 3to4, 1to2, 2to3, high, 4to5
    for st in ["3to4", "1to2", "2to3", "high", "4to5"]:
        df_st = ra["elig_pools"][st].copy()
        df_st["c6"] = df_st["code"].astype(str).str.zfill(6)
        df_st["buy_date"] = df_st["buy_date"].astype(str).str[:10]
        sc_col = "score_v231" if "score_v231" in df_st.columns else ("score" if "score" in df_st.columns else "base_score")
        df_st["_sc"] = df_st[sc_col].astype(float)
        st_ml = ml.attach(df_st, code_col="c6", sig_col="sig_date" if "sig_date" in df_st.columns else None, buy_col="buy_date")
        print(f"\n--- {st} (elig n={len(st_ml)}) ---")
        if (st_ml["buy_date"].value_counts() >= 2).sum() >= 3:
            for mult_k in [0.20, 0.50]:
                st_ml["rk_new"] = st_ml["_sc"] + mult_k * (st_ml["dual_t4"] - 50.0)
                md = eval_multi_days(st_ml, "_sc", "rk_new")
                print(f"  MultiSort k={mult_k:.2f} (days={md['n_days']}, diffs={md['diffs']}) | IS:{md['base']['IS']['mult']}->{md['new']['IS']['mult']} | OOS:{md['base']['OOS']['mult']}->{md['new']['OOS']['mult']}")
        for g_nm, gm in [
            ("Base", np.ones(len(st_ml), dtype=bool)),
            ("Drop_AllQ3Noise", st_ml["all_q3_noise"] == 0),
            ("Drop_Q4Bleed", st_ml["any_q4_bleed"] == 0),
            ("Drop_AnyBrk", st_ml["any_brk"] == 0),
            ("Keep_DualT4>=40", st_ml["dual_t4"] >= 40.0),
            ("Keep_DualT4>=50", st_ml["dual_t4"] >= 50.0),
            ("Keep_Beacon05", st_ml["any_bcn05"] == 1),
        ]:
            s_is = eval_1slot_simple(st_ml[(st_ml["buy_date"] <= "2024-12-31") & gm], "_sc")
            s_oos = eval_1slot_simple(st_ml[(st_ml["buy_date"] >= "2025-01-01") & gm], "_sc")
            print(f"  Gate {g_nm:16s} | IS:n={s_is['n']:3d} wr={s_is['wr']:4.1f}% {s_is['mult']:6.2f}x mdd={s_is['mdd']:4.1f}% | OOS:n={s_oos['n']:2d} wr={s_oos['wr']:4.1f}% {s_oos['mult']:5.2f}x mdd={s_oos['mdd']:4.1f}%")

    # Test Fangong (Tape17 & Union22)
    fg = v231_f["fangong"].copy()
    fg["sc_v231"] = fg["M4_PureTape_Integer"].astype(float) + fg["delta_thm"].astype(float)
    fg_ml = ml.attach(fg, code_col="c6", sig_col="t0_date", buy_col="buy_date")
    print("\n--- fangong (Tape17 & Union22) ---")
    for c_nm, mask_c in [("Tape17", fg_ml["in_tape17"]), ("Union22", fg_ml["in_union22"])]:
        sub_fg = fg_ml[mask_c].copy()
        for mult_k in [0.0, 0.05, 0.15]:
            sub_fg["rk"] = sub_fg["sc_v231"] + mult_k * (sub_fg["dual_t4"] - 50.0)
            top3 = sub_fg.sort_values(["t0_date", "rk", "ticker"], ascending=[True, False, True], kind="mergesort").groupby("t0_date").head(3)
            w_ret = top3.groupby("t0_date")["ret_h5"].mean()
            w_dt = top3.groupby("t0_date")["buy_date"].first()
            w_is = w_ret[w_dt <= "2024-12-31"]
            w_oos = w_ret[w_dt >= "2025-01-01"]
            print(f"  {c_nm:7s} k={mult_k:.2f} | IS(n={len(w_is):2d}): mean={w_is.mean()*100:+.2f}% mult={np.prod(1+w_is):.3f}x | OOS(n={len(w_oos):2d}): mean={w_oos.mean()*100:+.2f}% mult={np.prod(1+w_oos):.3f}x")

    # 2. Mutual Feeding Direction 2: F1 (20cm ZT + LHB Inst >= 0.8yi)
    print("\n=== [PART 2] MUTUAL FEEDING DIR 2: F1 (20cm ZT + Inst >= 0.8yi) 5Y & 2026 ===", flush=True)
    f1_5y = build_5y_f1_20cm_zt_inst08(ml)
    f1_csv = pd.read_csv(F1_CSV, dtype={"code": str})
    f1_csv["c6"] = f1_csv["code"].str.zfill(6)
    f1_csv["buy_date"] = f1_csv["entry_date"]
    f1_csv["net_ret_030"] = f1_csv["net030"] / 100.0
    f1_csv_ml = ml.attach(f1_csv, code_col="c6", sig_col="signal_date", buy_col="buy_date")
    f1_csv_ml["ym"] = f1_csv_ml["signal_date"].str[:7]

    print(f"Reconstructed 5Y F1 n={len(f1_5y)} (2026 n={(f1_5y['sig_date']>='2026-01-01').sum()} vs official CSV n={len(f1_csv_ml)})")
    for name_ds, d_f1 in [("5Y_Reconstructed", f1_5y), ("2026_Official_CSV", f1_csv_ml)]:
        print(f"\n[{name_ds}]")
        for flt_nm, fm in [
            ("Base_All", np.ones(len(d_f1), dtype=bool)),
            ("DualT4>=50", d_f1["dual_t4"] >= 50.0),
            ("DualT4>=55", d_f1["dual_t4"] >= 55.0),
            ("Q1_or_Q2_only", (d_f1["any_q1_res"] == 1) | (d_f1["best_sub_q"] == "Q2_StealthFlow")),
            ("Q1_Res_only", d_f1["any_q1_res"] == 1),
            ("No_SpiralBreak", d_f1["any_brk"] == 0),
            ("No_Q3Noise_No_Q4Bleed", (d_f1["all_q3_noise"] == 0) & (d_f1["any_q4_bleed"] == 0)),
            ("DualT4>=50_NoBrk", (d_f1["dual_t4"] >= 50.0) & (d_f1["any_brk"] == 0)),
            ("Spiral>0", d_f1["best_sub_sp"] > 0),
        ]:
            sub_f = d_f1[fm]
            if name_ds == "5Y_Reconstructed":
                s_is = eval_1slot_simple(sub_f[sub_f["buy_date"] <= "2024-12-31"], "inst_net_yi")
                s_oos = eval_1slot_simple(sub_f[sub_f["buy_date"] >= "2025-01-01"], "inst_net_yi")
                s_26 = eval_1slot_simple(sub_f[sub_f["buy_date"] >= "2026-01-01"], "inst_net_yi")
                print(f"  {flt_nm:22s} | IS(n={s_is['n']:3d} wr={s_is['wr']:4.1f}% {s_is['mult']:5.2f}x) | OOS(n={s_oos['n']:3d} wr={s_oos['wr']:4.1f}% {s_oos['mult']:5.2f}x mdd={s_oos['mdd']:4.1f}%) | 26(n={s_26['n']:2d} {s_26['mult']:4.2f}x)")
            else:
                ew_all = sub_f.groupby("buy_date")["net_ret_030"].mean()
                s1 = eval_1slot_simple(sub_f, "lhb_inst_net_yi")
                s_1012 = eval_1slot_simple(sub_f[sub_f["signal_date"] >= "2026-10-01"], "lhb_inst_net_yi")
                mar = sub_f[sub_f["ym"] == "2026-03"]["net_ret_030"]
                jul = sub_f[sub_f["ym"] == "2026-07"]["net_ret_030"]
                sep = sub_f[sub_f["ym"] == "2026-09"]["net_ret_030"]
                print(f"  {flt_nm:22s} | n={len(sub_f):3d} wr={(sub_f['net_ret_030']>0).mean()*100:4.1f}% avg={sub_f['net_ret_030'].mean()*100:+5.2f}% EW={np.prod(1+ew_all):.3f}x S1={s1['mult']:.3f}x(mdd={s1['mdd']:.1f}%) | 10-12:n={s_1012['n']:2d} {s_1012['mult']:.3f}x | M3:{len(mar)}({mar.mean()*100 if len(mar) else 0:+.1f}%) M7:{len(jul)}({jul.mean()*100 if len(jul) else 0:+.1f}%) M9:{len(sep)}({sep.mean()*100 if len(sep) else 0:+.1f}%)")

    print(f"\n[Step3a Probe finished in {time.time()-t0:.2f}s]")


if __name__ == "__main__":
    main()
