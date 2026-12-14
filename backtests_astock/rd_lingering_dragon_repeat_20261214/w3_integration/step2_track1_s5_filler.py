#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step2_track1_s5_filler.py — Track 1: S5.0 main idle-day filler integration & crowding audit."""
from __future__ import annotations

import json, sys, time
from pathlib import Path
from typing import Any

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd

W3_DIR = Path(__file__).resolve().parent
W2_DIR = W3_DIR.parent / "w2_patterns"
if str(W3_DIR) not in sys.path:
    sys.path.insert(0, str(W3_DIR))

from _w3_joint_eval import eval_s5_idle_filler, load_track1_fast_ctx, _win_stats  # noqa: E402
from _w3_exit_trees import sim_exit_tree  # noqa: E402
import _common_26h2 as c26  # noqa: E402


def _build_t1_0925_variant(df: pd.DataFrame, stk_map: dict[str, dict[str, Any]], ctx_m: dict[str, Any]) -> pd.DataFrame:
    rows = []
    for r in df.to_dict("records"):
        c6 = str(r["code6"]).zfill(6)
        bd = str(r["buy_date"])[:10]
        stk = stk_map.get(c6)
        if not stk or bd not in stk["d2i"]:
            continue
        b0 = stk["d2i"][bd]
        ex = sim_exit_tree(stk, b0, c6, "E1_T1_0925", ctx_m["idx_maps"]["sh000300"], [], [], fee_rt=0.0080)
        if not ex["ok"]:
            continue
        r2 = dict(r)
        r2["exit_date"] = ex["exit_date"]
        r2["exit_hhmm"] = ex["exit_hhmm"]
        r2["net_ret_080"] = ex["net_ret"]
        r2["mtm_pairs_json"] = json.dumps(ex["mtm"])
        rows.append(r2)
    return pd.DataFrame(rows)


def _load_stk_map(codes: set[str]) -> dict[str, dict[str, Any]]:
    import pyarrow.parquet as pq
    cols = ["date", "code6", "mkt", "open", "high", "close", "pre_close", "adj_close", "qfq_factor", "is_zt", "is_dt", "is_yizi"]
    sfc = pq.read_table(c26.SFC_PQ, columns=cols, filters=[("code6", "in", sorted(codes))]).to_pandas()
    sfc["date"] = sfc["date"].astype(str).str[:10]
    sfc["code6"] = sfc["code6"].astype(str).str.zfill(6)
    sfc = sfc.sort_values(["code6", "date"], kind="mergesort").reset_index(drop=True)
    out = {}
    for c6, g in sfc.groupby("code6", sort=False):
        dts = g["date"].tolist()
        ac = g["adj_close"].to_numpy(float)
        ma5 = pd.Series(ac).rolling(5, min_periods=5).mean().to_numpy(float)
        out[str(c6)] = {
            "dates": dts, "d2i": {d: i for i, d in enumerate(dts)},
            "open": g["open"].to_numpy(float), "high": g["high"].to_numpy(float),
            "close": g["close"].to_numpy(float), "pre_close": g["pre_close"].to_numpy(float),
            "adj_close": ac, "qfq_factor": g["qfq_factor"].to_numpy(float),
            "is_zt": g["is_zt"].fillna(False).to_numpy(bool),
            "is_dt": g["is_dt"].fillna(False).to_numpy(bool),
            "is_yz": g["is_yizi"].fillna(False).to_numpy(bool),
            "ma5_adj": ma5, "mkt": str(g["mkt"].iloc[-1]),
        }
    return out


def _flatten(res: dict[str, Any]) -> dict[str, Any]:
    row = {
        "tag": res["tag"], "fill_M2": res["fill_n_M2"], "fill_M3": res["fill_n_M3"],
        "drop_M2": res["drop_M2"], "casc_M2": res["casc_M2"], "stC_M2": res["stC_M2"], "st1_M2": res["st1_M2"],
        "drop_M3": res["drop_M3"], "casc_M3": res["casc_M3"], "stC_M3": res["stC_M3"], "st1_M3": res["st1_M3"],
    }
    for wk in ("P1a", "P1b", "M2", "P2", "P3", "P4", "M3"):
        d = res[wk]
        row[f"{wk}_n"] = d["n"]
        row[f"{wk}_wr"] = d["wr%"]
        row[f"{wk}_80x"] = d["nav_80x"]
        row[f"{wk}_120x"] = d["nav_120x"]
        row[f"{wk}_mdd80"] = d["mdd_80%"]
        row[f"{wk}_mdd120"] = d["mdd_120%"]
        row[f"{wk}_ex300"] = d["ex300_80x"]
    return row


def main() -> None:
    t0 = time.time()
    t1_ctx = load_track1_fast_ctx()
    cache = t1_ctx["cache"]
    hi_l = cache["cal_l"][-1]
    base_row = {
        "tag": "00_S5_CLEAN_BASE", "fill_M2": 0, "fill_M3": 0,
        "drop_M2": 0, "casc_M2": 0, "stC_M2": round(float(np.prod(1.0 + cache["r2_p13"]["dr"])), 2),
        "st1_M2": round(float(np.prod(1.0 + cache["r2_p13"]["dr"])), 2),
        "drop_M3": 0, "casc_M3": 0, "stC_M3": round(float(np.prod(1.0 + cache["r3_clean"]["dr"])), 2),
        "st1_M3": round(float(np.prod(1.0 + cache["r3_clean"]["dr"])), 2),
    }
    for wk, r_ep, lo, hi in [
        ("P1a", cache["r2_p13"], "2021-11-16", "2024-09-23"),
        ("P1b", cache["r2_p13"], "2024-09-24", "2024-12-31"),
        ("M2", cache["r2_p13"], "2021-11-16", "2024-12-31"),
        ("P2", cache["r3_clean"], "2025-02-13", "2025-12-31"),
        ("P3", cache["r3_clean"], "2026-01-01", hi_l),
        ("P4", cache["r3_clean"], "2026-07-01", hi_l),
        ("M3", cache["r3_clean"], "2025-02-13", hi_l),
    ]:
        d = _win_stats(r_ep, lo, hi)
        base_row[f"{wk}_n"], base_row[f"{wk}_wr"] = d["n"], d["wr%"]
        base_row[f"{wk}_80x"], base_row[f"{wk}_120x"] = d["nav_80x"], d["nav_120x"]
        base_row[f"{wk}_mdd80"], base_row[f"{wk}_mdd120"] = d["mdd_80%"], d["mdd_120%"]
        base_row[f"{wk}_ex300"] = d["ex300_80x"]

    df_all = pd.read_parquet(W2_DIR / "top_candidates_trades.parquet")
    ctx_m = c26.load_market_context()
    stk_map = _load_stk_map(set(df_all["code6"].astype(str).str.zfill(6)))

    cands = [
        ("C1_DeepDip", df_all[df_all["pattern_id"] == "C1_FamA_20cm_DeepDip_ZT93"], True),
        ("C1b_DeepDipBroad", df_all[df_all["pattern_id"] == "C1b_FamA_20cm_DeepDip_Broad"], True),
        ("C3_AbnCtrl_Full", df_all[df_all["pattern_id"] == "C3_FamC_AbnCtrl_Wave2_T3C"], False),
        ("C3_AbnCtrl_A14", df_all[(df_all["pattern_id"] == "C3_FamC_AbnCtrl_Wave2_T3C") & df_all["a14_pass"]], False),
        ("C4_ZYDL_Flat", df_all[df_all["pattern_id"] == "C4_FamE_ZYDL_FlatOpen_T3C"], False),
        ("C2b_PlatGap", df_all[df_all["pattern_id"] == "C2b_FamB_All_Plat_VolExp_Gap"], False),
        ("C5_TGB_Bull", df_all[df_all["pattern_id"] == "C5_FamF_TGB_CoreBull_NoBear"], False),
        ("C4b_ZYDL_Dip", df_all[df_all["pattern_id"] == "C4b_FamE_ZYDL_DropDip_T1C"], False),
    ]
    rows = [base_row]
    for cname, sub, is_20cm in cands:
        res_nat = eval_s5_idle_filler(t1_ctx, f"{cname}_NATIVE", sub, keep_zt_yield=False)
        rows.append(_flatten(res_nat))
        if is_20cm:
            res_kz = eval_s5_idle_filler(t1_ctx, f"{cname}_KEEPZT", sub, keep_zt_yield=True)
            rows.append(_flatten(res_kz))
        sub_t1 = _build_t1_0925_variant(sub, stk_map, ctx_m)
        res_t1 = eval_s5_idle_filler(t1_ctx, f"{cname}_T1_0925", sub_t1, keep_zt_yield=False)
        rows.append(_flatten(res_t1))

    out_df = pd.DataFrame(rows)
    out_df.to_csv(W3_DIR / "track1_s5_filler_results.csv", index=False)
    print(f"[TRACK 1 DONE in {time.time()-t0:.1f}s] rows={len(out_df)}")
    cols = ["tag", "fill_M2", "drop_M2", "casc_M2", "M2_80x", "stC_M2", "fill_M3", "drop_M3", "casc_M3", "P2_80x", "P3_80x", "P4_80x", "M3_80x", "M3_120x", "stC_M3", "st1_M3", "M3_mdd80"]
    print(out_df[cols].to_string(index=False))


if __name__ == "__main__":
    main()

