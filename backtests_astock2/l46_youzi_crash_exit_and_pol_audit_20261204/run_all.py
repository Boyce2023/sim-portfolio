#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""run_all.py — Orchestrate Group A & B rigorous backtests, truncation proof & deliverables."""
from __future__ import annotations

import ast
import gc
import json
import re
import sqlite3
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

OUT_DIR = Path(__file__).resolve().parent
if str(OUT_DIR) not in sys.path:
    sys.path.insert(0, str(OUT_DIR))

from audit_features import (  # noqa: E402
    IS_LO, VLT_HI, build_final_context, build_l45_queue, build_youzi_and_div_ctx, rss_mb,
)
from audit_sim import run_group_a_sim  # noqa: E402
from group_a_youzi_exit import build_group_a_specs, run_group_a_suite  # noqa: E402
from group_b_pol_audit import apply_group_b_scheme, build_group_b_specs, run_group_b_suite  # noqa: E402
from l46_final_schemes import FROZEN_FINAL_SPECS, apply_final_scheme, run_final_sim  # noqa: E402


def verify_truncation_20241231(
    ctx_full: dict[str, Any], yctx_full: dict[str, Any],
) -> dict[str, Any]:
    """Verify exact 2024-12-31 physical truncation parity (max_ret_diff == 0.0) across Group A & B."""
    t_cut = "2024-12-31"
    ctx_tr = build_final_context(t_cut, "trunc")
    yctx_tr = build_youzi_and_div_ctx(ctx_tr, t_cut)

    sp_champ = FROZEN_FINAL_SPECS["T10_Lean4_Spread"]
    ga_specs = build_group_a_specs()
    gb_specs = build_group_b_specs()

    # Check E0_BASE + key Group A variants
    sc_f, tr_f, tk_f, br_f, hd_f = apply_final_scheme(ctx_full, sp_champ)
    qd_f = build_l45_queue(ctx_full["b"], sc_f, tr_f, tk_f, sp_champ, ctx_full["rmaps"], VLT_HI, hd_arr=hd_f, br_arr=br_f)
    sc_t, tr_t, tk_t, br_t, hd_t = apply_final_scheme(ctx_tr, sp_champ)
    qd_t = build_l45_queue(ctx_tr["b"], sc_t, tr_t, tk_t, sp_champ, ctx_tr["rmaps"], t_cut, hd_arr=hd_t, br_arr=br_t)

    checks: dict[str, Any] = {}
    ga_check_ids = [
        "E0_BASE", "XA1_Naked", "XA3_FineTheme", "XB4_DomOnly",
        "XC1_True3B_YinCrash", "XC2_SpiralBreak_2D", "XC5_DomOnly_Resonance",
        "XM1a_DecayCut", "XM2a_WaveEnd_OwnWeak", "XD2_MarketConsToDiv", "XD3b_Combined_Weak",
    ]
    for xid in ga_check_ids:
        ecfg = ga_specs[xid]["cfg"]
        rf = run_group_a_sim(ctx_full["b"]["px"], qd_f, ctx_full["b"]["ma5"], ctx_full["b"]["ctx43"], yctx_full, IS_LO, VLT_HI, 30.0, 95.0, ecfg, True, -2.0, 4.5)["trades"]
        rt = run_group_a_sim(ctx_tr["b"]["px"], qd_t, ctx_tr["b"]["ma5"], ctx_tr["b"]["ctx43"], yctx_tr, IS_LO, t_cut, 30.0, 95.0, ecfg, True, -2.0, 4.5)["trades"]
        rf = rf[(rf["exit_date"].astype(str) <= t_cut) & (rf["exit_reason"] != "HOLDING_OPEN_EOD")] if not rf.empty else rf
        rt = rt[rt["exit_reason"] != "HOLDING_OPEN_EOD"] if not rt.empty else rt
        same_n = len(rf) == len(rt)
        max_d = float(np.max(np.abs(rf["ret"].to_numpy(float) - rt["ret"].to_numpy(float)))) if (same_n and len(rt) > 0) else (0.0 if same_n else 999.0)
        same_tk = bool((rf["code"].to_numpy() == rt["code"].to_numpy()).all()) if same_n else False
        checks[f"A_{xid}"] = {"n_trunc": int(len(rt)), "n_full": int(len(rf)), "exact_match": bool(same_n and same_tk and max_d < 1e-9), "max_ret_diff": round(max_d, 10)}

    gb_check_ids = ["B0_BASE", "PB1_M1_Rcnt2", "PB2a_NoPassiveETF_Block", "PB3a_POL_Spread5_MktStr", "PB4_DropPOL", "PB5b_POL_C3DD12_or_EW12"]
    for bid in gb_check_ids:
        bc = gb_specs[bid]
        sf, tf, kf, bf, hf = apply_group_b_scheme(ctx_full, yctx_full, sp_champ, bc)
        q_bf = build_l45_queue(ctx_full["b"], sf, tf, kf, sp_champ, ctx_full["rmaps"], VLT_HI, hd_arr=hf, br_arr=bf)
        st, tt, kt, bt, ht = apply_group_b_scheme(ctx_tr, yctx_tr, sp_champ, bc)
        q_bt = build_l45_queue(ctx_tr["b"], st, tt, kt, sp_champ, ctx_tr["rmaps"], t_cut, hd_arr=ht, br_arr=bt)
        rf = run_final_sim(ctx_full, q_bf, sp_champ, IS_LO, VLT_HI, 30.0, 95.0, True, -2.0, 4.5)["trades"]
        rt = run_final_sim(ctx_tr, q_bt, sp_champ, IS_LO, t_cut, 30.0, 95.0, True, -2.0, 4.5)["trades"]
        rf = rf[(rf["exit_date"].astype(str) <= t_cut) & (rf["exit_reason"] != "HOLDING_OPEN_EOD")] if not rf.empty else rf
        rt = rt[rt["exit_reason"] != "HOLDING_OPEN_EOD"] if not rt.empty else rt
        same_n = len(rf) == len(rt)
        max_d = float(np.max(np.abs(rf["ret"].to_numpy(float) - rt["ret"].to_numpy(float)))) if (same_n and len(rt) > 0) else (0.0 if same_n else 999.0)
        same_tk = bool((rf["code"].to_numpy() == rt["code"].to_numpy()).all()) if same_n else False
        checks[f"B_{bid}"] = {"n_trunc": int(len(rt)), "n_full": int(len(rf)), "exact_match": bool(same_n and same_tk and max_d < 1e-9), "max_ret_diff": round(max_d, 10)}

    del ctx_tr, yctx_tr
    gc.collect()
    return checks


def check_ast_guardrails() -> dict[str, Any]:
    py_files = sorted(OUT_DIR.glob("*.py"))
    yf_hits, fwd_hits, qoq_hits, sqlite_ro_ok = 0, 0, 0, True
    bad_yf = "yf" + "inance"
    pat_fwd = re.compile(r"\bfw" + r"d_[a-zA-Z0-9_]+\b")
    pat_qoq = re.compile(r"\bfund_cnt_" + r"qoq\b")
    for fp in py_files:
        src = fp.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(fp))
        for sub in ast.walk(tree):
            if isinstance(sub, ast.Import):
                yf_hits += sum(1 for a in sub.names if bad_yf in a.name)
            elif isinstance(sub, ast.ImportFrom):
                if sub.module and bad_yf in sub.module:
                    yf_hits += 1
        if fp.name != "run_all.py":
            fwd_hits += len(pat_fwd.findall(src))
            qoq_hits += len(pat_qoq.findall(src))
        if "sqlite3.connect" in src and "?mode=ro" not in src:
            sqlite_ro_ok = False
    return {"files_scanned": len(py_files), "yfinance_imports": yf_hits, "fwd_hits": fwd_hits, "qoq_hits": qoq_hits, "sqlite_ro_ok": sqlite_ro_ok}


def check_live_dec04_and_aug26(yctx: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
    """Inspect 2026-08-10..20 and 2026-12-01..04 divergence state & 688630 芯碁微装 live window."""
    dates = ctx["b"]["px"]["dates"]
    aug_rows = []
    for ds_t in [str(d) for d in dates if "2026-08-05" <= str(d) <= "2026-08-21"]:
        ti = int(ctx["b"]["px"]["d2i"][ds_t])
        aug_rows.append({
            "date": ds_t,
            "mkt_amt_r20": round(float(yctx["mkt_amt_r20"][ti]), 3),
            "mkt_adv_pct": round(float(yctx["mkt_adv"][ti] * 100.0), 1),
            "mkt_med_ret_pct": round(float(yctx["mkt_med_ret"][ti] * 100.0), 2),
            "mkt_nuke_frac_pct": round(float(yctx["mkt_nuke_frac"][ti] * 100.0), 1),
            "mkt_brk_rate_pct": round(float(yctx["mkt_brk_rate"][ti] * 100.0), 1),
            "pzt_nuke_pct": round(float(yctx["prev_zt_nuke_rate"][ti] * 100.0), 1),
        })

    # Live Dec 1..4 from a_daily.parquet + zt_micro_tape_5y_pit.db
    ad = pd.read_parquet(
        Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/data/cn_hk_price_db/a_daily.parquet"),
        columns=["date", "ticker", "open", "high", "low", "close", "amount"],
        filters=[("date", ">=", pd.Timestamp("2026-10-20"))],
    )
    ad["ds"] = pd.to_datetime(ad["date"]).dt.strftime("%Y-%m-%d")
    ad = ad.sort_values(["ticker", "ds"])
    ad["prev_c"] = ad.groupby("ticker")["close"].shift(1)
    ad["ret"] = ad["close"] / ad["prev_c"] - 1.0
    ad["c_hi"] = ad["close"] / ad["high"] - 1.0
    ad["c6"] = ad["ticker"].str[:6]
    ad["is20"] = ad["c6"].str.startswith(("30", "68"))
    ad["touch_zt"] = (ad["high"] / ad["prev_c"] - 1.0) >= np.where(ad["is20"], 0.195, 0.095)
    ad["seal_zt"] = ad["ret"] >= np.where(ad["is20"], 0.195, 0.095)
    g = ad.groupby("ds").agg(
        amt_yi=("amount", lambda s: s.sum() / 1e8),
        adv=("ret", lambda s: float((s > 0).mean() * 100.0)),
        med=("ret", lambda s: float(s.median() * 100.0)),
        nuke=("c_hi", lambda s: float((s <= -0.05).mean() * 100.0)),
        tz=("touch_zt", "sum"), sz=("seal_zt", "sum"),
    ).reset_index()
    g["amt_r20"] = g["amt_yi"] / g["amt_yi"].shift(1).rolling(20).mean()
    g["brk_r"] = (g["tz"] - g["sz"]) / g["tz"].clip(lower=1) * 100.0
    dec_rows = g[g["ds"] >= "2026-11-27"][["ds", "amt_r20", "adv", "med", "nuke", "brk_r"]].round(2).to_dict(orient="records")

    xg = ad[(ad["c6"] == "688630") & (ad["ds"] >= "2026-11-12")][["ds", "open", "high", "low", "close", "ret"]].round(4).to_dict(orient="records")
    return {"aug_2026": aug_rows, "dec_2026_live": dec_rows, "xg688630_live": xg}


def main() -> None:
    t0 = time.time()
    ctx = build_final_context(VLT_HI, "full")
    yctx = build_youzi_and_div_ctx(ctx, VLT_HI)

    res_a = run_group_a_suite(ctx, yctx, run_mc=True, n_mc=50)
    res_b = run_group_b_suite(ctx, yctx, res_a["base_trades"], run_mc=True, n_mc=50)

    # Combine case studies into trade_cases.csv
    cases_a = res_a["cases_a"].copy()
    cases_a.insert(0, "group", "A_EXIT")
    cases_b = res_b["pol_cases"].copy()
    if not cases_b.empty:
        cases_b.insert(0, "group", "B_POL_SWAP")
    pb0_df = pd.DataFrame(res_b["pb0_audit"]["rows"])
    if not pb0_df.empty:
        pb0_df.insert(0, "group", "B_PB0_COLD_POL")
    all_cases = pd.concat([cases_a, cases_b, pb0_df], ignore_index=True, sort=False)
    all_cases.to_csv(OUT_DIR / "trade_cases.csv", index=False)

    trunc = verify_truncation_20241231(ctx, yctx)
    all_trunc_ok = all(v["exact_match"] for v in trunc.values())
    max_trunc_diff = max(v["max_ret_diff"] for v in trunc.values())
    print(f"\n=== [2024-12-31 Truncation Proof] all_exact={all_trunc_ok} max_ret_diff={max_trunc_diff} ===")
    assert all_trunc_ok and max_trunc_diff == 0.0, f"Truncation failed: {trunc}"

    ast_chk = check_ast_guardrails()
    live_chk = check_live_dec04_and_aug26(yctx, ctx)

    summary = {
        "meta": {"cutoff_harness": VLT_HI, "runtime_sec": round(time.time() - t0, 1), "rss_mb": rss_mb()},
        "ast_guardrails": ast_chk,
        "truncation_20241231": {"all_exact": all_trunc_ok, "max_ret_diff": max_trunc_diff, "details": trunc},
        "wave_duration_stats": res_a["wave_stats"],
        "group_a_exit_variants": res_a["exit_variants"],
        "group_b_branch_5y": res_b["branch_5y"],
        "group_b_pb0_audit": res_b["pb0_audit"],
        "group_b_pol_variants": res_b["pol_variants"],
        "live_divergence_checks": live_chk,
    }
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[ALL DONE] in {time.time()-t0:.1f}s | RSS={rss_mb()} MB")


if __name__ == "__main__":
    main()
