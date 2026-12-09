#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step2b_verify_s5_hot0_and_ew.py — Explicit verification of S5_CLEAN_ABCDE (p_hot=0) + EW diffs."""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import gc
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
OUT_DIR = ROOT / "sim-portfolio/backtests_astock2/l47_attention_split_and_merged_20261209"
SEESAW_DIR = ROOT / "sim-portfolio/backtests_astock2/seesaw_b_end_joint_20261209"
for p in (str(OUT_DIR), str(SEESAW_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import eval_l47_helpers as evh  # noqa: E402
import stage2_schemes as s2s  # noqa: E402
import step2_stage2_merged_l47 as s2m  # noqa: E402
import run_block1_l47_joint as rb1  # noqa: E402
import block1_eval_lib as b1e  # noqa: E402
import l47_common as c2  # noqa: E402
import rolling_pit_bt_lib as rpit  # noqa: E402

assert "yfinance" not in sys.modules, "D12 VIOLATION"


def _ew_diff_rows(sid: str, base_t1: dict, new_t1: dict, lo: str = "2025-05-15") -> list[dict]:
    rows = []
    for sd in sorted(set(base_t1) | set(new_t1)):
        if sd < lo:
            continue
        rb, rn = base_t1.get(sd), new_t1.get(sd)
        cb, cn = (rb["code"] if rb else "CASH"), (rn["code"] if rn else "CASH")
        if cb != cn:
            pb = rb["ret_pct"] if rb else 0.0
            pn = rn["ret_pct"] if rn else 0.0
            rows.append({
                "id": sid, "signal_date": sd,
                "base_strat": rb["strat"] if rb else "-", "base_code": cb, "base_name": rb["name"] if rb else "CASH", "base_ret": pb,
                "new_strat": rn["strat"] if rn else "-", "new_code": cn, "new_name": rn["name"] if rn else "CASH", "new_ret": pn,
                "diff_pp": round(pn - pb, 2),
            })
    return rows


def main() -> None:
    t0 = time.time()
    full_cut, trunc_cut = c2.VLT_HI, "2024-12-31"
    tm = pd.read_parquet(ROOT / "sim-portfolio/data/local_stock_theme_master.parquet", columns=["code6", "sw1"])
    sw1_map = dict(zip(tm["code6"].astype(str).str.zfill(6), tm["sw1"].astype(str)))

    (_, _, _), (f5a_ctx, _, _) = rb1.build_f5a_pair(full_cut, "full")
    qs_f = c2.build_fast_queue_static(f5a_ctx, full_cut)
    rc_f = f5a_ctx["b"]["rc0"]
    top_k = int(c2.FROZEN_FINAL_SPECS["T10_Lean4_Spread"]["cfg"].get("top_k", 999))
    sc0_f, tr0_f, br0_f, hd0_f, bun_f = s2m._load_bun(OUT_DIR / "_cache/attn_full.npz")

    specs = [
        ("S0_BASE", "S0_BASE", {}),
        ("S1_A_SIL_YIELD", "S1_A_SIL_YIELD", {}),
        ("S6_LEAN_CORE_E", "S6_LEAN_CORE_E", {}),
        ("S5_CLEAN_ABCDE", "S5_BRANCH_ABCDE_C", {"p_hot": 0.0}),
    ]
    rows, ew_diffs, ss_diffs = [], [], []
    base_tr = base_t1 = pre24_clean = None
    for lbl, sid, kw in specs:
        sc_m = s2s.apply_stage2_scheme(sid, sc0_f, br0_f, bun_f, **kw)
        r, tr_df, t1 = evh.eval_full_l47(f5a_ctx, qs_f, sw1_map, full_cut, sc_m, tr0_f, br0_f, hd0_f, rc_f, top_k)
        if lbl == "S0_BASE":
            base_tr, base_t1 = tr_df, t1
        else:
            ew_diffs.extend(_ew_diff_rows(lbl, base_t1, t1, "2025-05-15"))
            ss_diffs.extend(rpit.diff_trades_full(lbl, base_tr, tr_df))
        if lbl == "S5_CLEAN_ABCDE":
            pre24_clean = tr_df[tr_df["entry_date"] <= trunc_cut].reset_index(drop=True)
        p_z25 = b1e.paired_top1_summary(base_t1, t1, evh.Z25_LO, full_cut)
        p_26 = b1e.paired_top1_summary(base_t1, t1, "2026-01-01", full_cut)
        p_dev = b1e.paired_top1_summary(base_t1, t1, c2.IS_LO, "2025-12-31")
        r.update({"id": lbl, "p_dev_bw": f"{p_dev['better']}/{p_dev['worse']}", "p_dev_pp": p_dev["d_mean_pp"],
                  "p_z25_bw": f"{p_z25['better']}/{p_z25['worse']}", "p_z25_pp": p_z25["d_mean_pp"],
                  "p_26_bw": f"{p_26['better']}/{p_26['worse']}", "p_26_pp": p_26["d_mean_pp"]})
        rows.append(r)

    del f5a_ctx, qs_f
    gc.collect()

    # Truncation check for S5_CLEAN_ABCDE
    (_, _, _), (tr_ctx, _, _) = rb1.build_f5a_pair(trunc_cut, "trunc")
    qs_t = c2.build_fast_queue_static(tr_ctx, trunc_cut)
    sc0_t, tr0_t, br0_t, hd0_t, bun_t = s2m._load_bun(OUT_DIR / "_cache/attn_trunc.npz")
    sc_mt = s2s.apply_stage2_scheme("S5_BRANCH_ABCDE_C", sc0_t, br0_t, bun_t, p_hot=0.0)
    qd_t = c2.build_queue_fast(qs_t, sc_mt, tr0_t, br0_t, hd0_t, tr_ctx["b"]["rc0"], 95.0, top_k=top_k)
    vf = lambda top: (str(top["branch"]) == "ROT") and (sw1_map.get(str(top["code"]).zfill(6), "") in rpit.CONS_SW1)
    rt = rpit.run_l47_sim_h4(tr_ctx, qd_t, c2.IS_LO, trunc_cut, 30.0, 95.0, vf, None)["trades"].reset_index(drop=True)
    trunc_ok = bool((len(pre24_clean) == len(rt)) and all(
        a.code == b.code and a.entry_date == b.entry_date and (
            (str(a.exit_date) <= trunc_cut and a.exit_date == b.exit_date and abs(a.ret - b.ret) < 1e-12)
            or (str(a.exit_date) > trunc_cut and str(b.exit_reason) == "HOLDING_OPEN_EOD")
        ) for a, b in zip(pre24_clean.itertuples(index=False), rt.itertuples(index=False))
    ))
    rows[-1]["trunc_ok"] = trunc_ok

    pd.DataFrame(rows).to_csv(OUT_DIR / "stage2_clean_winner_summary.csv", index=False)
    pd.DataFrame(ew_diffs).to_csv(OUT_DIR / "stage2_z25_ew_top1_diffs.csv", index=False)
    pd.DataFrame(ss_diffs).to_csv(OUT_DIR / "stage2_clean_ss_diffs.csv", index=False)

    print("=== WINNER SUMMARY ===")
    print(pd.DataFrame(rows)[["id","DEV5Y_30x","DEV5Y_120x","DEV5Y_ex3x","DEV5Y_mdd","DEV5Y_cal","Z25_30x","Z25_wr","OOS26_30x","VLT_30x","FULL_30x","FULL_120x","FULL_ex3x","FULL_mdd","FULL_cal","FULL_ex300","EW_DEV5Y_30x","EW_Z25_30x","EW_VLT_30x","EW_OOS26_30x","p_dev_bw","p_dev_pp","p_z25_bw","p_z25_pp"]].to_string(index=False))
    print(f"\nS5_CLEAN_ABCDE trunc_2024-12-31 ok: {trunc_ok}")
    print("\n=== S5_CLEAN_ABCDE EW TOP1 DIFFS IN 2025-05-15+ ===")
    ewd = pd.DataFrame(ew_diffs)
    print(ewd[ewd["id"] == "S5_CLEAN_ABCDE"].to_string(index=False))
    print("\n=== S5_CLEAN_ABCDE SINGLE-SLOT DIFFS (ALL 6Y) ===")
    ssd = pd.DataFrame(ss_diffs)
    print(ssd[ssd["variant_id"] == "S5_CLEAN_ABCDE"][["entry_date","diff_type","base_code","base_name","base_strat","base_ret_pct","new_code","new_name","new_strat","new_ret_pct"]].to_string(index=False))
    print(f"Done in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
