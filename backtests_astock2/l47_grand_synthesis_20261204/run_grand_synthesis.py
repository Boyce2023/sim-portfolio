#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""L4.7 Grand Synthesis: Cons-Top1-Cash + ZSXQ Risk/Crowd + Slim4 + Truncation."""
from __future__ import annotations
import json, sys, time
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
P2_DIR = ROOT / "sim-portfolio/backtests_astock2/l46_pol_rerank_and_t2_branch_entry_20261204"
W2_DIR = ROOT / "sim-portfolio/backtests_astock2/l47_missed_wave2_sub_zsxq_5m_20261204"
OUT_DIR = ROOT / "sim-portfolio/backtests_astock2/l47_grand_synthesis_20261204"
OUT_DIR.mkdir(parents=True, exist_ok=True)
for d in (W2_DIR, P2_DIR):
    if str(d) not in sys.path:
        sys.path.insert(0, str(d))

import l47_common as c2
import pol_t2_common as p2c
import step2_s2_zsxq as s2

CONS_SW1 = {"食品饮料", "商贸零售", "社会服务", "美容护理", "纺织服饰", "家用电器"}


def run_suite(cutoff: str, is_trunc: bool = False) -> dict:
    ctx = c2.build_final_context(cutoff, "trunc" if is_trunc else "full")
    b = ctx["b"]
    pctx = c2.build_policy_ctx(ctx, cutoff)
    zf = s2.attach_zsxq_to_l461(ctx, cutoff)
    sp = c2.FROZEN_FINAL_SPECS["T10_Lean4_Spread"]
    pf_cfg = c2.build_pf_specs()["PF7b_PM0_CounterGate"]
    rmaps = ctx["rmaps"]

    tm = pd.read_parquet(ROOT / "sim-portfolio/data/local_stock_theme_master.parquet", columns=["code6", "sw1"])
    sw1_map = dict(zip(tm["code6"].astype(str).str.zfill(6), tm["sw1"].astype(str)))

    slim4 = {"drop_dim1": True, "drop_demine_lasa": True, "drop_rot_overheat": True}
    specs = [
        ("BASE_L461", {}, None, None),
        ("C1_ConsTop1_Cash_All", {}, None, "all"),
        ("C2_ConsTop1_Cash_ROT", {}, None, "rot"),
        ("C3_ZSXQ_RiskOnly", {}, {"mode": "risk_veto_np"}, None),
        ("C4_ZSXQ_Risk_Crowd140", {}, {"mode": "combo_rk_np_z90v", "th": 140.0}, None),
        ("C5_ZSXQ_Risk_Crowd120", {}, {"mode": "combo_rk_np_z90v", "th": 120.0}, None),
        ("C6_L47_Clean_Risk_ConsROT", slim4, {"mode": "risk_veto_np"}, "rot"),
        ("C7_L47_Clean_Risk_NoCons", slim4, {"mode": "risk_veto_np"}, None),
        ("C8_L47_Risk_C140_ConsROT", slim4, {"mode": "combo_rk_np_z90v", "th": 140.0}, "rot"),
        ("C9_L47_Risk_C120_ConsROT", slim4, {"mode": "combo_rk_np_z90v", "th": 120.0}, "rot"),
    ]

    out = {}
    base_tr = None
    for vid, abl, zcfg, cons_mode in specs:
        sc, tier, tk, br, hd = c2.apply_l47_scheme(ctx, pctx, sp, pf_cfg, abl=abl)
        if zcfg:
            sc = s2.apply_zsxq_overlay(sc, br, zf, zcfg)
        qd = p2c.build_l45_queue(b, sc, tier, tk, sp, rmaps, cutoff, hd_arr=hd, br_arr=br)
        veto_fn = None
        if cons_mode == "all":
            veto_fn = lambda top: sw1_map.get(str(top["code"]).zfill(6), "") in CONS_SW1
        elif cons_mode == "rot":
            veto_fn = lambda top: (str(top["branch"]) == "ROT") and (sw1_map.get(str(top["code"]).zfill(6), "") in CONS_SW1)
        r30 = p2c.run_pol_t2_sim(ctx, qd, c2.IS_LO, cutoff, 30.0, 95.0, True, -2.0, 4.5, veto_fn, None)
        if is_trunc:
            out[vid] = r30["trades"]
            continue
        r120 = p2c.run_pol_t2_sim(ctx, qd, c2.IS_LO, cutoff, 120.0, 95.0, True, -2.0, 4.5, veto_fn, None)
        mf = p2c.slice_d15_metrics(r30, c2.IS_LO, cutoff, True)
        m120 = p2c.slice_d15_metrics(r120, c2.IS_LO, cutoff, True)
        m3y = p2c.slice_d15_metrics(r30, "2024-01-01", cutoff, True)
        m4y = p2c.slice_d15_metrics(r30, "2022-01-01", cutoff, True)
        mi = p2c.slice_d15_metrics(r30, c2.IS_LO, c2.IS_HI, False)
        mva = p2c.slice_d15_metrics(r30, c2.VAL_LO, c2.VAL_HI, True)
        mv = p2c.slice_d15_metrics(r30, c2.VLT_LO, cutoff, True)
        mv120 = p2c.slice_d15_metrics(r120, c2.VLT_LO, cutoff, True)
        tr = r30["trades"]
        if base_tr is None:
            base_tr = tr
        bm = {str(r.entry_date): r for r in base_tr.itertuples(index=False)}
        nm = {str(r.entry_date): r for r in tr.itertuples(index=False)}
        diffs = []
        for dt in sorted(set(bm) | set(nm)):
            a, x = bm.get(dt), nm.get(dt)
            if (a is None) != (x is None) or (a and x and (a.code != x.code or abs(a.ret - x.ret) > 1e-6)):
                diffs.append({
                    "dt": dt,
                    "base": f"{a.code} {a.name}({a.strat}) {a.ret*100:+.2f}%" if a else "CASH",
                    "new": f"{x.code} {x.name}({x.strat}) {x.ret*100:+.2f}%" if x else "CASH",
                })
        out[vid] = {
            "5Y": round(mf["mult"], 2), "120bps": round(m120["mult"], 2), "Ex3": round(mf["ex3_mult"], 2),
            "MDD": round(mf["mdd_pct"], 2), "Calmar": round(mf["calmar"], 2), "n": int(mf["n"]),
            "WR": round(mf["wr_pct"], 1), "4Y": round(m4y["mult"], 2), "3Y": round(m3y["mult"], 2),
            "3Y_ex300": round(m3y["csi300_excess_pct"], 1), "IS": round(mi["mult"], 2),
            "VAL": round(mva["mult"], 2), "VLT": round(mv["mult"], 2), "VLT_120": round(mv120["mult"], 2),
            "VLT_ex300": round(mv["csi300_excess_pct"], 1), "n_diff": len(diffs), "diffs": diffs,
            "trades_2024": tr[tr["exit_date"] <= "2024-12-31"],
        }
    return out


def main() -> None:
    t0 = time.time()
    full = run_suite(c2.VLT_HI, False)
    trunc = run_suite("2024-12-31", True)
    rows = []
    for vid, v in full.items():
        t_full = v.pop("trades_2024")
        t_tr = trunc[vid]
        ok = (len(t_full) == len(t_tr)) and all(
            a.code == b.code and a.entry_date == b.entry_date and abs(a.ret - b.ret) < 1e-12
            for a, b in zip(t_full.itertuples(index=False), t_tr.itertuples(index=False))
        )
        v["trunc_ok"] = bool(ok)
        rows.append({"id": vid, **{k: val for k, val in v.items() if k != "diffs"}})
    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "grand_synthesis.csv", index=False)
    (OUT_DIR / "summary.json").write_text(json.dumps(full, ensure_ascii=False, indent=2), encoding="utf-8")
    print(df.to_string(index=False))
    print("\n=== Key Diffs ===")
    for vid in ("C1_ConsTop1_Cash_All", "C2_ConsTop1_Cash_ROT", "C6_L47_Clean_Risk_ConsROT", "C8_L47_Risk_C140_ConsROT"):
        print(f"  {vid} ({len(full[vid]['diffs'])} diffs):")
        for d in full[vid]["diffs"]:
            print("   ", d)
    print(f"Elapsed: {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
