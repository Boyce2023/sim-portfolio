#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""run_us_chain_split_backtest.py — Paired-diff 5Y + 1.5Y OOS + Truncation backtest for US_CHAINS split."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import us_chain_split_lib as ulib  # noqa: E402
import l47_common as c2  # noqa: E402
import pol_t2_common as p2c  # noqa: E402
import step2_s2_zsxq as s2  # noqa: E402
import l41_theme_taxonomy as tax  # noqa: E402

CONS_SW1 = {"食品饮料", "商贸零售", "社会服务", "美容护理", "纺织服饰", "家用电器"}
SLIM4 = {"drop_dim1": True, "drop_demine_lasa": True, "drop_rot_overheat": True}
ZCFG = {"mode": "combo_rk_np_z90v", "th": 140.0}


def eval_ctx_l47(ctx: dict, pctx: dict, zf: dict, sw1_map: dict, cutoff: str, is_trunc: bool) -> dict:
    b = ctx["b"]
    sp = c2.FROZEN_FINAL_SPECS["T10_Lean4_Spread"]
    pf_cfg = c2.build_pf_specs()["PF7b_PM0_CounterGate"]
    sc, tier, tk, br, hd = c2.apply_l47_scheme(ctx, pctx, sp, pf_cfg, abl=SLIM4)
    sc = s2.apply_zsxq_overlay(sc, br, zf, ZCFG)
    qd = p2c.build_l45_queue(b, sc, tier, tk, sp, ctx["rmaps"], cutoff, hd_arr=hd, br_arr=br)
    veto_fn = lambda top: (str(top["branch"]) == "ROT") and (sw1_map.get(str(top["code"]).zfill(6), "") in CONS_SW1)
    r30 = p2c.run_pol_t2_sim(ctx, qd, c2.IS_LO, cutoff, 30.0, 95.0, True, -2.0, 4.5, veto_fn, None)
    if is_trunc:
        return {"trades": r30["trades"]}
    r0 = p2c.run_pol_t2_sim(ctx, qd, c2.IS_LO, cutoff, 0.0, 95.0, True, -2.0, 4.5, veto_fn, None)
    r120 = p2c.run_pol_t2_sim(ctx, qd, c2.IS_LO, cutoff, 120.0, 95.0, True, -2.0, 4.5, veto_fn, None)

    m5_0 = p2c.slice_d15_metrics(r0, c2.IS_LO, cutoff, True)
    m4_0 = p2c.slice_d15_metrics(r0, "2022-01-01", cutoff, True)
    m3_0 = p2c.slice_d15_metrics(r0, "2024-01-01", cutoff, True)
    mo_0 = p2c.slice_d15_metrics(r0, c2.VLT_LO, cutoff, True)

    m5_30 = p2c.slice_d15_metrics(r30, c2.IS_LO, cutoff, True)
    m4_30 = p2c.slice_d15_metrics(r30, "2022-01-01", cutoff, True)
    m3_30 = p2c.slice_d15_metrics(r30, "2024-01-01", cutoff, True)
    mo_30 = p2c.slice_d15_metrics(r30, c2.VLT_LO, cutoff, True)

    m5_120 = p2c.slice_d15_metrics(r120, c2.IS_LO, cutoff, True)
    m4_120 = p2c.slice_d15_metrics(r120, "2022-01-01", cutoff, True)
    m3_120 = p2c.slice_d15_metrics(r120, "2024-01-01", cutoff, True)
    mo_120 = p2c.slice_d15_metrics(r120, c2.VLT_LO, cutoff, True)

    tr = r30["trades"].copy()
    sig_code_to_cid = dict(zip(
        zip(b["df"]["date"].astype(str), b["df"]["code6"].astype(str).str.zfill(6)),
        b["df"]["us_cid"].to_numpy(int),
    ))
    tr["us_cid"] = [sig_code_to_cid.get((str(r.signal_date), str(r.code).zfill(6)), -1) for r in tr.itertuples(index=False)]

    return {
        "metrics": {
            "5Y_0bps": round(m5_0["mult"], 2), "5Y_30bps": round(m5_30["mult"], 2), "5Y_120bps": round(m5_120["mult"], 2),
            "5Y_Ex3_30bps": round(m5_30["ex3_mult"], 2), "5Y_ex300_30bps": round(m5_30["csi300_excess_pct"], 1),
            "4Y_0bps": round(m4_0["mult"], 2), "4Y_30bps": round(m4_30["mult"], 2), "4Y_120bps": round(m4_120["mult"], 2),
            "3Y_0bps": round(m3_0["mult"], 2), "3Y_30bps": round(m3_30["mult"], 2), "3Y_120bps": round(m3_120["mult"], 2),
            "3Y_ex300_30bps": round(m3_30["csi300_excess_pct"], 1),
            "OOS_0bps": round(mo_0["mult"], 2), "OOS_30bps": round(mo_30["mult"], 2), "OOS_120bps": round(mo_120["mult"], 2),
            "OOS_ex300_0bps": round(mo_0["csi300_excess_pct"], 1), "OOS_ex300_30bps": round(mo_30["csi300_excess_pct"], 1),
            "OOS_ex300_120bps": round(mo_120["csi300_excess_pct"], 1),
            "MDD_pct": round(m5_30["mdd_pct"], 2), "Calmar": round(m5_30["calmar"], 2),
            "OOS_MDD_pct": round(mo_30["mdd_pct"], 2), "OOS_Calmar": round(mo_30["calmar"], 2),
            "n_trades": int(m5_30["n"]), "WR_pct": round(m5_30["wr_pct"], 1),
            "OOS_n": int(mo_30["n"]), "OOS_WR_pct": round(mo_30["wr_pct"], 1),
            "n_code6_ties": int(r30["n_code6_ties"]),
        },
        "trades": tr,
        "trades_0bps": r0["trades"].copy(),
        "trades_2024": tr[tr["exit_date"] <= "2024-12-31"].copy(),
    }


def build_trade_diffs(base_tr: pd.DataFrame, new_tr: pd.DataFrame) -> pd.DataFrame:
    bm = {str(r.entry_date): r for r in base_tr.itertuples(index=False)}
    nm = {str(r.entry_date): r for r in new_tr.itertuples(index=False)}
    rows = []
    for dt in sorted(set(bm) | set(nm)):
        a, x = bm.get(dt), nm.get(dt)
        if a is None or x is None or a.code != x.code or abs(a.ret - x.ret) > 1e-6 or a.strat != x.strat or a.exit_date != x.exit_date:
            diff_type = "ADDED" if a is None else ("REMOVED" if x is None else ("REPLACED" if a.code != x.code else "CHANGED"))
            rows.append({
                "entry_date": dt,
                "diff_type": diff_type,
                "base_code": a.code if a else "", "base_name": a.name if a else "", "base_sw2": a.sw2 if a else "",
                "base_strat": a.strat if a else "", "base_cid": int(a.us_cid) if a else -1,
                "base_score": round(float(a.score), 2) if a else None,
                "base_exit": a.exit_date if a else "", "base_ret_pct": round(float(a.ret) * 100.0, 2) if a else None,
                "new_code": x.code if x else "", "new_name": x.name if x else "", "new_sw2": x.sw2 if x else "",
                "new_strat": x.strat if x else "", "new_cid": int(x.us_cid) if x else -1,
                "new_score": round(float(x.score), 2) if x else None,
                "new_exit": x.exit_date if x else "", "new_ret_pct": round(float(x.ret) * 100.0, 2) if x else None,
            })
    return pd.DataFrame(rows)


def main() -> None:
    t0 = time.time()
    tm = pd.read_parquet(ulib.DATA_DIR / "local_stock_theme_master.parquet", columns=["code6", "sw1"])
    sw1_map = dict(zip(tm["code6"].astype(str).str.zfill(6), tm["sw1"].astype(str)))

    specs = [
        ("BASE_L47_OLD_CID6", None, None),
        ("REBUILD_BASE_SANITY", ulib.BASE_CHAINS, tax.map_sw2_to_us_cid),
        ("V1_SPLIT_3PURE", ulib.V1_CHAINS, ulib.map_v1),
        ("V2_SPLIT_GOLD_PURE_ONLY", ulib.V2_CHAINS, ulib.map_v2),
        ("V3_SPLIT_3PURE_CLEAN_MISS", ulib.V1_CHAINS, ulib.map_v1),
    ]

    full_cut, trunc_cut = c2.VLT_HI, "2024-12-31"
    print("[1/4] Building base contexts (full + trunc)...")
    base_full_ctx = c2.build_final_context(full_cut, "full")
    base_full_pctx = p2c.build_policy_ctx(base_full_ctx, full_cut)
    base_full_zf = s2.attach_zsxq_to_l461(base_full_ctx, full_cut)
    w8_full_aux = ulib.load_w8_aux_for_pool(base_full_ctx["b"]["df"], full_cut, "full")

    base_tr_ctx = c2.build_final_context(trunc_cut, "trunc")
    base_tr_pctx = p2c.build_policy_ctx(base_tr_ctx, trunc_cut)
    base_tr_zf = s2.attach_zsxq_to_l461(base_tr_ctx, trunc_cut)
    w8_tr_aux = ulib.load_w8_aux_for_pool(base_tr_ctx["b"]["df"], trunc_cut, "trunc")

    results, base_tr = {}, None
    print("[2/4] Running paired variants (full + 2024-12-31 trunc)...")
    for vid, chains, map_fn in specs:
        if chains is None:
            cf, pf, zf = base_full_ctx, base_full_pctx, base_full_zf
            ct, pt, zt = base_tr_ctx, base_tr_pctx, base_tr_zf
        else:
            cf, pf, zf = ulib.rebuild_ctx_for_us_variant(base_full_ctx, base_full_pctx, base_full_zf, w8_full_aux, full_cut, chains, map_fn)
            ct, pt, zt = ulib.rebuild_ctx_for_us_variant(base_tr_ctx, base_tr_pctx, base_tr_zf, w8_tr_aux, trunc_cut, chains, map_fn)
        rf = eval_ctx_l47(cf, pf, zf, sw1_map, full_cut, False)
        rt = eval_ctx_l47(ct, pt, zt, sw1_map, trunc_cut, True)
        t_full, t_tr = rf["trades_2024"], rt["trades"]
        trunc_ok = (len(t_full) == len(t_tr)) and all(
            a.code == b.code and a.entry_date == b.entry_date and abs(a.ret - b.ret) < 1e-12
            for a, b in zip(t_full.itertuples(index=False), t_tr.itertuples(index=False))
        )
        if base_tr is None:
            base_tr = rf["trades"]
        diffs_df = build_trade_diffs(base_tr, rf["trades"])
        rf["metrics"]["n_diff_vs_base"] = int(len(diffs_df))
        rf["metrics"]["trunc_ok"] = bool(trunc_ok)
        results[vid] = {"metrics": rf["metrics"], "trades": rf["trades"], "diffs": diffs_df}
        print(f"  {vid:26s}: 5Y(30)={rf['metrics']['5Y_30bps']}x (0bps={rf['metrics']['5Y_0bps']}x, 120={rf['metrics']['5Y_120bps']}x) OOS(30)={rf['metrics']['OOS_30bps']}x MDD={rf['metrics']['MDD_pct']}% n={rf['metrics']['n_trades']} WR={rf['metrics']['WR_pct']}% diffs={len(diffs_df)} trunc_ok={trunc_ok}")

    assert results["REBUILD_BASE_SANITY"]["metrics"]["n_diff_vs_base"] == 0, "REBUILD_BASE_SANITY failed!"
    assert results["BASE_L47_OLD_CID6"]["metrics"]["5Y_30bps"] == 720.72, "BASE 5Y parity mismatch!"

    print("[3/4] Writing CSVs and summary.json...")
    rows = [{"id": k, **v["metrics"]} for k, v in results.items() if k != "REBUILD_BASE_SANITY"]
    pd.DataFrame(rows).to_csv(THIS_DIR / "us_chain_split_results.csv", index=False)
    for vid in ("BASE_L47_OLD_CID6", "V1_SPLIT_3PURE", "V2_SPLIT_GOLD_PURE_ONLY"):
        results[vid]["trades"].to_csv(THIS_DIR / f"trades_{vid}.csv", index=False)
    results["V1_SPLIT_3PURE"]["diffs"].to_csv(THIS_DIR / "trade_diff_v1_vs_base.csv", index=False)
    results["V2_SPLIT_GOLD_PURE_ONLY"]["diffs"].to_csv(THIS_DIR / "trade_diff_v2_vs_base.csv", index=False)
    summary_obj = {
        k: {"metrics": v["metrics"], "diffs": v["diffs"].to_dict("records")}
        for k, v in results.items() if k != "REBUILD_BASE_SANITY"
    }
    (THIS_DIR / "summary.json").write_text(json.dumps(summary_obj, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[4/4] DONE in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
