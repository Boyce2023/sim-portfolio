#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""run_zsxq_theme_backtest.py — Paired 5Y + 1.5Y OOS + ZSXQ-Window + 2024-12-31 Truncation Backtest on L4.7."""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

THIS_DIR = Path(__file__).resolve().parent
US_SPLIT_DIR = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock2/l47_us_chain_split_20261207")
for _p in (str(THIS_DIR), str(US_SPLIT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import us_chain_split_lib as ulib  # noqa: E402
import l47_common as c2  # noqa: E402
import pol_t2_common as p2c  # noqa: E402
import step2_s2_zsxq as s2  # noqa: E402
import _w8_policy_us_lib as w8lib  # noqa: E402
import zsxq_theme_bt_lib as zbt  # noqa: E402
import zsxq_theme_lib as ztl  # noqa: E402
from l44b_common import build_t2_theme_mats  # noqa: E402
from l46_w4a_features import _build_sw3_and_buwen_mats  # noqa: E402
from w10_common import MAINLINE_PQ  # noqa: E402

assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

CONS_SW1 = {"食品饮料", "商贸零售", "社会服务", "美容护理", "纺织服饰", "家用电器"}
SLIM4 = {"drop_dim1": True, "drop_demine_lasa": True, "drop_rot_overheat": True}
ZCFG = {"mode": "combo_rk_np_z90v", "th": 140.0}
ZSXQ_LO = "2025-02-13"


def build_static_caches(base_v1_ctx: dict[str, Any], cutoff: str) -> dict[str, Any]:
    b = base_v1_ctx["b"]
    px, df = b["px"], b["df"]
    cal = px["dates"]
    T = int(px["T"])
    tctx = build_t2_theme_mats(px, cutoff)
    sub_ids = list(ztl.SUB_THEME_IDS)
    assert len(sub_ids) == tctx["KS"]
    KS = len(sub_ids)
    sub_to_k = {s: i for i, s in enumerate(sub_ids)}
    d2i = px["d2i"]

    mr = pd.read_parquet(
        MAINLINE_PQ,
        columns=["trade_date", "theme_layer", "theme_id", "F_up_dn_spread_ratio_2d", "ext_zt_amt_share", "F_spiral_break_alert"],
        filters=[("trade_date", "<=", cutoff), ("theme_layer", "==", "SUB_THEME")],
    )
    ti = mr["trade_date"].astype(str).map(d2i).fillna(-1).to_numpy(np.int32)
    ki = mr["theme_id"].astype(str).map(sub_to_k).fillna(-1).to_numpy(np.int32)
    ok = (ti >= 0) & (ki >= 0)
    ti, ki = ti[ok], ki[ok]
    idx_ok = np.flatnonzero(ok)

    sp2_m = np.zeros((T, KS), dtype=np.float32)
    ext_m = np.zeros((T, KS), dtype=np.float32)
    brk_m = np.zeros((T, KS), dtype=np.float32)
    sp2_m[ti, ki] = np.nan_to_num(mr["F_up_dn_spread_ratio_2d"].to_numpy(np.float32)[idx_ok], nan=0.0)
    ext_m[ti, ki] = np.nan_to_num(mr["ext_zt_amt_share"].to_numpy(np.float32)[idx_ok], nan=0.0)
    brk_m[ti, ki] = np.nan_to_num(mr["F_spiral_break_alert"].to_numpy(np.float32)[idx_ok], nan=0.0)

    sm = _build_sw3_and_buwen_mats(px, cutoff)
    ti_df = np.clip(df["sig_ti"].to_numpy(np.int32), 0, T - 1)
    jj_df = df["j"].to_numpy(np.int32)
    has_th = sm["stock_th"][ti_df, jj_df] >= 0

    return {
        "tctx": tctx,
        "sub_raw": {"sp2": sp2_m, "ext_zt": ext_m, "brk": brk_m},
        "has_th": has_th,
        "us_ctx": ulib.load_us_chain_ctx_pit(cal, cutoff, ulib.V1_CHAINS),
        "pol_ctx": w8lib.load_strict_policy_ctx(cal, cutoff),
    }


def eval_variant(ctx: dict[str, Any], pctx: dict[str, Any], zf: dict[str, Any], sw1_map: dict[str, str], cutoff: str, is_trunc: bool) -> dict[str, Any]:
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
    rw30 = p2c.run_pol_t2_sim(ctx, qd, ZSXQ_LO, cutoff, 30.0, 95.0, True, -2.0, 4.5, veto_fn, None)
    rw0 = p2c.run_pol_t2_sim(ctx, qd, ZSXQ_LO, cutoff, 0.0, 95.0, True, -2.0, 4.5, veto_fn, None)
    rw120 = p2c.run_pol_t2_sim(ctx, qd, ZSXQ_LO, cutoff, 120.0, 95.0, True, -2.0, 4.5, veto_fn, None)

    m5_0 = p2c.slice_d15_metrics(r0, c2.IS_LO, cutoff, True)
    m5_30 = p2c.slice_d15_metrics(r30, c2.IS_LO, cutoff, True)
    m5_120 = p2c.slice_d15_metrics(r120, c2.IS_LO, cutoff, True)
    mo_30 = p2c.slice_d15_metrics(r30, c2.VLT_LO, cutoff, True)
    mo_120 = p2c.slice_d15_metrics(r120, c2.VLT_LO, cutoff, True)
    mw_0 = p2c.slice_d15_metrics(rw0, ZSXQ_LO, cutoff, True)
    mw_30 = p2c.slice_d15_metrics(rw30, ZSXQ_LO, cutoff, True)
    mw_120 = p2c.slice_d15_metrics(rw120, ZSXQ_LO, cutoff, True)

    tr = r30["trades"].copy()
    sig_cid = dict(zip(
        zip(b["df"]["date"].astype(str), b["df"]["code6"].astype(str).str.zfill(6)),
        b["df"]["us_cid"].to_numpy(int),
    ))
    tr["us_cid"] = [sig_cid.get((str(r.signal_date), str(r.code).zfill(6)), -1) for r in tr.itertuples(index=False)]

    tr_w = rw30["trades"].copy()
    tr_w["us_cid"] = [sig_cid.get((str(r.signal_date), str(r.code).zfill(6)), -1) for r in tr_w.itertuples(index=False)]

    return {
        "metrics": {
            "5Y_0bps": round(m5_0["mult"], 2), "5Y_30bps": round(m5_30["mult"], 2), "5Y_120bps": round(m5_120["mult"], 2),
            "OOS_30bps": round(mo_30["mult"], 2), "OOS_120bps": round(mo_120["mult"], 2),
            "OOS_MDD_pct": round(mo_30["mdd_pct"], 2), "OOS_Calmar": round(mo_30["calmar"], 2),
            "OOS_n": int(mo_30["n"]), "OOS_WR_pct": round(mo_30["wr_pct"], 1),
            "WIN_0bps": round(mw_0["mult"], 2), "WIN_30bps": round(mw_30["mult"], 2), "WIN_120bps": round(mw_120["mult"], 2),
            "WIN_MDD_pct": round(mw_30["mdd_pct"], 2), "WIN_Calmar": round(mw_30["calmar"], 2),
            "WIN_n": int(mw_30["n"]), "WIN_WR_pct": round(mw_30["wr_pct"], 1),
            "WIN_ex300_30bps": round(mw_30["csi300_excess_pct"], 1),
            "MDD_pct": round(m5_30["mdd_pct"], 2), "Calmar": round(m5_30["calmar"], 2),
            "n_trades": int(m5_30["n"]), "WR_pct": round(m5_30["wr_pct"], 1),
            "5Y_ex300_30bps": round(m5_30["csi300_excess_pct"], 1),
        },
        "trades": tr,
        "trades_win": tr_w,
        "trades_2024": tr[tr["exit_date"] <= "2024-12-31"].copy(),
    }


def diff_trades(vid: str, base_tr: pd.DataFrame, new_tr: pd.DataFrame) -> list[dict[str, Any]]:
    bm = {str(r.entry_date): r for r in base_tr.itertuples(index=False)}
    nm = {str(r.entry_date): r for r in new_tr.itertuples(index=False)}
    out = []
    for dt in sorted(set(bm) | set(nm)):
        a, x = bm.get(dt), nm.get(dt)
        if a is None or x is None or a.code != x.code or abs(a.ret - x.ret) > 1e-6 or a.strat != x.strat or a.exit_date != x.exit_date:
            dtype = "ADDED" if a is None else ("REMOVED" if x is None else ("REPLACED" if a.code != x.code else "CHANGED"))
            out.append({
                "variant_id": vid, "entry_date": dt, "diff_type": dtype,
                "base_code": a.code if a else "", "base_name": a.name if a else "", "base_sw2": a.sw2 if a else "",
                "base_strat": a.strat if a else "", "base_cid": int(a.us_cid) if a else -1,
                "base_score": round(float(a.score), 2) if a else None,
                "base_exit": a.exit_date if a else "", "base_ret_pct": round(float(a.ret) * 100.0, 2) if a else None,
                "new_code": x.code if x else "", "new_name": x.name if x else "", "new_sw2": x.sw2 if x else "",
                "new_strat": x.strat if x else "", "new_cid": int(x.us_cid) if x else -1,
                "new_score": round(float(x.score), 2) if x else None,
                "new_exit": x.exit_date if x else "", "new_ret_pct": round(float(x.ret) * 100.0, 2) if x else None,
            })
    return out


def main() -> None:
    t0 = time.time()
    tm = pd.read_parquet(ulib.DATA_DIR / "local_stock_theme_master.parquet", columns=["code6", "sw1"])
    sw1_map = dict(zip(tm["code6"].astype(str).str.zfill(6), tm["sw1"].astype(str)))

    full_cut, trunc_cut = c2.VLT_HI, "2024-12-31"
    print("[1/4] Building V1_SPLIT_3PURE baseline contexts (full + 2024-12-31 trunc)...")
    raw_full_ctx = c2.build_final_context(full_cut, "full")
    raw_full_pctx = p2c.build_policy_ctx(raw_full_ctx, full_cut)
    raw_full_zf = s2.attach_zsxq_to_l461(raw_full_ctx, full_cut)
    w8_full_aux = ulib.load_w8_aux_for_pool(raw_full_ctx["b"]["df"], full_cut, "full")
    base_v1_ctx, base_v1_pctx, base_v1_zf = ulib.rebuild_ctx_for_us_variant(
        raw_full_ctx, raw_full_pctx, raw_full_zf, w8_full_aux, full_cut, ulib.V1_CHAINS, ulib.map_v1,
    )
    del raw_full_ctx, raw_full_pctx, raw_full_zf
    static_caches = build_static_caches(base_v1_ctx, full_cut)

    raw_tr_ctx = c2.build_final_context(trunc_cut, "trunc")
    raw_tr_pctx = p2c.build_policy_ctx(raw_tr_ctx, trunc_cut)
    raw_tr_zf = s2.attach_zsxq_to_l461(raw_tr_ctx, trunc_cut)
    w8_tr_aux = ulib.load_w8_aux_for_pool(raw_tr_ctx["b"]["df"], trunc_cut, "trunc")
    base_tr_v1_ctx, base_tr_v1_pctx, base_tr_v1_zf = ulib.rebuild_ctx_for_us_variant(
        raw_tr_ctx, raw_tr_pctx, raw_tr_zf, w8_tr_aux, trunc_cut, ulib.V1_CHAINS, ulib.map_v1,
    )
    del raw_tr_ctx, raw_tr_pctx, raw_tr_zf

    specs = [
        ("BASE_L47_10US", 0, False, False, False),
        ("ZTH_K3_SUB_ONLY", 3, True, False, False),
        ("ZTH_K3_SUB_US_POL", 3, True, True, True),
        ("ZTH_K2_SUB_US_POL", 2, True, True, True),
        ("ZTH_K5_SUB_US_POL", 5, True, True, True),
        ("ZTH_K3_US_ONLY", 3, False, True, False),
    ]

    results: dict[str, Any] = {}
    all_diffs_5y: list[dict[str, Any]] = []
    all_diffs_win: list[dict[str, Any]] = []
    base_tr_5y = base_tr_win = None

    print("[2/4] Evaluating 6 paired variants...")
    for vid, k_thr, u_sub, u_us, u_pol in specs:
        if k_thr == 0:
            cf, pf, zf = base_v1_ctx, base_v1_pctx, base_v1_zf
            rt = eval_variant(base_tr_v1_ctx, base_tr_v1_pctx, base_tr_v1_zf, sw1_map, trunc_cut, True)
        else:
            cf, pf, zf = zbt.rebuild_ctx_for_zsxq_variant(
                base_v1_ctx, base_v1_pctx, base_v1_zf, w8_full_aux, static_caches,
                full_cut, k_thr, u_sub, u_us, u_pol,
            )
            # Zero ZSXQ posts exist <= 2024-12-31, run trunc sanity for ZTH_K3_SUB_US_POL
            if vid == "ZTH_K3_SUB_US_POL":
                ct, pt, zt = zbt.rebuild_ctx_for_zsxq_variant(
                    base_tr_v1_ctx, base_tr_v1_pctx, base_tr_v1_zf, w8_tr_aux, static_caches,
                    trunc_cut, k_thr, u_sub, u_us, u_pol,
                )
                rt = eval_variant(ct, pt, zt, sw1_map, trunc_cut, True)
            else:
                rt = None

        rf = eval_variant(cf, pf, zf, sw1_map, full_cut, False)
        if rt is not None:
            t_f24, t_t24 = rf["trades_2024"], rt["trades"]
            trunc_ok = (len(t_f24) == len(t_t24)) and all(
                a.code == b.code and a.entry_date == b.entry_date and abs(a.ret - b.ret) < 1e-12
                for a, b in zip(t_f24.itertuples(index=False), t_t24.itertuples(index=False))
            )
        else:
            trunc_ok = True

        if vid == "BASE_L47_10US":
            base_tr_5y = rf["trades"]
            base_tr_win = rf["trades_win"]
            assert rf["metrics"]["5Y_30bps"] == 868.52, f"Baseline 5Y parity mismatch: {rf['metrics']['5Y_30bps']}"
            assert rf["metrics"]["OOS_30bps"] == 7.14, f"Baseline OOS parity mismatch: {rf['metrics']['OOS_30bps']}"
            assert rf["metrics"]["MDD_pct"] == -23.60, f"Baseline MDD parity mismatch: {rf['metrics']['MDD_pct']}"

        d5 = diff_trades(vid, base_tr_5y, rf["trades"]) if vid != "BASE_L47_10US" else []
        dw = diff_trades(vid, base_tr_win, rf["trades_win"]) if vid != "BASE_L47_10US" else []
        pre_diffs = [x for x in d5 if x["entry_date"] < ZSXQ_LO]
        assert len(pre_diffs) == 0, f"PIT VIOLATION on {vid}: {len(pre_diffs)} diffs before {ZSXQ_LO}!"

        all_diffs_5y.extend(d5)
        all_diffs_win.extend(dw)
        rf["metrics"]["pre_zsxq_diffs"] = len(pre_diffs)
        rf["metrics"]["n_diff_5y"] = len(d5)
        rf["metrics"]["n_diff_win"] = len(dw)
        rf["metrics"]["trunc_ok"] = bool(trunc_ok)
        results[vid] = {"metrics": rf["metrics"], "diffs_5y": d5, "diffs_win": dw}
        m = rf["metrics"]
        print(
            f"  {vid:20s} | 5Y={m['5Y_30bps']}x (0={m['5Y_0bps']}x, 120={m['5Y_120bps']}x) OOS={m['OOS_30bps']}x"
            f" | WIN={m['WIN_30bps']}x (MDD={m['WIN_MDD_pct']}%, WR={m['WIN_WR_pct']}%, n={m['WIN_n']})"
            f" | MDD={m['MDD_pct']}% Cal={m['Calmar']} WR={m['WR_pct']}% | diffs(5Y/WIN)={len(d5)}/{len(dw)} trunc={trunc_ok}"
        )

    print("[3/4] Writing CSVs and summary.json...")
    pd.DataFrame([{"id": k, **v["metrics"]} for k, v in results.items()]).to_csv(THIS_DIR / "zsxq_theme_backtest_results.csv", index=False)
    pd.DataFrame(all_diffs_win).to_csv(THIS_DIR / "trade_diff_zsxq_theme.csv", index=False)
    pd.DataFrame(all_diffs_5y).to_csv(THIS_DIR / "trade_diff_zsxq_theme_5y.csv", index=False)
    (THIS_DIR / "summary.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[4/4] DONE in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
