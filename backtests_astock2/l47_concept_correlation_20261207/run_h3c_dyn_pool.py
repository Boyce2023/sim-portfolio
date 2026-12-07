#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""run_h3c_dyn_pool.py — Test trailing-PIT 250d (corr>=0.45) dynamic cluster pooling on L4.7."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

THIS_DIR = Path(__file__).resolve().parent
UPG_DIR = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock2/l47_zsxq_theme_upgrade_20261207")
US_SPLIT_DIR = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock2/l47_us_chain_split_20261207")
for _p in (str(THIS_DIR), str(UPG_DIR), str(US_SPLIT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import us_chain_split_lib as ulib  # noqa: E402
import l47_common as c2  # noqa: E402
import pol_t2_common as p2c  # noqa: E402
import step2_s2_zsxq as s2  # noqa: E402
import run_zsxq_theme_backtest as rzt  # noqa: E402
import dominant_concept_bt_lib as dlib  # noqa: E402
import dual_fusion_bt_lib as flib  # noqa: E402
import rolling_pit_bt_lib as rpit  # noqa: E402
import zsxq_theme_bt_lib as zbt  # noqa: E402

assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True


def compute_dyn_cluster_mats(ex_1d: np.ndarray, sub_rk20: np.ndarray, sub_t4: np.ndarray, win: int = 250, min_p: int = 120, thr: float = 0.45) -> tuple[np.ndarray, np.ndarray]:
    T, KS = ex_1d.shape
    pool_rk20 = sub_rk20.copy()
    pool_t4 = sub_t4.copy()
    for t in range(min_p, T):
        lo = max(0, t - win)
        sub_x = ex_1d[lo:t]
        if not np.isnan(sub_x).any():
            xc = sub_x - sub_x.mean(axis=0, keepdims=True)
            sd = np.sqrt((xc * xc).sum(axis=0, keepdims=True))
            denom = sd.T @ sd
            with np.errstate(divide="ignore", invalid="ignore"):
                cmat = (xc.T @ xc) / np.where(denom > 0, denom, np.nan)
        else:
            cmat = pd.DataFrame(sub_x).corr(min_periods=min_p).to_numpy(np.float64)
        np.fill_diagonal(cmat, np.nan)
        for i in range(KS):
            nbrs = np.flatnonzero(np.isfinite(cmat[i]) & (cmat[i] >= thr))
            if len(nbrs):
                nbrs = nbrs[np.argsort(-cmat[i, nbrs])[:3]]
                grp = np.concatenate([[i], nbrs])
                pool_rk20[t, i] = float(np.nanmean(sub_rk20[t, grp]))
                pool_t4[t, i] = float(np.nanmean(sub_t4[t, grp]))
    return pool_rk20, pool_t4


def eval_h3c_on_ctx(
    base_tag: str, ctx: dict[str, Any], pctx: dict[str, Any], zf: dict[str, Any],
    row_sub: np.ndarray, ex_1d: np.ndarray, sub_mask: np.ndarray, sub_t4: np.ndarray,
    sw1_map: dict[str, str], cutoff: str, base_tr: pd.DataFrame | None, is_trunc: bool,
) -> dict[str, Any]:
    b0 = ctx["b"]
    px, df = b0["px"], b0["df"].copy()
    sub_rk20 = zbt._compute_sub_rk20_from_mask(px, sub_mask, 60)
    pool_rk20, pool_t4 = compute_dyn_cluster_mats(ex_1d, sub_rk20, sub_t4, 250, 120, 0.45)

    ti_all = np.clip(df["sig_ti"].to_numpy(np.int32), 0, int(px["T"]) - 1)
    has_s = row_sub >= 0
    s_safe = np.maximum(row_sub, 0)
    w4a_new = dict(ctx["w4a"])
    w45_new = dict(ctx["w45"])

    fine = w4a_new["fine_sub_buw"].copy()
    fine_p = pool_rk20[ti_all, s_safe]
    w4a_new["fine_sub_buw"] = np.where(has_s, 0.5 * fine + 0.5 * fine_p, fine).astype(np.float32)

    dt4 = df["t2_dual_t4"].to_numpy(np.float32).copy()
    t4_p = pool_t4[ti_all, s_safe]
    df["t2_dual_t4"] = np.where(has_s, np.maximum(0.5 * dt4 + 0.5 * t4_p, df["t2_sw2_t4"].to_numpy(np.float32)), dt4).astype(np.float32)

    from l43_common import B1_SPEC, compute_daily_max_nonclx_sc, compute_row_sw2_flags, prepare_l41_extras, score_l41_scheme
    from l45_common import extract_row_greeks_aligned
    from l46_w1_common import build_row_maps
    from w10_common_scorers import prepare_w10_features
    feat = prepare_w10_features(df, px)
    extras = prepare_l41_extras(df)
    sc0, hd0, br0, rc0, tr0 = score_l41_scheme(feat, extras, B1_SPEC)
    flags43 = compute_row_sw2_flags(df, b0["ctx43"])
    max_sc = compute_daily_max_nonclx_sc(df, sc0, flags43["is_climax"], b0["ctx43"]["T"], B1_SPEC["thr"])
    greeks = extract_row_greeks_aligned(px, df, sc0 >= 95.0)
    b_new = {**b0, "df": df, "feat": feat, "extras": extras, "sc0": sc0, "hd0": hd0, "br0": br0, "rc0": rc0, "tr0": tr0, "max_sc": max_sc, "greeks": greeks}
    w45_new["t4"] = df["t2_dual_t4"].to_numpy(np.float32)
    ctx_h = {**ctx, "b": b_new, "w4a": w4a_new, "w45": w45_new, "rmaps": build_row_maps(b_new, sc0 >= 75.0)}
    jj_all = df["j"].to_numpy(np.int32)
    pctx_h = {**pctx, "row_lookup": {(int(ti_all[i]), int(jj_all[i])): i for i in np.flatnonzero(sc0 >= 50.0)}}
    res = rpit.eval_variant_d15(ctx_h, pctx_h, zf, sw1_map, cutoff, is_trunc=is_trunc)
    if is_trunc:
        return res
    d_list = rpit.diff_trades_full(f"{base_tag}__H3c_DYN_PIT_POOL", base_tr, res["trades"])
    return {"res": res, "diffs": d_list}


def main() -> None:
    t0 = time.time()
    tm = pd.read_parquet(ulib.DATA_DIR / "local_stock_theme_master.parquet", columns=["code6", "sw1"])
    sw1_map = dict(zip(tm["code6"].astype(str).str.zfill(6), tm["sw1"].astype(str)))
    full_cut, trunc_cut = c2.VLT_HI, "2024-12-31"

    npz = np.load(THIS_DIR / "part1_panels_cache.npz", allow_pickle=False)
    cal_npz = npz["cal"].astype("<U10")
    T_f, T_t = int(np.sum(cal_npz <= full_cut)), int(np.sum(cal_npz <= trunc_cut))
    ex_f5a, sm_f5a = npz["ex_ew_1d_f5a"][:T_f], npz["sub_mask_f5a"][:T_f]
    ex_base, sm_base = npz["ex_ew_1d_orig"][:T_f], npz["sub_mask_orig"][:T_f]
    ex_tr = npz["ex_ew_1d_orig"][:T_t]
    npz.close()

    raw_fc = c2.build_final_context(full_cut, "full"); raw_fp = p2c.build_policy_ctx(raw_fc, full_cut); raw_fz = s2.attach_zsxq_to_l461(raw_fc, full_cut)
    w8_f = ulib.load_w8_aux_for_pool(raw_fc["b"]["df"], full_cut, "full")
    b_v1, p_v1, z_v1 = ulib.rebuild_ctx_for_us_variant(raw_fc, raw_fp, raw_fz, w8_f, full_cut, ulib.V1_CHAINS, ulib.map_v1)
    del raw_fc, raw_fp, raw_fz
    caches_f = rzt.build_static_caches(b_v1, full_cut)
    caches_f["fam"] = dlib.build_family_t2_mats(caches_f["tctx"], caches_f["sub_raw"], full_cut)
    caches_f["clean_existing"] = dlib.build_has_clean_existing_matrix(b_v1["b"]["px"]["dates"], b_v1["b"]["px"]["codes"], caches_f["tctx"]["sub_mask"], full_cut)
    px_f = b_v1["b"]["px"]
    plan_f5a = flib.compute_zsxq_plan_with_lead(px_f["dates"], px_f["codes"], full_cut, "top1_cross", 0.60, 0.0, caches_f["clean_existing"])
    bun_f5a = flib.precompute_zsxq_feature_bundle(b_v1, caches_f, plan_f5a)
    f5a_ctx, f5a_pctx, f5a_zf = flib.build_dual_fusion_ctx(b_v1, p_v1, z_v1, w8_f, caches_f, bun_f5a, 1.0, "dom", False)

    raw_tc = c2.build_final_context(trunc_cut, "trunc"); raw_tp = p2c.build_policy_ctx(raw_tc, trunc_cut); raw_tz = s2.attach_zsxq_to_l461(raw_tc, trunc_cut)
    w8_t = ulib.load_w8_aux_for_pool(raw_tc["b"]["df"], trunc_cut, "trunc")
    b_tr, p_tr, z_tr = ulib.rebuild_ctx_for_us_variant(raw_tc, raw_tp, raw_tz, w8_t, trunc_cut, ulib.V1_CHAINS, ulib.map_v1)
    del raw_tc, raw_tp, raw_tz
    caches_t = rzt.build_static_caches(b_tr, trunc_cut)
    sub_t4_f = np.nan_to_num(caches_f["tctx"]["sub"]["t4_reflex"], nan=50.0)
    sub_t4_t = np.nan_to_num(caches_t["tctx"]["sub"]["t4_reflex"], nan=50.0)
    sm_tr = caches_t["tctx"]["sub_mask"]

    f5a_base_tr = rpit.eval_variant_d15(f5a_ctx, f5a_pctx, f5a_zf, sw1_map, full_cut)["trades"]
    base_tr = rpit.eval_variant_d15(b_v1, p_v1, z_v1, sw1_map, full_cut)["trades"]
    rsub_f5a_f = rpit.extract_row_primary_sub(f5a_ctx, full_cut, plan_f5a)
    rsub_base_f = rpit.extract_row_primary_sub(b_v1, full_cut, None)
    rsub_tr = rpit.extract_row_primary_sub(b_tr, trunc_cut, None)

    rt = eval_h3c_on_ctx("TR", b_tr, p_tr, z_tr, rsub_tr, ex_tr, sm_tr, sub_t4_t, sw1_map, trunc_cut, None, True)
    new_rows, new_diffs = [], []
    for tag, ctx_u, pctx_u, zf_u, rsub_u, ex_u, sm_u, btr_u in [
        ("F5A", f5a_ctx, f5a_pctx, f5a_zf, rsub_f5a_f, ex_f5a, sm_f5a[:T_f], f5a_base_tr),
        ("BASE", b_v1, p_v1, z_v1, rsub_base_f, ex_base, sm_base[:T_f], base_tr),
    ]:
        out = eval_h3c_on_ctx(tag, ctx_u, pctx_u, zf_u, rsub_u, ex_u, sm_u, sub_t4_f, sw1_map, full_cut, btr_u, False)
        rf, d_list = out["res"], out["diffs"]
        tr_f24 = rf["trades"][rf["trades"]["entry_date"] <= trunc_cut].reset_index(drop=True)
        t_t24 = rt["trades"].reset_index(drop=True)
        tok = (len(tr_f24) == len(t_t24)) and all(
            (a.code == b.code and a.entry_date == b.entry_date and ((str(a.exit_date) <= trunc_cut and a.exit_date == b.exit_date and abs(a.ret - b.ret) < 1e-12) or (str(a.exit_date) > trunc_cut and str(b.exit_reason) == "HOLDING_OPEN_EOD")))
            for a, b in zip(tr_f24.itertuples(index=False), t_t24.itertuples(index=False))
        )
        assert tok, f"Trunc drift on {tag} H3c"
        m = rf["metrics"]
        new_rows.append({"baseline": tag, "id": "H3c_DYN_PIT_POOL", **m, "n_diff": len(d_list), "trunc_ok": bool(tok)})
        new_diffs.extend(d_list)
        print(f"  [{tag:4s}] H3c_DYN_PIT_POOL        | 5Y={m['5Y_30bps']}x (0={m['5Y_0bps']}x 120={m['5Y_120bps']}x) 4Y={m['4Y_30bps']}x 3Y={m['3Y_30bps']}x OOS={m['OOS_30bps']}x WIN={m['WIN_30bps']}x | MDD={m['MDD_pct']}% Cal={m['Calmar']} WR={m['WR_pct']}% n={m['n_trades']} | diff={len(d_list)}")

    res_df = pd.concat([pd.read_csv(THIS_DIR / "part2_backtest_results.csv"), pd.DataFrame(new_rows)], ignore_index=True)
    res_df.to_csv(THIS_DIR / "part2_backtest_results.csv", index=False)
    diff_df = pd.concat([pd.read_csv(THIS_DIR / "part2_trade_diffs.csv"), pd.DataFrame(new_diffs)], ignore_index=True)
    diff_df.to_csv(THIS_DIR / "part2_trade_diffs.csv", index=False)
    sj = json.loads((THIS_DIR / "summary.json").read_text(encoding="utf-8"))
    sj["part2_results"] = res_df.to_dict(orient="records")
    sj["part2_diffs"] = diff_df.to_dict(orient="records")
    (THIS_DIR / "summary.json").write_text(json.dumps(sj, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"H3c DONE in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
