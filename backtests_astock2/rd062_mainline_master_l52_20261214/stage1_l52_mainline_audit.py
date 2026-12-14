import os, sys; assert "yfinance" not in sys.modules, "D12 VIOLATION"
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import argparse
import gc
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
OUT_DIR = ROOT / "sim-portfolio/backtests_astock2/rd062_mainline_master_l52_20261214"
if str(OUT_DIR) not in sys.path:
    sys.path.insert(0, str(OUT_DIR))
sys.path.insert(0, str(ROOT / "sim-portfolio/l51_factor_lab"))
sys.path.insert(0, str(ROOT / "sim-portfolio/backtests_astock2/l50_ground_up_20261209"))

import l50_referee as ref  # noqa: E402
import l50_referee_ext as rext  # noqa: E402
import l51_lab_core as core  # noqa: E402
from l50_px_builder import calc_fee_rates  # noqa: E402
import stage1_pit_loader as pit_ldr  # noqa: E402
import stage1_experiments as exp_lib  # noqa: E402


def compute_forensics_tables(
    df: pd.DataFrame, mdf: pd.DataFrame, base52: dict[str, Any], px: dict[str, Any], end_date: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute Task 1 L5.2 40% forensics across FULL_5Y/DEV25/IS/VAL & POL/US/SG/PB."""
    dates = px["dates"]
    i1_cut = int(np.searchsorted(dates, end_date, side="right")) - 1
    top1, _, sig_ti, ent_ti, _, hd, jj = ref._pick_and_sort_pool(
        df, base52["sc_l52"], base52["hd"], None, None, -2.0, 4.5, 95.0,
        base52["tr"], base52["tie"], base52["veto"], i1_cut,
    )
    cb30, cs30 = calc_fee_rates(30.0)
    cb80, cs80 = calc_fee_rates(80.0)
    tr30 = {}
    for et, r0 in sorted(top1.items()):
        m = int(jj[r0])
        ex_t, dr, nr = ref._trace_trade_px(px, m, et, i1_cut, int(hd[r0]), float(px["ao"][et, m]), cb30, cs30)
        tr30[et] = (ex_t, dr, nr, int(sig_ti[r0]))
    i0 = int(np.searchsorted(dates, core.IS_LO, side="left"))
    t = i0
    act_rows: set[int] = set()
    while t < i1_cut:
        if t not in tr30 or tr30[t][3] < i0:
            t += 1
            continue
        act_rows.add(top1[t])
        t = tr30[t][0] + 1

    ds = df["date"].astype(str).to_numpy()
    m_924 = (ds >= core.CUTOFF_924_LO) & (ds <= core.CUTOFF_924_HI)
    buy_ok = df["buyable_t1o"].to_numpy(np.int8) == 1
    gap = df["t1_open_gap_pct"].to_numpy(np.float64)
    m_pass = (base52["sc_l52"] >= 95.0) & buy_ok & (ent_ti < i1_cut) & (~m_924) & (gap >= -2.0) & (gap <= 4.5)
    p_idx = np.flatnonzero(m_pass)

    sub = pd.DataFrame({
        "row_idx": p_idx, "date": ds[p_idx], "code6": df["code6"].astype(str).iloc[p_idx].to_numpy(),
        "name": df["name"].astype(str).iloc[p_idx].to_numpy(),
        "br": base52["br"][p_idx], "sc_l52": base52["sc_l52"][p_idx],
        "sig_ti": sig_ti[p_idx], "j": jj[p_idx], "hd": hd[p_idx],
        "is_top1": np.isin(p_idx, list(top1.values())),
        "is_act1s": np.isin(p_idx, list(act_rows)),
    })
    for col in ("as_of_date", "l1_id", "l1_name", "l2_id", "l2_name", "tier_clean", "total_score", "chain_score",
                "tape_score", "rank_in_l1", "rank_in_l2", "pct_rank_in_l1", "pct_rank_in_l2",
                "debunk_penalty", "dragon_decouple_flag", "wave_regime_tag", "wave_ex_ret_1m", "st3_top1_upf"):
        sub[col] = mdf[col].iloc[p_idx].to_numpy()

    r30_l, r80_l = [], []
    for r in sub.itertuples(index=False):
        et, m = int(r.sig_ti) + 1, int(r.j)
        px_in = float(px["ao"][et, m])
        _, _, n30 = ref._trace_trade_px(px, m, et, i1_cut, int(r.hd), px_in, cb30, cs30)
        _, _, n80 = ref._trace_trade_px(px, m, et, i1_cut, int(r.hd), px_in, cb80, cs80)
        r30_l.append(n30 * 100.0)
        r80_l.append(n80 * 100.0)
    sub["ret30_pct"] = r30_l
    sub["ret80_pct"] = r80_l
    return sub, _summarize_forensics(sub, end_date)


def _summarize_forensics(sub: pd.DataFrame, end_date: str) -> pd.DataFrame:
    """Summarize tier shares and 80bps performance across pools, periods, and branches."""
    tiers_all = ["T1_双硬核核心", "T2_中军与新切活票", "T3_弱共振慢票", "T4_边缘观察", "无主线归属"]
    per_defs = [("DEV25", core.IS_LO, core.DEV_END), ("IS", core.IS_LO, core.IS_HI), ("VAL", core.VAL_LO, core.VAL_HI)]
    if end_date >= core.OOS26_LO:
        per_defs.insert(0, ("FULL_5Y", core.IS_LO, end_date))
        per_defs.append(("OOS26", core.OOS26_LO, end_date))

    rows: list[dict[str, Any]] = []
    for per_nm, lo, hi in per_defs:
        sp = sub[(sub["date"] >= lo) & (sub["date"] <= hi)]
        yrs = max((pd.Timestamp(hi) - pd.Timestamp(lo)).days / 365.25, 0.25)
        for pool_nm, pm in [("ALL_PASSED", sp), ("TOP1_DAILY", sp[sp["is_top1"]]), ("ACT_1S", sp[sp["is_act1s"]])]:
            for br_nm in ("ALL", "POL", "US", "SG", "PB"):
                sb = pm if br_nm == "ALL" else pm[pm["br"] == br_nm]
                nb = len(sb)
                if nb == 0:
                    continue
                tot_log80 = float(np.sum(np.log1p(np.clip(sb["ret80_pct"].to_numpy() / 100.0, -0.99, 10.0))))
                groups = [(t, sb[sb["tier_clean"] == t]) for t in tiers_all]
                groups.append(("T1+T2", sb[sb["tier_clean"].isin(["T1_双硬核核心", "T2_中军与新切活票"])]))
                groups.append(("T3+T4+无归属", sb[sb["tier_clean"].isin(["T3_弱共振慢票", "T4_边缘观察", "无主线归属"])]))
                for t_lbl, st in groups:
                    nt = len(st)
                    if nt == 0:
                        rows.append({
                            "period": per_nm, "pool": pool_nm, "branch": br_nm, "tier": t_lbl,
                            "n": 0, "pool_n": nb, "share_pct": 0.0, "wr30_pct": np.nan, "wr80_pct": np.nan,
                            "mean30_pct": np.nan, "mean80_pct": np.nan, "med80_pct": np.nan,
                            "pnl_ratio_80": np.nan, "ann_log_contrib_pct": 0.0, "log_share_pct": 0.0,
                        })
                        continue
                    r30 = st["ret30_pct"].to_numpy(np.float64)
                    r80 = st["ret80_pct"].to_numpy(np.float64)
                    pos, neg = r80[r80 > 0], r80[r80 < 0]
                    pnlr = float(pos.mean() / abs(neg.mean())) if len(pos) and len(neg) else (9.99 if len(pos) else 0.0)
                    l80 = float(np.sum(np.log1p(np.clip(r80 / 100.0, -0.99, 10.0))))
                    rows.append({
                        "period": per_nm, "pool": pool_nm, "branch": br_nm, "tier": t_lbl,
                        "n": nt, "pool_n": nb, "share_pct": round(nt / nb * 100.0, 2),
                        "wr30_pct": round(float((r30 > 0).mean() * 100.0), 1),
                        "wr80_pct": round(float((r80 > 0).mean() * 100.0), 1),
                        "mean30_pct": round(float(r30.mean()), 2),
                        "mean80_pct": round(float(r80.mean()), 2),
                        "med80_pct": round(float(np.median(r80)), 2),
                        "pnl_ratio_80": round(pnlr, 2),
                        "ann_log_contrib_pct": round((np.expm1(l80 / yrs)) * 100.0, 2),
                        "log_share_pct": round(l80 / tot_log80 * 100.0, 1) if abs(tot_log80) > 1e-6 else 0.0,
                    })
    return pd.DataFrame(rows)


def _calc_universality(ev: core.Dev25Evaluator, top1: dict[int, int]) -> dict[str, Any]:
    """Compute universality stats (WR, Mean80, Med80, ExTop3_80) across IS, VAL, DEV25."""
    rets_all, rets_is, rets_vl = [], [], []
    for et in sorted(top1):
        ds_e = str(ev.dates[et])
        if core.CUTOFF_924_LO <= ds_e <= core.CUTOFF_924_HI:
            continue
        r80 = ev._get_trace(top1[et], 80.0)[2] * 100.0
        rets_all.append(r80)
        if ds_e <= core.IS_HI:
            rets_is.append(r80)
        else:
            rets_vl.append(r80)

    def _st(arr_l: list[float], pfx: str) -> dict[str, Any]:
        if not arr_l:
            return {f"{pfx}_WR80": np.nan, f"{pfx}_Mean80": np.nan, f"{pfx}_Med80": np.nan, f"{pfx}_Ex3_80": np.nan}
        a = np.asarray(arr_l, dtype=np.float64)
        ex3 = float(np.prod(1.0 + np.sort(a)[:-3] / 100.0)) if len(a) > 3 else 1.0
        return {
            f"{pfx}_WR80": round(float((a > 0).mean() * 100.0), 1),
            f"{pfx}_Mean80": round(float(a.mean()), 2),
            f"{pfx}_Med80": round(float(np.median(a)), 2),
            f"{pfx}_Ex3_80": round(ex3, 2),
        }

    return {**_st(rets_all, "EW_DEV"), **_st(rets_is, "EW_IS"), **_st(rets_vl, "EW_VL")}


def _judge_is_val_candidate(row: dict[str, Any], b: dict[str, Any]) -> dict[str, Any]:
    """Strict IS+VAL objective judge (anti-overfit & anti-single-era luck, zero 2026 peeking)."""
    b_is80, b_vl80, b_dev80 = float(b["EW_IS_80"]), float(b["EW_VL_80"]), float(b["EW_DEV_80"])
    b_2sis, b_2svl, b_2s = float(b["2S_IS_80"]), float(b["2S_VL_80"]), float(b["2S_DEV_80"])
    b_act80, b_mc50, b_p10 = float(b["Act1S_DEV_80"]), float(b["MC50_Med"]), float(b["MC50_P10"])

    r_is80, r_vl80, r_dev80 = float(row["EW_IS_80"]), float(row["EW_VL_80"]), float(row["EW_DEV_80"])
    r_2sis, r_2svl, r_2s = float(row["2S_IS_80"]), float(row["2S_VL_80"]), float(row["2S_DEV_80"])
    r_act80, r_mc50, r_p10 = float(row["Act1S_DEV_80"]), float(row["MC50_Med"]), float(row["MC50_P10"])

    active = (int(row["add_n"]) + int(row["drop_n"]) >= 3) or (int(row["diff_days"]) >= 3)
    era_ok = (r_is80 >= b_is80 * 0.98) and (r_vl80 >= b_vl80 * 0.98) and (r_2sis >= b_2sis * 0.95) and (r_2svl >= b_2svl * 0.95)
    both_ew_up = (r_is80 > b_is80) and (r_vl80 > b_vl80)
    gain_ok = (
        (r_dev80 >= b_dev80 * 1.03 and r_2s >= b_2s * 1.01 and r_act80 >= b_act80 * 1.00 and r_mc50 >= b_mc50 * 1.01 and r_p10 >= b_p10 * 0.98)
        or (both_ew_up and r_2s >= b_2s * 1.02 and r_mc50 >= b_mc50 * 1.02)
    )
    flags: list[str] = []
    if int(row["add_n"]) >= 5 and pd.notna(row["add_mean80"]) and float(row["add_mean80"]) <= 0.0:
        flags.append("POISON_ADDS")
    if int(row["drop_n"]) >= 3 and pd.notna(row["drop_mean80"]) and float(row["drop_mean80"]) > 2.5 and float(row["diff_dmean80"]) <= 1.0:
        flags.append("KILL_WINNERS")
    if int(row["diff_days"]) >= 2 and (float(row["diff_dmean80"]) <= 0.0 or (pd.notna(row["diff_d_ex1_80"]) and float(row["diff_d_ex1_80"]) <= -0.5)):
        flags.append("DIFF_NEG_OR_TOP1_LUCK")
    passed = active and era_ok and gain_ok and (len(flags) == 0)
    # Composite DEV25 score (strictly IS+VAL balanced)
    score_dev = (
        0.30 * (r_is80 / max(b_is80, 1e-6)) + 0.30 * (r_vl80 / max(b_vl80, 1e-6))
        + 0.20 * (r_2s / max(b_2s, 1e-6)) + 0.20 * (r_mc50 / max(b_mc50, 1e-6))
    )
    return {"pass_is_val": passed, "dev_score": round(score_dev, 4), "flags": ",".join(flags)}


def run_dev25_phase() -> tuple[pd.DataFrame, dict[str, Any]]:
    """Run strictly DEV25 (<= 2025-12-31) truncation audit, Task 1 DEV25 forensics, and S1_A..S1_E sweep."""
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df_all = pd.read_parquet(core.L50_DIR / "l50_master_panel_2021_2026.parquet")
    df_dev = df_all[df_all["date"].astype(str) <= core.DEV_END].sort_values(["date", "code6"], kind="mergesort").reset_index(drop=True)
    del df_all
    gc.collect()

    px_dev = core.ref._get_px(core.DEV_END)
    base52_dev = exp_lib.build_exact_l52_base(df_dev, px_dev, core.DEV_END)
    mdf_dev = pit_ldr.align_mainline_to_panel(df_dev, cutoff=core.DEV_END)
    trunc_drift = pit_ldr.verify_truncation_invariance(df_dev, mdf_dev, trunc_date="2024-12-31")
    print(f"[DEV25] rows={len(df_dev)}, trunc_2024_drift={trunc_drift:.1e}", flush=True)

    fv = exp_lib.build_feature_vectors(mdf_dev)
    ev = core.Dev25Evaluator(df_dev, {**base52_dev, "sc_l51": base52_dev["sc_l52"]}, px_dev)
    b_d = {k: v for k, v in ev.base_res.items() if not k.startswith("_")}
    b_u = _calc_universality(ev, ev.base_top1)
    assert b_d["nDays"] == 200 and abs(b_d["EW_DEV_80"] - 37.29) < 0.05, f"DEV25 base mismatch: {b_d}"

    base_aut = {
        "add_n": 0, "add_is_n": 0, "add_vl_n": 0, "add_wr80": np.nan, "add_mean30": np.nan, "add_mean80": np.nan,
        "add_exTop1_80": np.nan, "drop_n": 0, "drop_is_n": 0, "drop_vl_n": 0, "drop_wr80": np.nan,
        "drop_mean30": np.nan, "drop_mean80": np.nan, "drop_exTop1_80": np.nan, "diff_days": 0,
        "diff_is_days": 0, "diff_vl_days": 0, "to_cash": 0, "rerank_days": 0, "diff_dmean80": 0.0,
        "diff_d_ex1_80": np.nan, "diff_win_pct": np.nan,
    }
    rows: list[dict[str, Any]] = [{
        "group": "BASE", "family": "L52_BASE", "name": "L52_BASE", "branch": "ALL", "mode": "base", "pval": 0.0,
        **b_d, **b_u, **base_aut, "pass_is_val": False, "dev_score": 1.0, "flags": "",
    }]

    specs = exp_lib.build_stage1_all_specs()
    for sp in specs:
        d_vec = sp["delta_fn"](fv, 1.0, 1.0) if sp["delta_fn"] else None
        v_vec = sp["veto_fn"](fv, 1.0) if sp["veto_fn"] else None
        sc_n = exp_lib.apply_l52_variant(df_dev, base52_dev, delta=d_vec, veto_mask=v_vec, branch_target=sp["branch"], mode=sp["mode"])
        res_v = ev.eval_variant(sc_n)
        aut_v = ev.autopsy_trades(sc_n, res_v["_top1"])
        u_v = _calc_universality(ev, res_v["_top1"])
        v_d = {k: v for k, v in res_v.items() if not k.startswith("_")}
        jd = _judge_is_val_candidate({**v_d, **aut_v}, b_d)
        rows.append({
            "group": sp["group"], "family": sp["family"], "name": sp["name"], "branch": sp["branch"],
            "mode": sp["mode"], "pval": sp["pval"], **v_d, **u_v, **aut_v, **jd,
        })

    res_df = pd.DataFrame(rows)
    res_df.to_csv(OUT_DIR / "stage1_results.csv", index=False)
    print(f"[DEV25 DONE] tested={len(specs)} variants in {time.time()-t0:.1f}s | pass_is_val={int(res_df['pass_is_val'].sum())}", flush=True)
    return res_df, {"trunc_2024_drift": trunc_drift, "base_dev25": b_d}


def _compute_d15_metrics_full(
    df: pd.DataFrame, sc_vec: np.ndarray, base52: dict[str, Any], px: dict[str, Any],
    p5_ref: dict[str, list[float]] | None = None,
) -> tuple[dict[str, Any], dict[str, list[float]]]:
    """Compute complete D15 metrics across FULL, IS, VAL, and OOS26 via l50_referee_ext."""
    r = rext.evaluate_strategy_ext(
        df, sc_vec, base52["hd"], sweet_lo=-2.0, sweet_hi=4.5, thr=95.0,
        tier_vec=base52["tr"], tie_vec=base52["tie"], veto_mask=base52["veto"],
        px=px, l48_p5_ref=p5_ref, end_date=core.FULL_END,
    )
    ex = core.eval_80bps_and_ex(df, sc_vec, base52["hd"], base52["tr"], base52["tie"], base52["veto"], px, core.FULL_END)
    ew, s2_30, s2_120 = r["EW_Top1"], r["TwoSlot"]["30bps"], r["TwoSlot"]["120bps"]
    p5f, p5o = r["MC50_Perturb5"]["FULL"], r["MC50_Perturb5"]["OOS26"]

    dates, c300 = px["dates"], px["c300_c"]
    i1_cut = int(np.searchsorted(dates, core.FULL_END, side="right")) - 1
    i0_full = int(np.searchsorted(dates, core.IS_LO, side="left"))
    i0_val = int(np.searchsorted(dates, core.VAL_LO, side="left"))
    i0_o26 = int(np.searchsorted(dates, core.OOS26_LO, side="left"))
    top1, *_ = ref._pick_and_sort_pool(
        df, sc_vec, base52["hd"], None, None, -2.0, 4.5, 95.0,
        base52["tr"], base52["tie"], base52["veto"], i1_cut,
    )
    cb30, cs30 = calc_fee_rates(30.0)
    tr30 = {}
    for et, r0 in sorted(top1.items()):
        m = int(df["j"].iat[r0])
        ex_t, dr, nr = ref._trace_trade_px(px, m, et, i1_cut, int(base52["hd"][r0]), float(px["ao"][et, m]), cb30, cs30)
        tr30[et] = (ex_t, dr, nr, int(df["sig_ti"].iat[r0]))
    act_is = ref._replay_single_slot(tr30, dates[: i1_cut + 1], c300[: i1_cut + 1], i0_full, int(np.searchsorted(dates, core.IS_HI, side="right")) - 1, 0)
    act_vl = ref._replay_single_slot(tr30, dates[: i1_cut + 1], c300[: i1_cut + 1], i0_val, int(np.searchsorted(dates, core.VAL_HI, side="right")) - 1, 0)

    out = {
        "nDays": int(ew["n_signal_days"]),
        "EW_FU_30": ew["FULL_30"]["mult"], "EW_FU_80": ex["EW80_FU"], "EW_FU_120": ew["FULL_120"]["mult"],
        "EW_IS_30": ew["TRAIN_30"]["mult"], "EW_IS_120": ew["TRAIN_120"]["mult"],
        "EW_VL_30": ew["VAL_30"]["mult"], "EW_VL_120": ew["VAL_120"]["mult"],
        "EW_26_30": ew["OOS26_30"]["mult"], "EW_26_80": ex["EW80_26"], "EW_26_120": ew["OOS26_120"]["mult"],
        "EW_WR": ew["FULL_30"]["wr_pct"], "EW_PnLR": ew["FULL_30"]["pnl_ratio"],
        "EW_Ex3": ew["FULL_30"]["ex3_mult"], "EW_Ex5": ex["EW_Ex5_30"], "EW_Ex5_80": ex["EW_Ex5_80"],
        "EW_MDD": ew["FULL_30"]["mdd_pct"], "EW_Ex300": ew["FULL_30"]["ex300_pct"],
        "EW_26_WR": ew["OOS26_30"]["wr_pct"], "EW_26_Ex300": ew["OOS26_30"]["ex300_pct"],
        "2S_FU_30": s2_30["FULL"]["mult"], "2S_FU_80": ex["2S80_FU"], "2S_FU_120": s2_120["FULL"]["mult"],
        "2S_26_30": s2_30["OOS26"]["mult"], "2S_26_80": ex["2S80_26"], "2S_MDD": s2_30["FULL"]["mdd_pct"],
        "Act1S_FU_30": p5f["Actual_Start0"], "Act1S_FU_80": ex["Act1S80_FU"], "Act1S_FU_120": ex["Act1S120_FU"],
        "Act1S_IS_30": act_is["mult"], "Act1S_VL_30": act_vl["mult"],
        "Act1S_Ex3": p5f["Actual_Start0_Ex3"], "Act1S_WR": p5f["Actual_Start0_WR"],
        "Act1S_PnLR": p5f["Actual_Start0_PnLR"], "Act1S_MDD": p5f["Actual_Start0_MDD"],
        "Act1S_Ex300": p5f["Actual_Start0_Ex300"],
        "OOS26_1S_30": p5o["Actual_Start0"], "OOS26_1S_WR": p5o["Actual_Start0_WR"],
        "OOS26_1S_Ex300": p5o["Actual_Start0_Ex300"], "OOS26_1S_N": p5o["Actual_Start0_N"],
        "MC50_Med": p5f["Perturb5_Med"], "MC50_P10": p5f["Perturb5_P10"], "Beat_L52_Pct": p5f["Beat_L48_Pct"],
    }
    return out, r["perturb5_raw_mults"]


def _run_joint50_mc(
    df: pd.DataFrame, base52: dict[str, Any], px: dict[str, Any], perturb_fn: Any,
) -> dict[str, Any]:
    """Run 50x joint +-10% Monte Carlo perturbation across L5.2 core + Stage 1 params."""
    dates, c300 = px["dates"], px["c300_c"]
    i1_cut = int(np.searchsorted(dates, core.FULL_END, side="right")) - 1
    i0_full = int(np.searchsorted(dates, core.IS_LO, side="left"))
    i0_o26 = int(np.searchsorted(dates, core.OOS26_LO, side="left"))
    cb30, cs30 = calc_fee_rates(30.0)
    jj, sig_ti, hd = df["j"].to_numpy(np.int32), df["sig_ti"].to_numpy(np.int32), base52["hd"]
    tr_cache: dict[tuple[int, int], tuple[int, np.ndarray, float]] = {}
    s2_cache: dict[tuple[int, int, float], tuple[int, np.ndarray, float]] = {}
    rng = np.random.default_rng(20261214)
    ew_ms, s2_ms, a1_ms, o26_ms = [], [], [], []
    for _ in range(50):
        sc_pre_p, c6_p = core._build_perturbed_l5_pre(df, base52, rng)
        sc_p = perturb_fn(sc_pre_p, c6_p, rng)
        top1, pool, *_ = ref._pick_and_sort_pool(df, sc_p, hd, None, None, -2.0, 4.5, 95.0, base52["tr"], base52["tie"], base52["veto"], i1_cut)
        dr_l = [[] for _ in range(i1_cut + 1)]
        tr30_p = {}
        for et, r0 in sorted(top1.items()):
            if core.CUTOFF_924_LO <= str(dates[et]) <= core.CUTOFF_924_HI:
                continue
            k = (r0, int(hd[r0]))
            if k not in tr_cache:
                m = int(jj[r0])
                tr_cache[k] = ref._trace_trade_px(px, m, et, i1_cut, int(hd[r0]), float(px["ao"][et, m]), cb30, cs30)
            ex_t, dr_t, net_t = tr_cache[k]
            tr30_p[et] = (ex_t, dr_t, net_t, int(sig_ti[r0]))
            for si, rv in enumerate(dr_t):
                if et + si <= i1_cut:
                    dr_l[et + si].append(float(rv))
        p30_a = np.array([float(np.mean(x)) if x else 0.0 for x in dr_l], dtype=np.float64)
        ew_ms.append(float(np.prod(1.0 + p30_a[i0_full:])))
        a1_ms.append(ref._replay_single_slot(tr30_p, dates[: i1_cut + 1], c300[: i1_cut + 1], i0_full, i1_cut, 0)["mult"])
        o26_ms.append(ref._replay_single_slot(tr30_p, dates[: i1_cut + 1], c300[: i1_cut + 1], i0_o26, i1_cut, 0)["mult"])
        s2_ms.append(rext.eval_k_slot_portfolio(px, df, pool, sig_ti, jj, hd, None, None, base52["veto"], i0_full, i1_cut, K=2, rt_bps=30.0, trace_cache=s2_cache)["FULL"]["mult"])
    return {
        "Joint50_EW_Med": round(float(np.median(ew_ms)), 2),
        "Joint50_2S_Med": round(float(np.median(s2_ms)), 2),
        "Joint50_Act1S_Med": round(float(np.median(a1_ms)), 2),
        "Joint50_Act1S_P10": round(float(np.percentile(a1_ms, 10)), 2),
        "Joint50_OOS26_Med": round(float(np.median(o26_ms)), 2),
    }


def compute_era_turnover_breakdown(
    df: pd.DataFrame, mdf: pd.DataFrame, sc_items: list[tuple[str, np.ndarray]],
    base52: dict[str, Any], px: dict[str, Any],
) -> pd.DataFrame:
    """Compute F077 Era & 3-Tier T-1 Market Turnover + StockAmt>=10yi breakdown (80bps EW Top1)."""
    dates = px["dates"]
    i1_cut = int(np.searchsorted(dates, core.FULL_END, side="right")) - 1
    cb80, cs80 = calc_fee_rates(80.0)
    sig_ti = df["sig_ti"].to_numpy(np.int32)
    jj = df["j"].to_numpy(np.int32)
    hd = base52["hd"]
    ds_all = df["date"].astype(str).to_numpy()
    mkt_all = pd.to_numeric(mdf["mkt_amt_yi"], errors="coerce").to_numpy(np.float64)
    stk_all = pd.to_numeric(mdf["stock_amt_yi"], errors="coerce").to_numpy(np.float64)

    rows: list[dict[str, Any]] = []
    for sp_nm, sc_v in sc_items:
        top1, *_ = ref._pick_and_sort_pool(
            df, sc_v, hd, None, None, -2.0, 4.5, 95.0,
            base52["tr"], base52["tie"], base52["veto"], i1_cut,
        )
        recs = []
        for et in sorted(top1):
            r0 = top1[et]
            d_s = str(ds_all[r0])
            if core.CUTOFF_924_LO <= str(dates[et]) <= core.CUTOFF_924_HI:
                continue
            m = int(jj[r0])
            _, _, n80 = ref._trace_trade_px(px, m, et, i1_cut, int(hd[r0]), float(px["ao"][et, m]), cb80, cs80)
            recs.append({
                "date": d_s, "ret80": n80 * 100.0,
                "mkt": float(mkt_all[r0]), "stk": float(stk_all[r0]), "br": str(base52["br"][r0]),
            })
        tdf = pd.DataFrame(recs)
        d = tdf["date"]
        mk = tdf["mkt"]
        sa = tdf["stk"]
        slices = [
            ("ERA", "P1a_21_24Q3", d <= "2024-09-23"),
            ("ERA", "P1b_24Q4", (d >= "2024-10-11") & (d <= "2024-12-31")),
            ("ERA", "P2_2025", (d >= "2025-01-01") & (d <= "2025-12-31")),
            ("ERA", "P3a_26H1", (d >= "2026-01-01") & (d <= "2026-06-30")),
            ("ERA", "P3b_26H2", d >= "2026-07-01"),
            ("MKT_BAND", "MKT_LT_13T", mk < 13000.0),
            ("MKT_BAND", "MKT_13T_17T", (mk >= 13000.0) & (mk < 17000.0)),
            ("MKT_BAND", "MKT_17T_20T", (mk >= 17000.0) & (mk < 20000.0)),
            ("MKT_BAND", "MKT_GE_20T", mk >= 20000.0),
            ("MKT_SWITCH", "MKT_GE_13T", mk >= 13000.0),
            ("MKT_SWITCH", "MKT_GE_17T", mk >= 17000.0),
            ("MKT_SWITCH", "MKT_LT_17T", mk < 17000.0),
            ("STK_AMT", "STK_GE10_OLD(<=24Q3)", (sa >= 10.0) & (d <= "2024-09-23")),
            ("STK_AMT", "STK_GE10_NEW(>=24Q4)", (sa >= 10.0) & (d >= "2024-10-11")),
            ("STK_AMT", "STK_GE10_26H2", (sa >= 10.0) & (d >= "2026-07-01")),
            ("STK_AMT", "STK_LT10_NEW(>=24Q4)", (sa < 10.0) & (d >= "2024-10-11")),
        ]
        for dim, sl_nm, m_sl in slices:
            sub = tdf[m_sl]
            n = len(sub)
            if n == 0:
                rows.append({"Spec": sp_nm, "Dim": dim, "Slice": sl_nm, "n": 0, "WR80": np.nan, "Mean80": np.nan, "Med80": np.nan, "Ex3_Mean80": np.nan, "PnLR80": np.nan})
                continue
            r = sub["ret80"].to_numpy(np.float64)
            pos, neg = r[r > 0], r[r < 0]
            pnlr = float(pos.mean() / abs(neg.mean())) if len(pos) and len(neg) else (9.99 if len(pos) else 0.0)
            ex3_m = float(np.sort(r)[:-3].mean()) if n > 3 else np.nan
            rows.append({
                "Spec": sp_nm, "Dim": dim, "Slice": sl_nm, "n": n,
                "WR80": round(float((r > 0).mean() * 100.0), 1),
                "Mean80": round(float(r.mean()), 2),
                "Med80": round(float(np.median(r)), 2),
                "Ex3_Mean80": round(ex3_m, 2) if np.isfinite(ex3_m) else np.nan,
                "PnLR80": round(pnlr, 2),
            })
    return pd.DataFrame(rows)


def run_unbox_phase(freeze_names: list[str], diag_names: list[str] | None = None) -> pd.DataFrame:
    """Single blind unbox on <=2 frozen candidates + full 5Y Task 1 forensics."""
    assert len(freeze_names) <= 2, f"Max 2 frozen candidates allowed, got {freeze_names}"
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(core.L50_DIR / "l50_master_panel_2021_2026.parquet")
    px = core.ref._get_px(core.FULL_END)
    base52 = exp_lib.build_exact_l52_base(df, px, core.FULL_END)
    mdf = pit_ldr.align_mainline_to_panel(df, cutoff=core.FULL_END)
    fv = exp_lib.build_feature_vectors(mdf)

    # Full 5Y Task 1 Forensics
    _, for_sum = compute_forensics_tables(df, mdf, base52, px, core.FULL_END)
    for_sum.to_csv(OUT_DIR / "stage1_forensics_by_tier.csv", index=False)

    # Physical 2024-12-31 truncation base for score drift check
    m_24 = df["date"].astype(str).to_numpy() <= "2024-12-31"
    df_24 = df.loc[m_24].reset_index(drop=True)
    px_24 = core.ref._get_px("2024-12-31")
    base52_24 = exp_lib.build_exact_l52_base(df_24, px_24, "2024-12-31")
    mdf_24 = pit_ldr.align_mainline_to_panel(df_24, cutoff="2024-12-31")
    fv_24 = exp_lib.build_feature_vectors(mdf_24)

    spec_map = {s["name"]: s for s in exp_lib.build_stage1_all_specs()}
    cands: list[tuple[str, dict[str, Any] | None, np.ndarray, np.ndarray]] = [
        ("L52_BASE", None, base52["sc_l52"], base52_24["sc_l52"]),
    ]
    for fn in freeze_names:
        sp = spec_map[fn]
        d_f = sp["delta_fn"](fv, 1.0, 1.0) if sp["delta_fn"] else None
        v_f = sp["veto_fn"](fv, 1.0) if sp["veto_fn"] else None
        sc_f = exp_lib.apply_l52_variant(df, base52, delta=d_f, veto_mask=v_f, branch_target=sp["branch"], mode=sp["mode"])
        d_24 = sp["delta_fn"](fv_24, 1.0, 1.0) if sp["delta_fn"] else None
        v_24 = sp["veto_fn"](fv_24, 1.0) if sp["veto_fn"] else None
        sc_24 = exp_lib.apply_l52_variant(df_24, base52_24, delta=d_24, veto_mask=v_24, branch_target=sp["branch"], mode=sp["mode"])
        cands.append((fn, sp, sc_f, sc_24))

    rows: list[dict[str, Any]] = []
    spot_all: dict[str, list[dict[str, Any]]] = {}
    p5_ref = None
    for nm, sp, sc_f, sc_24 in cands:
        met, p5_raw = _compute_d15_metrics_full(df, sc_f, base52, px, p5_ref=p5_ref)
        if nm == "L52_BASE":
            p5_ref = p5_raw
            assert met["nDays"] == 254 and abs(met["EW_FU_30"] - 121.99) < 0.02 and abs(met["EW_FU_80"] - 80.28) < 0.02 and abs(met["Act1S_FU_30"] - 552.88) < 0.05
        # Score truncation drift (replace -1e9 sentinel safe comparison; exclude 2024-12-30 entry=2024-12-31 for non_bumping)
        chk_m = (df["date"].astype(str).to_numpy() <= "2024-12-27") if (sp and sp["mode"] == "non_bumping") else m_24
        sc_24_aligned = sc_24[df_24["date"].astype(str).to_numpy() <= "2024-12-27"] if (sp and sp["mode"] == "non_bumping") else sc_24
        a24 = np.where(sc_f[chk_m] > -1e8, sc_f[chk_m], -999.0)
        b24 = np.where(sc_24_aligned > -1e8, sc_24_aligned, -999.0)
        sc_drift = float(np.max(np.abs(a24 - b24)))
        assert sc_drift < 1e-6, f"Score 2024 truncation drift for {nm}: {sc_drift}"

        pfn = exp_lib.build_l52_perturb_fn(sp, fv, df, base52)
        j50 = _run_joint50_mc(df, base52, px, pfn)
        j50["Joint50_Retain_Pct"] = round(j50["Joint50_Act1S_Med"] / max(float(met["Act1S_FU_30"]), 1e-6) * 100.0, 1)
        scs = [] if nm == "L52_BASE" else core.spot_check_a_daily(df, base52["sc_l52"], sc_f, base52, px, core.FULL_END, top_k=5)
        spot_all[nm] = scs
        sp_max = max([x["abs_diff"] for x in scs], default=0.0)
        rows.append({"Spec": nm, **met, **j50, "Trunc24_Drift": round(sc_drift, 10), "SpotCheck_MaxDiff": sp_max})

    unbox_df = pd.DataFrame(rows)
    unbox_df.to_csv(OUT_DIR / "stage1_unbox_results.csv", index=False)
    (OUT_DIR / "stage1_spot_checks.json").write_text(json.dumps(spot_all, indent=2, ensure_ascii=False), encoding="utf-8")

    # Era & Turnover breakdown for L52_BASE + frozen + diag Stage 1 candidates
    era_items: list[tuple[str, np.ndarray]] = [(nm, sc_f) for nm, _, sc_f, _ in cands]
    for dn in (diag_names or []):
        if dn in dict(era_items):
            continue
        sp = spec_map[dn]
        d_f = sp["delta_fn"](fv, 1.0, 1.0) if sp["delta_fn"] else None
        v_f = sp["veto_fn"](fv, 1.0) if sp["veto_fn"] else None
        era_items.append((dn, exp_lib.apply_l52_variant(df, base52, delta=d_f, veto_mask=v_f, branch_target=sp["branch"], mode=sp["mode"])))
    era_df = compute_era_turnover_breakdown(df, mdf, era_items, base52, px)
    era_df.to_csv(OUT_DIR / "stage1_era_turnover_breakdown.csv", index=False)

    # Merge unbox columns cleanly back into stage1_results.csv if present
    res_p = OUT_DIR / "stage1_results.csv"
    if res_p.exists():
        rdf = pd.read_csv(res_p)
        u_ren = unbox_df.rename(columns={c: f"UNBOX_{c}" for c in unbox_df.columns if c != "Spec"})
        for col in [c for c in rdf.columns if c.startswith("UNBOX_")]:
            rdf = rdf.drop(columns=[col])
        rdf = rdf.merge(u_ren, left_on="name", right_on="Spec", how="left").drop(columns=["Spec"])
        rdf.to_csv(res_p, index=False)

    print("[UNBOX DONE]", flush=True)
    print(unbox_df[["Spec", "nDays", "EW_FU_30", "EW_FU_80", "EW_FU_120", "2S_FU_30", "Act1S_FU_30", "Act1S_Ex3", "OOS26_1S_30", "EW_26_80", "MC50_Med", "MC50_P10", "Joint50_Act1S_Med", "Joint50_Retain_Pct", "Trunc24_Drift", "SpotCheck_MaxDiff"]].to_string(index=False), flush=True)
    return unbox_df


def main() -> None:
    ap = argparse.ArgumentParser(description="RD062 Stage 1 L5.2 x New 82-Track Mainline Master Audit")
    ap.add_argument("--phase", choices=("dev25", "unbox", "all"), default="dev25")
    ap.add_argument("--freeze", default="", help="Comma-separated <=2 frozen candidate names from DEV25")
    ap.add_argument("--diag", default="", help="Comma-separated extra diagnostic names for Era/Turnover breakdown")
    args = ap.parse_args()
    if args.phase in ("dev25", "all"):
        run_dev25_phase()
    if args.phase in ("unbox", "all"):
        fnames = [x.strip() for x in args.freeze.split(",") if x.strip()]
        dnames = [x.strip() for x in args.diag.split(",") if x.strip()]
        run_unbox_phase(fnames, dnames)


if __name__ == "__main__":
    main()
