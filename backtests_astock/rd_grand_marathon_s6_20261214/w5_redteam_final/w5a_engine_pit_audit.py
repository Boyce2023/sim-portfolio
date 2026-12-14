#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""w5a_engine_pit_audit.py — Wave 5 Independent Red Team A: Full Engine, Timestamp/5m, Y5 M2 & Raw OHLCV Audit."""
from __future__ import annotations

import json, os, sys, time
from pathlib import Path
from typing import Any

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd

CUR = Path(__file__).resolve().parent
SIM = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio")
T4 = SIM / "backtests_astock/rd_subacct_v3_opt_20261214/track4_v3_critic"
W3 = SIM / "backtests_astock/rd_lingering_dragon_repeat_20261214/w3_integration"
W4D = SIM / "backtests_astock/rd_grand_marathon_s6_20261214/w4d_capital_and_ablation"
for _p in (CUR, T4, W3, W4D):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from _w3_joint_eval import load_track1_fast_ctx  # noqa: E402
from _t2_yield_data import load_universal_stk_map  # noqa: E402
from s5_tier2_uncond_yield_engine import (  # noqa: E402
    compute_window_metrics,
    count_s5_drops,
    prepare_tier2_candidates,
    run_s5_tier2_forward_mirror,
)
from _w5a_helpers import (  # noqa: E402
    apply_l2_m30_extra_slip,
    build_t1_preclear_tier2_df,
    load_raw_daily_ohlcv,
    load_s5_variant_pools,
    load_union_5m_0930_bars,
    zt_dt_half_up_raw,
)


def _norm_pq(path: str) -> pd.DataFrame:
    df = pd.read_parquet(path).copy()
    df["code6"] = df["code6"].astype(str).str.zfill(6)
    df["buy_date"] = df["buy_date"].astype(str).str[:10]
    df["exit_date"] = df["exit_date"].astype(str).str[:10]
    if "gross_ret" not in df.columns and "net_ret_080" in df.columns:
        df["gross_ret"] = (1.0 + df["net_ret_080"].astype(float)) / 0.992 - 1.0
    if "score" not in df.columns:
        df["score"] = 0.0
    if "buy_hhmm" not in df.columns:
        df["buy_hhmm"] = 925
    if "exit_hhmm" not in df.columns:
        df["exit_hhmm"] = 1500
    return df


def _bootstrap_and_randstart(dr: np.ndarray, tdf: pd.DataFrame, n_iter: int = 200) -> tuple[float, float]:
    """200x random trade-bootstrap p10 (at 120bps) & 200x random 200-day start window p10."""
    rng = np.random.default_rng(20261214)
    rets = tdf["net_ret"].to_numpy(float) if (tdf is not None and not tdf.empty) else np.array([], dtype=float)
    if len(rets) == 0:
        return 1.0, 1.0
    boot_navs = [float(np.prod(1.0 + rng.choice(rets, size=len(rets), replace=True))) for _ in range(n_iter)]
    T = len(dr)
    wlen = min(200, max(60, T // 2))
    starts = rng.integers(0, max(1, T - wlen + 1), size=n_iter)
    sub_navs = [float(np.prod(1.0 + dr[s : s + wlen])) for s in starts]
    return round(float(np.percentile(boot_navs, 10)), 2), round(float(np.percentile(sub_navs, 10)), 2)


def run_arch_suite(
    ctx: dict[str, Any], s5_pools: dict[str, Any], v3_map: dict[str, pd.DataFrame], stk_map: dict[str, dict[str, Any]],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    cache, base = ctx["cache"], ctx["base"]
    rp, prev_all = base["raw_pit"], base["prev_all"]
    cal_h, cal_l = cache["cal_h"], cache["cal_l"]
    hi_l = cal_l[-1]

    v2_base, v3_base = cache["v2_p13"], cache["v3_clean"]
    v2_t9a, v3_t9a = s5_pools["v2_plus_a"], s5_pools["v3_plus_a"]
    v2_t9b, v3_t9b = s5_pools["v2_plus_b"], s5_pools["v3_plus_b"]

    t2_abn = prepare_tier2_candidates(v3_map["AbnCombo"], "Abn_V3", prev_all, rp["mkt_amt_t"], rp["ice_3d_max"], min_amt_t=1.3, sub_prio=0.0)
    t2_y5 = prepare_tier2_candidates(v3_map["Y5"], "Y5_V3", prev_all, rp["mkt_amt_t"], rp["ice_3d_max"], min_amt_t=1.3, sub_prio=0.1)
    t2_dual = pd.concat([t2_abn, t2_y5], ignore_index=True)
    t2_abn_pre = build_t1_preclear_tier2_df(t2_abn, stk_map)
    t2_dual_pre = build_t1_preclear_tier2_df(t2_dual, stk_map)

    specs = [
        ("A0_S5_BASE", v2_base, v3_base, None, "plan_A", 30.0),
        ("A1_S5_T9a_L2M30", v2_t9a, v3_t9a, None, "plan_A", 30.0),
        ("A1_L2M30_plus50bps", apply_l2_m30_extra_slip(v2_t9a, 50.0, stk_map), apply_l2_m30_extra_slip(v3_t9a, 50.0, stk_map), None, "plan_A", 30.0),
        ("A1_L2M30_plus100bps", apply_l2_m30_extra_slip(v2_t9a, 100.0, stk_map), apply_l2_m30_extra_slip(v3_t9a, 100.0, stk_map), None, "plan_A", 30.0),
        ("A1_L2M30_plus150bps", apply_l2_m30_extra_slip(v2_t9a, 150.0, stk_map), apply_l2_m30_extra_slip(v3_t9a, 150.0, stk_map), None, "plan_A", 30.0),
        ("A2_T9a_Abn_PlanA", v2_t9a, v3_t9a, t2_abn, "plan_A", 30.0),
        ("A2_T9a_Abn_PlanB", v2_t9a, v3_t9a, t2_abn, "plan_B", 30.0),
        ("A2_T9a_Abn_T1Preclear_0bps", v2_t9a, v3_t9a, t2_abn_pre, "plan_A", 0.0),
        ("A2_T9a_Abn_T1Preclear_30bps", v2_t9a, v3_t9a, t2_abn_pre, "plan_A", 30.0),
        ("A2_PlanA_SwapPlus50bps", v2_t9a, v3_t9a, t2_abn, "plan_A", 80.0),
        ("A2_PlanA_SwapPlus100bps", v2_t9a, v3_t9a, t2_abn, "plan_A", 130.0),
        ("A2_PlanA_SwapPlus150bps", v2_t9a, v3_t9a, t2_abn, "plan_A", 180.0),
        ("A3_T9a_AbnY5_PlanA", v2_t9a, v3_t9a, t2_dual, "plan_A", 30.0),
        ("A3_T9a_AbnY5_PlanB", v2_t9a, v3_t9a, t2_dual, "plan_B", 30.0),
        ("A3_T9a_AbnY5_T1Preclear_0bps", v2_t9a, v3_t9a, t2_dual_pre, "plan_A", 0.0),
        ("A3_T9a_AbnY5_T1Preclear_30bps", v2_t9a, v3_t9a, t2_dual_pre, "plan_A", 30.0),
        ("A3_PlanA_SwapPlus50bps", v2_t9a, v3_t9a, t2_dual, "plan_A", 80.0),
        ("A3_PlanA_SwapPlus100bps", v2_t9a, v3_t9a, t2_dual, "plan_A", 130.0),
        ("A3_PlanA_SwapPlus150bps", v2_t9a, v3_t9a, t2_dual, "plan_A", 180.0),
        ("A4_T9b_Abn_PlanA", v2_t9b, v3_t9b, t2_abn, "plan_A", 30.0),
    ]

    rows, runs_120 = [], {}
    base_tdf2, base_tdf3 = None, None
    for tag, d2, d3, dt2, ym, pbps in specs:
        out_f = {}
        for fb in (80.0, 120.0, 150.0, 200.0):
            r2 = run_s5_tier2_forward_mirror(base["assets"], d2, dt2, stk_map, ctx["rk_h"], cal_h, prev_all, rp["hs300_map"], fb, pbps, ym, ice_3d_map=rp["ice_3d_max"])
            r3 = run_s5_tier2_forward_mirror(base["assets"], d3, dt2, stk_map, ctx["rk_l"], cal_l, prev_all, rp["hs300_map"], fb, pbps, ym, base["zdjk_fn"], True, False, rp["mkt_amt_t"], rp["ice_3d_max"])
            out_f[int(fb)] = (r2, r3)
        r2_120, r3_120 = out_f[120]
        runs_120[tag] = {"r2": r2_120, "r3": r3_120}
        if tag == "A0_S5_BASE":
            base_tdf2, base_tdf3 = r2_120["tdf"], r3_120["tdf"]
        d_m2, c_m2 = count_s5_drops(base_tdf2, r2_120["tdf"])
        d_m3, c_m3 = count_s5_drops(base_tdf3, r3_120["tdf"])
        # Physical 2024-12-31 truncation drift check: drop all >=2025-01-01 from Tier-2 & S5 pools
        dt2_cut = dt2[dt2["buy_date"] <= "2024-12-31"].copy() if (dt2 is not None and not dt2.empty) else None
        r2_cut = run_s5_tier2_forward_mirror(base["assets"], d2[d2["buy_date"] <= "2024-12-31"], dt2_cut, stk_map, ctx["rk_h"], cal_h, prev_all, rp["hs300_map"], 120.0, pbps, ym, ice_3d_map=rp["ice_3d_max"])
        trunc_drift = abs(float(np.prod(1.0 + r2_cut["dr"])) - float(np.prod(1.0 + r2_120["dr"])))
        m2_120 = compute_window_metrics(r2_120, "2021-11-16", "2024-12-31")
        p1a_120 = compute_window_metrics(r2_120, "2021-11-16", "2024-09-23")
        p1b_120 = compute_window_metrics(r2_120, "2024-09-24", "2024-12-31")
        p2_120 = compute_window_metrics(r3_120, "2025-02-13", "2025-12-31")
        p3_120 = compute_window_metrics(r3_120, "2026-01-01", hi_l)
        p4_120 = compute_window_metrics(r3_120, "2026-07-01", hi_l)
        m3_120 = compute_window_metrics(r3_120, "2025-02-13", hi_l)
        boot_p10, rstart_p10 = _bootstrap_and_randstart(r3_120["dr"], r3_120["tdf"], 200) if tag in ("A0_S5_BASE", "A1_S5_T9a_L2M30", "A2_T9a_Abn_PlanA", "A3_T9a_AbnY5_PlanA", "A2_T9a_Abn_T1Preclear_0bps", "A3_T9a_AbnY5_T1Preclear_0bps") else (np.nan, np.nan)
        rows.append({
            "tag": tag, "yield_mode": ym, "preempt_bps": pbps, "trunc_drift": trunc_drift,
            "M2_80x": compute_window_metrics(out_f[80][0], "2021-11-16", "2024-12-31")["nav"],
            "M2_120x": m2_120["nav"], "M2_mdd120": m2_120["mdd%"], "P1a_120x": p1a_120["nav"], "P1b_120x": p1b_120["nav"],
            "P2_120x": p2_120["nav"], "P3_26OOS_120x": p3_120["nav"], "P4_26H2_120x": p4_120["nav"],
            "M3_80x": compute_window_metrics(out_f[80][1], "2025-02-13", hi_l)["nav"],
            "M3_120x": m3_120["nav"], "M3_150x": compute_window_metrics(out_f[150][1], "2025-02-13", hi_l)["nav"],
            "M3_200x": compute_window_metrics(out_f[200][1], "2025-02-13", hi_l)["nav"],
            "M3_mdd120": m3_120["mdd%"], "M3_n_t2": m3_120["n_t2"], "M3_y_n": m3_120["t2_yield_n"],
            "M3_drop_s5": d_m3, "M3_blk": len(r3_120["blocked_events"]),
            "M3_exTop1_direct": m3_120["nav_exTop1"], "M3_exTop3_direct": m3_120["nav_exTop3"],
            "M3_boot200_p10": boot_p10, "M3_randstart200_p10": rstart_p10,
        })
    return pd.DataFrame(rows), runs_120


def audit_5m_y5m2_and_raw_ohlcv(
    runs_120: dict[str, Any], v3_map: dict[str, pd.DataFrame],
) -> dict[str, Any]:
    a0_r2, a0_r3 = runs_120["A0_S5_BASE"]["r2"]["tdf"], runs_120["A0_S5_BASE"]["r3"]["tdf"]
    a1_r2, a1_r3 = runs_120["A1_S5_T9a_L2M30"]["r2"]["tdf"], runs_120["A1_S5_T9a_L2M30"]["r3"]["tdf"]
    a2_r2, a2_r3 = runs_120["A2_T9a_Abn_PlanA"]["r2"]["tdf"], runs_120["A2_T9a_Abn_PlanA"]["r3"]["tdf"]
    a3_r2, a3_r3 = runs_120["A3_T9a_AbnY5_PlanA"]["r2"]["tdf"], runs_120["A3_T9a_AbnY5_PlanA"]["r3"]["tdf"]

    # 1. Identify all L2_WEAK_OPEN_M30 modified trades (A1 vs A0 on s_20cm_l2_inst)
    l2_mods = []
    for ep, b_df, n_df in [("M2", a0_r2, a1_r2), ("M3", a0_r3, a1_r3)]:
        bl = {(str(r.buy_date)[:10], str(r.code6).zfill(6)): r for r in b_df[b_df["sid"] == "s_20cm_l2_inst"].itertuples(index=False)}
        for r in n_df[n_df["sid"] == "s_20cm_l2_inst"].itertuples(index=False):
            k = (str(r.buy_date)[:10], str(r.code6).zfill(6))
            br = bl.get(k)
            if br is not None and (str(br.exit_date)[:10] != str(r.exit_date)[:10] or int(br.exit_hhmm) != int(r.exit_hhmm) or abs(float(br.net_ret) - float(r.net_ret)) > 1e-4):
                l2_mods.append({"ep": ep, "code6": k[1], "name": getattr(r, "name", ""), "buy_date": k[0], "old_ed": str(br.exit_date)[:10], "old_eh": int(br.exit_hhmm), "old_ret120": float(br.net_ret), "new_ed": str(r.exit_date)[:10], "new_eh": int(r.exit_hhmm), "new_ret120": float(r.net_ret)})

    # 2. Gather ALL Tier-2 trades in A2 & A3 (M2 + M3) + V3.0 top3/bot3 for raw OHLCV & 5m audit
    t2_a2 = pd.concat([a2_r2[a2_r2["is_tier2"].fillna(False)].assign(ep="M2"), a2_r3[a2_r3["is_tier2"].fillna(False)].assign(ep="M3")], ignore_index=True)
    t2_a3 = pd.concat([a3_r2[a3_r2["is_tier2"].fillna(False)].assign(ep="M2"), a3_r3[a3_r3["is_tier2"].fillna(False)].assign(ep="M3")], ignore_index=True)

    m5_pairs = {(m["code6"], m["new_ed"]) for m in l2_mods}
    for df_x in (t2_a2, t2_a3):
        for r in df_x.itertuples(index=False):
            if bool(getattr(r, "was_yielded", False)):
                m5_pairs.add((str(r.code6).zfill(6), str(r.exit_date)[:10]))
    m5_map = load_union_5m_0930_bars(m5_pairs)

    # Gather codes for raw a_daily + a_delisted_daily audit
    spot_reqs: list[dict[str, Any]] = []
    for m in l2_mods:
        spot_reqs.append({"bucket": "L2_M30_MOD", "strategy": "s_20cm_l2_inst", "ep": m["ep"], "code6": m["code6"], "name": m["name"], "buy_date": m["buy_date"], "buy_hhmm": 925, "exit_date": m["new_ed"], "exit_hhmm": m["new_eh"], "reported_ret120": m["new_ret120"], "was_yielded": False, "old_ret120": m["old_ret120"]})
    for r in t2_a3.itertuples(index=False):
        bkt = "A3_M2_Y5_DRAG" if (r.ep == "M2" and "Y5" in str(r.strategy)) else f"A3_T2_{r.ep}"
        spot_reqs.append({"bucket": bkt, "strategy": str(r.strategy), "ep": r.ep, "code6": str(r.code6).zfill(6), "name": getattr(r, "name", ""), "buy_date": str(r.buy_date)[:10], "buy_hhmm": int(getattr(r, "buy_hhmm", 925)), "exit_date": str(r.exit_date)[:10], "exit_hhmm": int(getattr(r, "exit_hhmm", 1500)), "reported_ret120": float(r.net_ret), "was_yielded": bool(getattr(r, "was_yielded", False)), "old_ret120": np.nan})
    for sname in ("Y4a", "Y5", "AbnCombo", "D1_M5b", "Duli20cm", "C1_DeepDip"):
        df_s = v3_map[sname].copy()
        df_s["r120"] = (1.0 + df_s["gross_ret"].astype(float)) * 0.988 - 1.0
        df_s = df_s.sort_values("r120", ascending=False)
        for grp_lbl, sub in [("V3_TOP3", df_s.head(3)), ("V3_BOT3", df_s.tail(3))]:
            for r in sub.itertuples(index=False):
                spot_reqs.append({"bucket": grp_lbl, "strategy": sname, "ep": "5Y", "code6": str(r.code6).zfill(6), "name": getattr(r, "name", ""), "buy_date": str(r.buy_date)[:10], "buy_hhmm": int(getattr(r, "buy_hhmm", 925)), "exit_date": str(r.exit_date)[:10], "exit_hhmm": int(getattr(r, "exit_hhmm", 1500)), "reported_ret120": float(r.r120), "was_yielded": False, "old_ret120": np.nan})

    raw_daily = load_raw_daily_ohlcv({x["code6"] for x in spot_reqs}, min_date="2021-01-01")
    spot_rows = []
    for x in spot_reqs:
        c6, bd, ed = x["code6"], x["buy_date"], x["exit_date"]
        rd = raw_daily.get(c6)
        status, zt_ok, dt_ok, raw_r120 = "MISS_RAW", False, False, np.nan
        b_op, b_zt, e_px, e_dt, gap_open_vs_5m_bps = np.nan, np.nan, np.nan, np.nan, np.nan
        m5_ret120_vwap, m5_ret120_close, m5_src = np.nan, np.nan, ""
        if rd and bd in rd["d2i"] and ed in rd["d2i"]:
            ib, ie = rd["d2i"][bd], rd["d2i"][ed]
            b_op = float(rd["open"][ib]) if x["buy_hhmm"] <= 925 else float(rd["close"][ib])
            pc_b = float(rd["pre_close"][ib])
            b_zt, _ = zt_dt_half_up_raw(pc_b, c6, bool(rd["is_st"][ib])) if np.isfinite(pc_b) else (np.nan, np.nan)
            zt_ok = (x["buy_hhmm"] > 925) or (np.isfinite(b_zt) and b_op < b_zt - 1e-4)
            e_px = float(rd["open"][ie]) if x["exit_hhmm"] <= 925 else float(rd["close"][ie])
            pc_e = float(rd["pre_close"][ie])
            _, e_dt = zt_dt_half_up_raw(pc_e, c6, bool(rd["is_st"][ie])) if np.isfinite(pc_e) else (np.nan, np.nan)
            dt_ok = (np.isfinite(e_dt) and e_px > e_dt + 1e-6) if x["exit_hhmm"] <= 925 else True
            fee_tot = 0.0150 if x["was_yielded"] else 0.0120
            raw_r120 = ((e_px / float(rd["qfq"][ie])) / (b_op / float(rd["qfq"][ib]))) * (1.0 - fee_tot) - 1.0
            diff = abs(raw_r120 - x["reported_ret120"])
            status = "PASS" if (zt_ok and dt_ok and diff <= 0.004) else f"CHECK(zt={zt_ok},dt={dt_ok},diff={diff:.4f})"
            b5 = m5_map.get((c6, ed))
            if b5:
                m5_src = b5["src"]
                gap_open_vs_5m_bps = round((b5["vwap"] / e_px - 1.0) * 10000.0, 1) if e_px > 0 else np.nan
                m5_ret120_vwap = round(((b5["vwap"] / float(rd["qfq"][ie])) / (b_op / float(rd["qfq"][ib])) * (1.0 - 0.0120) - 1.0) * 100.0, 2)
                m5_ret120_close = round(((b5["close"] / float(rd["qfq"][ie])) / (b_op / float(rd["qfq"][ib])) * (1.0 - 0.0120) - 1.0) * 100.0, 2)
        spot_rows.append({
            **x, "raw_buy_px": round(b_op, 3) if np.isfinite(b_op) else np.nan,
            "raw_buy_zt": b_zt, "zt_buyable_ok": zt_ok,
            "raw_exit_px": round(e_px, 3) if np.isfinite(e_px) else np.nan,
            "raw_exit_dt": e_dt, "dt_sellable_ok": dt_ok,
            "reported_ret120%": round(x["reported_ret120"] * 100.0, 2),
            "raw_ret120%": round(raw_r120 * 100.0, 2) if np.isfinite(raw_r120) else np.nan,
            "m5_0930_vwap_vs_open_bps": gap_open_vs_5m_bps,
            "m5_0930_vwap_ret120%": m5_ret120_vwap, "m5_0930_close_ret120%": m5_ret120_close, "m5_src": m5_src,
            "audit_status": status,
        })
    sp_df = pd.DataFrame(spot_rows)
    sp_df.to_csv(CUR / "w5a_spotcheck_raw_ohlcv.csv", index=False)
    return {"l2_mods": l2_mods, "spot_df": sp_df}


def main() -> None:
    t0 = time.time()
    manifest = json.loads((T4 / "wave3_verified_17strats_manifest.json").read_text(encoding="utf-8"))
    v3_map = {s["id"]: _norm_pq(s["parquet_path"]) for s in manifest["subacct_7"]}
    ctx = load_track1_fast_ctx()
    s5_pools = load_s5_variant_pools()

    all_codes = set(v3_map["AbnCombo"]["code6"]) | set(v3_map["Y5"]["code6"])
    for k in ("v2_plus_a", "v3_plus_a"):
        all_codes.update(s5_pools[k]["code6"].astype(str).str.zfill(6).tolist())
    stk_map = load_universal_stk_map(all_codes, min_date="2021-01-01")

    df_sum, runs_120 = run_arch_suite(ctx, s5_pools, v3_map, stk_map)
    df_sum.to_csv(CUR / "w5a_audit_summary.csv", index=False)
    extra = audit_5m_y5m2_and_raw_ohlcv(runs_120, v3_map)
    sp_df = extra["spot_df"]

    print(f"\n=== W5A AUDIT SUMMARY (done in {time.time()-t0:.1f}s) ===")
    scols = ["tag", "trunc_drift", "M2_120x", "P1a_120x", "P1b_120x", "P3_26OOS_120x", "M3_80x", "M3_120x", "M3_150x", "M3_200x", "M3_mdd120", "M3_exTop1_direct", "M3_exTop3_direct", "M3_boot200_p10"]
    print(df_sum[scols].to_string(index=False))

    print("\n=== L2_WEAK_OPEN_M30 MODIFIED TRADES + 09:30 5M BAR CHECK ===")
    l2_sp = sp_df[sp_df["bucket"] == "L2_M30_MOD"]
    print(l2_sp[["ep","buy_date","exit_date","code6","name","old_ret120","reported_ret120%","raw_ret120%","m5_0930_vwap_vs_open_bps","m5_0930_vwap_ret120%","m5_0930_close_ret120%","m5_src","audit_status"]].to_string(index=False))

    print("\n=== A3 M2 Y5_GE13T TRADES DISSECTION ===")
    y5_m2 = sp_df[sp_df["bucket"] == "A3_M2_Y5_DRAG"]
    print(y5_m2[["buy_date","exit_date","code6","name","was_yielded","raw_buy_px","raw_exit_px","reported_ret120%","raw_ret120%","m5_0930_vwap_vs_open_bps","audit_status"]].to_string(index=False))

    print("\n=== A3 M3 YIELDED TRADES 09:30 5M BAR CHECK ===")
    a3_y = sp_df[(sp_df["bucket"] == "A3_T2_M3") & (sp_df["was_yielded"])]
    print(a3_y[["strategy","buy_date","exit_date","code6","name","reported_ret120%","raw_ret120%","m5_0930_vwap_vs_open_bps","m5_0930_vwap_ret120%","m5_0930_close_ret120%","m5_src","audit_status"]].to_string(index=False))

    print("\n=== RAW OHLCV SPOTCHECK STATUS COUNTS ===")
    print(sp_df.groupby(["bucket", "audit_status"]).size().to_string())


if __name__ == "__main__":
    main()
