#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""s5_s43_integration.py — Single-slot & independent sleeve S4.3 integration (2025-01-02..2026-12-03)."""
from __future__ import annotations
import json, os, pickle, sys, time
from pathlib import Path
import numpy as np
import pandas as pd

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
OUT_DIR = SIM / "backtests_astock/rd_high_dragon_playbooks_20261209"
C_DIR = SIM / "backtests_astock/rd_s41_11strat_collision_matrix_20261204"
YF_DIR = SIM / "backtests_astock/rd_s4_20cm_yield0925_fusion_20261204"
S42_DIR = SIM / "backtests_astock/rd_s42_capital_attention_all11_20261209"
for p in (SIM / "scripts", C_DIR, YF_DIR, S42_DIR, OUT_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import _hd_common as hdc  # noqa: E402
import _yf_data_lib as ydl  # noqa: E402
import step2b_9strat_swap_sim as s2b  # noqa: E402
import step4_layer3_merged_s42_and_stress as s4  # noqa: E402
import step5_forward_mirror_daybyday_c2 as s5  # noqa: E402


def build_abn_s4_records(sub: pd.DataFrame, px_bundle: dict, cal_full: list[str], exit_mode: str, fee_rt: float) -> pd.DataFrame:
    cal_set = set(cal_full)
    px_dict, sh_map, sz_map = px_bundle["px_dict"], px_bundle["sh_map"], px_bundle["sz_map"]
    recs = []
    for r in sub.itertuples(index=False):
        bd = str(r.buy_d)[:10]
        if bd < cal_full[0] or bd > cal_full[-1]:
            continue
        dc = px_dict.get(r.code6)
        if dc is None or bd not in dc["d2i"]:
            continue
        b0 = dc["d2i"][bd]
        ex = hdc.sim_causal_exit(dc, b0, exit_mode, fee_rt=fee_rt, sh_map=sh_map, sz_map=sz_map, cal_set=cal_set)
        if not ex["ok"]:
            continue
        recs.append({
            "buy_date": bd, "buy_hhmm": 925, "exit_date": str(ex["exit_date"])[:10],
            "exit_hhmm": int(ex["exit_hhmm"]), "code6": str(r.code6).zfill(6), "name": str(r.name),
            "strategy": "abn12", "tier": "s_abn12", "score": float(r.t1_amt_yi),
            "net_ret": float(ex["net_ret"]), "is_untrig": False,
            "mtm_pairs_json": json.dumps(ex["mtm"]), "prio": 99.0,
            "t0_date": str(r.t1_date)[:10], "legs_json": None, "tie_amt_bps": float(r.t1_amt_yi),
            "exit_reason": exit_mode, "dt_deferred": False, "open_pct": float(r.open_ret * 100.0),
            "is_open_mtm": False, "leg_details": None, "sid": "s_abn12",
            "leg": "s_abn12", "v11_branch": exit_mode, "is_b2_multiday": False, "d1_is_zt": bool(r.is_zt),
        })
    return pd.DataFrame(recs)


def summarize_2y(r30: dict, r80: dict, tag: str, extra: dict | None = None) -> dict:
    s25 = s4.summarize_sim(r30, r80, "2025-01-02", "2025-12-31")
    s26 = s4.summarize_sim(r30, r80, "2026-01-01", "2026-12-03")
    sf = s4.summarize_sim(r30, r80, "2025-01-02", "2026-12-03")
    cal80 = round(((float(sf["x80"]) ** (1.0 / max(len(r80["dr"]) / 242.0, 0.25))) - 1.0) * 100.0 / max(abs(float(np.min(np.cumprod(1.0 + r80["dr"]) / np.maximum.accumulate(np.concatenate([[1.0], np.cumprod(1.0 + r80["dr"])]))[1:] - 1.0) * 100.0)), 1.0), 2)
    mdd80 = round(float(np.min(np.cumprod(1.0 + r80["dr"]) / np.maximum.accumulate(np.concatenate([[1.0], np.cumprod(1.0 + r80["dr"])]))[1:] - 1.0) * 100.0), 2)
    t80 = r80["tdf"]
    abn_n = int((t80["sid"] == "s_abn12").sum()) if not t80.empty else 0
    row = {
        "tag": tag, "abn_n": abn_n,
        "25_n": s25["n"], "25_x30": s25["x30"], "25_x80": s25["x80"], "25_mdd": s25["mdd"],
        "26_n": s26["n"], "26_x30": s26["x30"], "26_x80": s26["x80"], "26_ex3": s26["ex3"], "26_mdd": s26["mdd"], "26_wr": s26["wr"],
        "2Y_n": sf["n"], "2Y_x30": sf["x30"], "2Y_x80": sf["x80"], "2Y_ex3": sf["ex3"],
        "2Y_mdd30": sf["mdd"], "2Y_mdd80": mdd80, "2Y_cal30": sf["cal"], "2Y_cal80": cal80,
    }
    if extra:
        row.update(extra)
    return row


def eval_curve_dict(dr30: np.ndarray, dr80: np.ndarray, cal: np.ndarray, c300: np.ndarray, lo: str, hi: str) -> dict:
    m = (cal >= lo) & (cal <= hi)
    d30, d80 = dr30[m], dr80[m]
    n30, n80 = np.cumprod(1.0 + d30), np.cumprod(1.0 + d80)
    pk80 = np.maximum.accumulate(np.concatenate([[1.0], n80]))[1:]
    mdd80 = float(np.min(n80 / pk80 - 1.0) * 100.0) if len(n80) else 0.0
    yrs = max(len(d80) / 242.0, 0.25)
    cal80 = ((float(n80[-1]) ** (1.0 / yrs) - 1.0) * 100.0) / max(abs(mdd80), 1.0) if len(n80) else 0.0
    return {"x30": round(float(n30[-1]), 2), "x80": round(float(n80[-1]), 2), "mdd80": round(mdd80, 2), "cal80": round(cal80, 2)}


def main() -> None:
    t0 = time.time()
    assets = ydl.load_all_assets()
    bundle = pickle.load(open(C_DIR / "_cache/s41_11strat_datasets.pkl", "rb"))
    cal_full = [str(d)[:10] for d in assets["cal_full"]]
    prev_m = {cal_full[i]: cal_full[i - 1] for i in range(1, len(cal_full))}

    df30_b = s5.apply_live_c2(s5.attach_live_helper_daybyday(bundle["df30_9"], prev_m), 8.0)
    df80_b = s5.apply_live_c2(s5.attach_live_helper_daybyday(bundle["df80_9"], prev_m), 8.0)
    rank_base = s2b.make_custom_rank_key(s4.S42_PRIO, "s4_default", None)
    r0_30, r0_80 = s2b.run_9strat_slot_sim(assets, df30_b, df80_b, rank_base, lo_dt="2025-01-02", hi_dt="2026-12-03")
    base_keys = {(r.buy_date, r.sid, r.code6): (r.name, round(r.net_ret * 100, 2)) for r in r0_80["tdf"].itertuples(index=False)}

    # Base hold mask per date (days where S4.3 holds at 09:25 entry window, i.e., day_mult != 1.0 or between buy..exit)
    cal_arr = r0_80["cal"]
    busy_dates = set()
    for r in r0_80["tdf"].itertuples(index=False):
        bd, ed = str(r.buy_date)[:10], str(r.exit_date)[:10]
        for dt in cal_full:
            if bd <= dt < ed or (dt == ed and int(r.exit_hhmm) > 925):
                busy_dates.add(dt)

    abn_all = pd.read_parquet(hdc.CACHE_DIR / "p1_abn12_trades_full.parquet")
    px_bundle = pickle.load(open(hdc.CACHE_DIR / "hd_px_dict.pkl", "rb"))

    variants = [
        ("V0_PreSel_D2def", abn_all, "d2_defer"),
        ("V1_PreSel_PureRisk_ZT93", abn_all[abn_all["t1_reg_letter_10d"] == 0], "zt_ride_93"),
        ("V2_Sel_S2(0to12_ds1to2_Op3)_ZT93", abn_all[(abn_all["t1_min_abn_space"] > 0) & abn_all["t1_days_since_last_zt"].between(1, 2) & abn_all["open_ret"].between(-0.03, 0.03)], "zt_ride_93"),
        ("V3_Sel_S3(0to12_RT35_Op3)_ZT93", abn_all[(abn_all["t1_min_abn_space"] > 0) & (abn_all["t1_real_turn_pct"] > 35.0) & abn_all["open_ret"].between(-0.03, 0.03)], "zt_ride_93"),
        ("V4_Sel_S4(0to12_ds1to2_RT35_Op3)_ZT93", abn_all[(abn_all["t1_min_abn_space"] > 0) & abn_all["t1_days_since_last_zt"].between(1, 2) & (abn_all["t1_real_turn_pct"] > 35.0) & abn_all["open_ret"].between(-0.03, 0.03)], "zt_ride_93"),
    ]

    summary_rows = [summarize_2y(r0_30, r0_80, "BASE_S43_LIVE")]
    diff_rows = []
    sleeve_rows = []
    for vtag, vdf, emode in variants:
        a30 = build_abn_s4_records(vdf, px_bundle, cal_full, emode, 0.0030)
        a80 = build_abn_s4_records(vdf, px_bundle, cal_full, emode, 0.0080)
        d30_m = pd.concat([df30_b, a30], ignore_index=True)
        d80_m = pd.concat([df80_b, a80], ignore_index=True)

        # Solo Abn12 run & Idle-Only Abn12 run
        rk_solo = s2b.make_custom_rank_key({"s_abn12": 1.0}, "s4_default", None)
        rs30, rs80 = s2b.run_9strat_slot_sim(assets, a30, a80, rk_solo, lo_dt="2025-01-02", hi_dt="2026-12-03")
        a30_idle = a30[~a30["buy_date"].isin(busy_dates)].copy()
        a80_idle = a80[~a80["buy_date"].isin(busy_dates)].copy()
        ri30, ri80 = s2b.run_9strat_slot_sim(assets, a30_idle, a80_idle, rk_solo, lo_dt="2025-01-02", hi_dt="2026-12-03")

        # Independent sleeves (zero S4.3 blocking): 100% S4.3 + 20% Idle/Solo OR 80% S4.3 + 20% Solo
        for sl_nm, w_s4, w_ab, r_ab30, r_ab80 in [
            ("Sleeve_80S43_20Solo", 0.80, 0.20, rs30, rs80),
            ("Sleeve_100S43_p20Idle", 1.00, 0.20, ri30, ri80),
            ("Sleeve_100S43_p30Idle", 1.00, 0.30, ri30, ri80),
            ("Solo_Abn12_Only", 0.00, 1.00, rs30, rs80),
        ]:
            dr30_c = w_s4 * r0_30["dr"] + w_ab * r_ab30["dr"]
            dr80_c = w_s4 * r0_80["dr"] + w_ab * r_ab80["dr"]
            c25 = eval_curve_dict(dr30_c, dr80_c, cal_arr, r0_80["c300"], "2025-01-02", "2025-12-31")
            c26 = eval_curve_dict(dr30_c, dr80_c, cal_arr, r0_80["c300"], "2026-01-01", "2026-12-03")
            c2y = eval_curve_dict(dr30_c, dr80_c, cal_arr, r0_80["c300"], "2025-01-02", "2026-12-03")
            sleeve_rows.append({"variant": vtag, "mode": sl_nm, "n_ab": len(r_ab80["tdf"]),
                                "25_x80": c25["x80"], "26_x80": c26["x80"], "2Y_x80": c2y["x80"], "2Y_mdd80": c2y["mdd80"], "2Y_cal80": c2y["cal80"]})

        for p_nm, p_val in [("P14_IdleFill", 14.0), ("P2.5_Compete", 2.5)]:
            pmap = dict(s4.S42_PRIO)
            pmap["s_abn12"] = p_val
            rk_m = s2b.make_custom_rank_key(pmap, "s4_default", None)
            r30, r80 = s2b.run_9strat_slot_sim(assets, d30_m, d80_m, rk_m, lo_dt="2025-01-02", hi_dt="2026-12-03")
            ck = {(r.buy_date, r.sid, r.code6): (r.name, round(r.net_ret * 100, 2)) for r in r80["tdf"].itertuples(index=False)}
            dropped = sorted(set(base_keys) - set(ck))
            added = sorted(set(ck) - set(base_keys))
            s4_blk_n = sum(1 for k in dropped)
            s4_blk_avg = round(float(np.mean([base_keys[k][1] for k in dropped])), 2) if dropped else 0.0
            summary_rows.append(summarize_2y(r30, r80, f"{vtag}__{p_nm}", {"blocked_s43_n": s4_blk_n, "blocked_s43_avg%": s4_blk_avg}))
            for k in dropped:
                diff_rows.append({"tag": f"{vtag}__{p_nm}", "act": "DROP_S43", "dt": k[0], "sid": k[1], "c6": k[2], "name": base_keys[k][0], "ret80%": base_keys[k][1]})
            for k in added:
                diff_rows.append({"tag": f"{vtag}__{p_nm}", "act": "ADD", "dt": k[0], "sid": k[1], "c6": k[2], "name": ck[k][0], "ret80%": ck[k][1]})

    pd.DataFrame(summary_rows).to_csv(OUT_DIR / "p1_s43_single_slot_results.csv", index=False)
    pd.DataFrame(sleeve_rows).to_csv(OUT_DIR / "p1_s43_sleeve_results.csv", index=False)
    pd.DataFrame(diff_rows).to_csv(OUT_DIR / "p1_s43_trade_diffs.csv", index=False)
    print(f"S4.3 integration completed in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
