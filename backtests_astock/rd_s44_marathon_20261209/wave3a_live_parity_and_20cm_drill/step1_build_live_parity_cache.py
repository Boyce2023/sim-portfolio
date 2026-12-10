#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step1_build_live_parity_cache.py — Generate exact 2025-2026 20cm datasets mirroring fast_20cm_ranglu_today.py."""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

import json
import pickle
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

CUR = Path(__file__).resolve().parent
MAR = CUR.parent
SIM = MAR.parent.parent
W2B_DIR = MAR / "wave2b_20cm_ablation_merge"
W1C_DIR = MAR / "wave1c_abn_and_s4_refine"
W1B_DIR = MAR / "wave1b_kol_regime_structure"
W1A_DIR = MAR / "wave1a_kol_auction_micro"
W2_DIR = SIM / "backtests_astock/rd_s4_zsxq_merged_wave2_20261204"
U31_DIR = SIM / "backtests_astock/rd_20cm_unified_3in1_amp_20261204"
YF_DIR = SIM / "backtests_astock/rd_s4_20cm_yield0925_fusion_20261204"
S42_DIR = SIM / "backtests_astock/rd_s42_capital_attention_all11_20261209"
C_DIR = SIM / "backtests_astock/rd_s41_11strat_collision_matrix_20261204"
ICE_DIR = SIM / "backtests_astock/rd_ice3_oldstrat_upgrade_20261209"
PB20_DIR = SIM / "backtests_astock/rd_20cm_sector_playbooks_20261204"

for _p in (CUR, W2B_DIR, W1C_DIR, W1B_DIR, W2_DIR, U31_DIR, YF_DIR, S42_DIR, C_DIR, ICE_DIR, PB20_DIR, SIM / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import _w3a_live_mirror as lm  # noqa: E402
import _wave1c_lib as wlib  # noqa: E402
import _ice_lib as il  # noqa: E402
import _yf_data_lib as ydl  # noqa: E402
import _sim_eval_lib as sel  # noqa: E402
import h6_mainline_height_and_guba_surge as h6m  # noqa: E402
from step2_s4_wave2_backtest import compute_a2_continuous_adj  # noqa: E402

f20 = lm.f20
SD_L1 = float(f20.PARAMS_L1_LOWOPEN["sd_l1_dev"])
SD_L2 = float(f20.PARAMS_L2_INST["sd_l2_dev"])


def _compute_l1_a2_lookup(stores: dict[str, Any], bds: list[str], prev_m: dict[str, str]) -> dict[tuple[str, str], float]:
    """Compute exact L1 A2_ALL score_uni delta (+a2_adj/SD_L1*10) for all 20cm candidates in 2025-2026."""
    w2d = pickle.load(open(W2_DIR / "_cache/w2_prepared_data.pkl", "rb"))
    tbl, ev_df = w2d["tables"], w2d["ev_df"]
    cand20 = w2d["cand_20cm"]
    cand20 = cand20[(cand20["dt"] >= "2025-02-13") & (cand20["dt"] <= "2026-12-03")].copy()
    sub = cand20[["dt", "c6", "prev_ret", "kpl_ind_money_confirm_5d", "kpl_spiral_break_flag"]].copy()
    sub = sub.merge(tbl["stk_plate"][["dt", "c6", "sw2"]].drop_duplicates(["dt", "c6"]), on=["dt", "c6"], how="left")
    ev_cols = [c for c in ev_df.columns if c.startswith("ev_")]
    sub = sub.merge(ev_df, on=["dt", "c6"], how="left")
    for c in ev_cols:
        sub[c] = sub[c].fillna(0.0).astype(np.float32)
    sub = sub.merge(tbl["a2_macro"], on="dt", how="left")
    sub = sub.merge(tbl["a2_sw2_state"], on=["dt", "sw2"], how="left")
    # Also ensure kpl_ind_money_confirm_5d / spiral_break_flag align with W1_IND_PQ if missing
    a2_raw = compute_a2_continuous_adj(sub)
    a2_uni = a2_raw / SD_L1 * 10.0
    return {(str(dt)[:10], str(c6).zfill(6)): float(v) for dt, c6, v in zip(sub["dt"], sub["c6"], a2_uni)}


def _collect_mode_candidates(stores: dict[str, Any], bds: list[str], prev_m: dict[str, str], mode: str, a2_lu: dict[tuple[str, str], float]) -> pd.DataFrame:
    """Run exact fast_20cm_ranglu_today scoring over all 441 days for a mode, keeping all gates_ok rows."""
    rows: list[dict[str, Any]] = []
    tier_map = {"s_20cm_l4_v11": "L4_V11_DeepOpen", "s_20cm_l2_inst": "L2_Inst", "s_20cm_l1_lowopen": "L1_LowOpen"}
    for bd in bds:
        sd = prev_m[bd]
        ctx = lm.build_ctx_for_day(stores, sd, bd, mode=mode)
        l4, l2, l1 = f20.score_l4_v11(ctx), f20.score_l2_inst(ctx), f20.score_l1_lowopen(ctx)
        # Note live selector takes leg_cands[0] per leg; also flag leg_rank_in_passed for parity checks
        for sid, lg in [("s_20cm_l4_v11", l4), ("s_20cm_l2_inst", l2), ("s_20cm_l1_lowopen", l1)]:
            passed_rank = 0
            for c in lg["candidates"]:
                if not c["gates_ok"]:
                    continue
                if c["passed"]:
                    passed_rank += 1
                    prk = passed_rank
                else:
                    prk = 999
                c6 = str(c["code"]).zfill(6)
                op = float(c["open_ret"])
                rows.append({
                    "buy_date": bd, "sig_date": sd, "code6": c6, "name": str(c["name"]),
                    "sid": sid, "strategy": sid.replace("s_", ""), "tier": tier_map[sid], "leg": tier_map[sid],
                    "score": float(c["score_uni"]), "passed": bool(c["passed"]), "leg_passed_rank": prk,
                    "tie_amt_bps": float(c["tie_amt_bps"]), "open_pct": round(op * 100.0, 4), "open_ret": op,
                    "plate": str(c["plate"]),
                    "b1_250": int(c.get("b1_250", 0)), "b1_pen": float(c.get("b1_penalty", 0.0)),
                    "l2_quad1_bonus": float(c.get("l2_quad1_bonus", 0.0)), "l2_nolead_pen": float(c.get("l2_nolead_pen", 0.0)),
                    "l2_tiebreak_bonus": float(c.get("l2_tiebreak_bonus", 0.0)), "c2_yield_pen": float(c.get("c2_yield_pen", 0.0)),
                    "l2_c2_yield_elig": bool(float(c.get("hn_chg_pct", 0.0)) >= 10.0 or int(c.get("brok_orgs90", 0)) >= 2) if sid == "s_20cm_l2_inst" else False,
                    "us_bear_sev": float(c.get("score_l2", 0.0)) if False else (
                        float(f20._pwl(ctx["us_state"]["smh_vs_ma20"], [-0.09, -0.025, 0.0], [1.0, 0.5, 0.0])
                              * f20._pwl(ctx["us_state"]["smh_dd20"], [-0.15, -0.06, -0.02], [1.0, 0.5, 0.0])
                              * (1.0 if ctx["us_state"]["qqq_vs_ma20"] < 0.005 else 0.5))
                    ),
                    "l1_a2_delta": float(a2_lu.get((bd, c6), 0.0)) if sid == "s_20cm_l1_lowopen" else 0.0,
                })
    return pd.DataFrame(rows)


def _attach_exits_and_features(df_all: pd.DataFrame, assets: dict[str, Any], dm: pd.DataFrame, abn_df: pd.DataFrame, h6_df: pd.DataFrame, dt5: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Attach exact 30bps & 80bps exits, MTM pairs, ABN, H6a sw2_max_stk, and t1_wave2_dt."""
    d20, mr, si = assets["d20"], assets["mkt_risk_full"], assets["stk_inst_full"]
    recs30, recs80 = [], []
    # Cache exits by (bd, c6, exit_mode) so we never recompute duplicates across modes
    ex_cache: dict[tuple[str, str, str, float], dict[str, Any]] = {}
    for r in df_all.itertuples(index=False):
        bd, c6, sid, op = str(r.buy_date), str(r.code6), str(r.sid), float(r.open_ret)
        dc = d20.get(c6)
        if dc is None or bd not in dc["d2i"]:
            continue
        b0 = dc["d2i"][bd]
        emode = "v11" if (sid == "s_20cm_l4_v11" or (sid == "s_20cm_l1_lowopen" and -0.10 <= op <= -0.03)) else "simp2"
        base_d = r._asdict()
        base_d["buy_hhmm"] = 925
        base_d["is_untrig"] = False
        base_d["d1_is_zt"] = bool(dc["is_zt"][b0])
        for fee, out_l in [(0.0030, recs30), (0.0080, recs80)]:
            ck = (bd, c6, emode, fee)
            if ck not in ex_cache:
                if emode == "v11":
                    ex_cache[ck] = ydl.sim_v11_4branch_exact(dc, bd, mr, si, c6, fee=fee)
                else:
                    ex_cache[ck] = sel.sim_20cm_exit(dc, bd, mode="simple2", fee=fee, entry_type="open")
                    ex_cache[ck]["branch"] = "Simple2"; ex_cache[ck]["is_b2"] = False
            ex = ex_cache[ck]
            if not np.isfinite(ex["net_ret"]):
                continue
            out_l.append({
                **base_d, "exit_date": str(ex["exit_date"])[:10], "exit_hhmm": int(ex["exit_hhmm"]),
                "net_ret": float(ex["net_ret"]), "mtm_pairs_json": json.dumps(ex["mtm"]),
                "v11_branch": ex["branch"], "is_b2_multiday": bool(ex["is_b2"]),
            })
    d30, d80 = pd.DataFrame(recs30), pd.DataFrame(recs80)
    # Merge ABN, H6a, ice, wave2_dt
    abn_m = abn_df.rename(columns={"sig_date": "_sd", "code6": "_c6"}).drop_duplicates(["_sd", "_c6"])
    h6_m = h6_df.rename(columns={"sig_date": "_sd", "code6": "_c6"}).drop_duplicates(["_sd", "_c6"])[["_sd", "_c6", "sw2", "sw2_max_r20", "sw2_max_stk", "sw2_peer_stk", "sec_max_stk"]]
    dm_m = dm[["date", "mkt_ice_3d_max"]].rename(columns={"date": "_sd"}).drop_duplicates("_sd")
    dt_m = dt5[["date", "t1_wave2_dt"]].rename(columns={"date": "_sd"}).drop_duplicates("_sd")
    out_pair = []
    for d in (d30, d80):
        d["_sd"] = d["sig_date"].astype(str).str[:10]; d["_c6"] = d["code6"].astype(str).str.zfill(6)
        d = d.merge(abn_m, on=["_sd", "_c6"], how="left").merge(h6_m, on=["_sd", "_c6"], how="left").merge(dm_m, on="_sd", how="left").merge(dt_m, on="_sd", how="left")
        d = d.drop(columns=["_sd", "_c6"])
        out_pair.append(d)
    return out_pair[0], out_pair[1]


def main() -> None:
    t0 = time.time()
    print("[Wave3A Step1] Loading stores & Wave 2B pack...", flush=True)
    stores = lm.load_live_stores()
    lm.load_live_stores_extra(stores)
    lm.precompute_daily_seesaw(stores)
    assets = ydl.load_all_assets()
    dm = il.build_or_load_ice_table()
    dt5 = pd.read_csv(W1A_DIR / "h2a_daily_dt_regime_5y.csv")
    w2b_pack = pickle.load(open(W2B_DIR / "_cache_w2b.pkl", "rb"))

    all_dts = stores["all_dts"]
    prev_m = {all_dts[i]: all_dts[i - 1] for i in range(1, len(all_dts))}
    bds = [d for d in all_dts if "2025-02-13" <= d <= "2026-12-03"]
    a2_lu = _compute_l1_a2_lookup(stores, bds, prev_m)

    raw_by_mode = {}
    all_pairs = set()
    for mode in ("on_disk", "kpl_fixed", "kpl_zsxq_fixed"):
        df_m = _collect_mode_candidates(stores, bds, prev_m, mode, a2_lu)
        raw_by_mode[mode] = df_m
        all_pairs.update(zip(df_m["sig_date"], df_m["code6"]))
        n_p = df_m[df_m["passed"]].groupby("sid").size().to_dict()
        print(f"  [{mode}] gates_ok={len(df_m)}, passed_by_sid={n_p}", flush=True)

    # Incremental ABN & H6a enrichment for any pairs missing from w2b_pack
    old_abn = w2b_pack["abn_df"]
    old_h6 = w2b_pack["h6_df"]
    have_abn = set(zip(old_abn["sig_date"].astype(str).str[:10], old_abn["code6"].astype(str).str.zfill(6)))
    have_h6 = set(zip(old_h6["sig_date"].astype(str).str[:10], old_h6["code6"].astype(str).str.zfill(6)))
    miss_abn = sorted(all_pairs - have_abn)
    miss_h6 = sorted(all_pairs - have_h6)
    print(f"  Enriching miss_abn={len(miss_abn)}, miss_h6={len(miss_h6)}...", flush=True)
    abn_full = pd.concat([old_abn, wlib.compute_pit_abn_for_pairs(miss_abn)], ignore_index=True) if miss_abn else old_abn
    if miss_h6:
        h6_new = h6m.attach_h6a_sector_height(pd.DataFrame(miss_h6, columns=["sig_date", "code6"]), w2b_pack["all_dts"])
        h6_full = pd.concat([old_h6, h6_new], ignore_index=True)
    else:
        h6_full = old_h6

    out_modes = {}
    for mode, df_m in raw_by_mode.items():
        d30, d80 = _attach_exits_and_features(df_m, assets, dm, abn_full, h6_full, dt5)
        out_modes[mode] = {"d30": d30, "d80": d80}

    out_pkl = CUR / "_cache_w3a_live_parity.pkl"
    with open(out_pkl, "wb") as f:
        pickle.dump({"modes": out_modes, "abn_full": abn_full, "h6_full": h6_full}, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"[Wave3A Step1 DONE in {time.time() - t0:.1f}s] Saved {out_pkl.name}", flush=True)


if __name__ == "__main__":
    main()
