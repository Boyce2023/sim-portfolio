#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step3b_r10_audit_and_summary.py — Gate 4 Raw Parquet + 2024-12-31 Truncation Audit & Summary."""
from __future__ import annotations

import gc
import gzip
import json
import pickle
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.dataset as ds

from w7c_common import (
    CACHE_DIR, IS_LO, SIM_DIR, VLT_HI, VLT_LO, W7C_DIR,
    annotate_policy_flags, build_policy_amp_context, compute_6bin_mono, gcol, pwl, rss_mb,
)
from w7c_engine import build_ent_queue_from_df, extend_hub_for_tickers_lean, run_w7c_sim
from step1_factor_atlas_200plus import _compute_fwd_ao_ret
from step3a_r10_unbox import build_cand_queue, build_p1_queue, load_full_lean
import w3b_engine as eng
import w5_r8_r9_synthesis_and_lock as r89
import wave2b_engine as w2be
import wave2b_coev_harness as harn
import run_s2_wave2b_10rounds as rs2
import run_s4_wave2b_10rounds as rs4
import wave3_unified_engine as w3e

assert "yfinance" not in sys.modules, "D12 VIOLATION"


def audit_raw_trades(tr_map: dict[str, pd.DataFrame]) -> dict[str, Any]:
    data_dir = SIM_DIR / "data"
    a_px = data_dir / "cn_hk_price_db/a_daily.parquet"
    a_dl = data_dir / "cn_hk_price_db/a_delisted_daily.parquet"
    t1_pq = data_dir / "feature_store/stock_flow_chip_pit.parquet"

    need_tk, need_c6, need_dt = set(), set(), set()
    for df_t in tr_map.values():
        df_t["code"] = df_t["code"].astype(str).str.zfill(6)
        need_tk.update(df_t["ticker"].astype(str))
        need_c6.update(df_t["code"].astype(str))
        need_dt.update(df_t["signal_date"].astype(str))
        need_dt.update(df_t["entry_date"].astype(str))
        need_dt.update(df_t["exit_date"].astype(str))

    cols = ["date", "ticker", "open", "high", "low", "close", "adj_close", "volume"]
    parts = [ds.dataset(a_px).scanner(columns=cols, filter=ds.field("ticker").isin(sorted(need_tk)) & (ds.field("date") <= pd.Timestamp("2026-12-02"))).to_table().to_pandas()]
    parts[0]["dl"] = 0
    if a_dl.exists():
        dl = ds.dataset(a_dl).scanner(columns=cols, filter=ds.field("ticker").isin(sorted(need_tk)) & (ds.field("date") <= pd.Timestamp("2026-12-02"))).to_table().to_pandas()
        if not dl.empty:
            dl["dl"] = 1
            parts.append(dl)
    raw = pd.concat(parts, ignore_index=True)
    raw["dt"] = pd.to_datetime(raw["date"]).dt.strftime("%Y-%m-%d")
    raw = raw.sort_values(["ticker", "dt", "dl"], kind="mergesort").drop_duplicates(["ticker", "dt"], keep="first").reset_index(drop=True)
    raw["adj_u"] = np.where(raw["adj_close"].notna() & (raw["adj_close"] > 0), raw["adj_close"], raw["close"])
    raw["adj_open"] = raw["open"] * (raw["adj_u"] / raw["close"])
    raw = raw.sort_values(["ticker", "dt"]).reset_index(drop=True)
    raw["prev_adj_close"] = raw.groupby("ticker")["adj_u"].shift(1)
    px_map = {
        (str(r.ticker), str(r.dt)): {
            "high": float(r.high), "low": float(r.low), "adj_open": float(r.adj_open),
            "adj_close": float(r.adj_u), "prev_ac": float(r.prev_adj_close) if pd.notna(r.prev_adj_close) else np.nan,
            "volume": float(r.volume) if pd.notna(r.volume) else 0.0,
        } for r in raw.itertuples(index=False)
    }
    del raw, parts; gc.collect()

    t1 = ds.dataset(t1_pq).scanner(columns=["date", "code6", "is_st", "is_yizi"], filter=ds.field("code6").isin(sorted(need_c6)) & ds.field("date").isin(sorted(need_dt))).to_table().to_pandas()
    t1_map = {(str(r.code6).zfill(6), str(r.date)[:10]): {"st": bool(r.is_st), "yz": bool(r.is_yizi)} for r in t1.itertuples(index=False)}
    del t1; gc.collect()

    c_buy, c_sell = w3e.calc_fee_rates(30.0, fee_mode="fusion")
    out = {}
    for nm, df_t in tr_map.items():
        max_px, max_ret = 0.0, 0.0
        viol = {"st": 0, "susp": 0, "yizi_buy": 0, "dt_sell": 0, "same_day": 0}
        prev_ex = ""
        for r in df_t.itertuples(index=False):
            tk, c6, sd, ed, xd = str(r.ticker), str(r.code).zfill(6), str(r.signal_date), str(r.entry_date), str(r.exit_date)
            if prev_ex and ed <= prev_ex: viol["same_day"] += 1
            prev_ex = xd
            pe, px = px_map.get((tk, ed)), px_map.get((tk, xd))
            if pe is None or px is None or pe["volume"] <= 0 or px["volume"] <= 0:
                viol["susp"] += 1; continue
            rin = pe["adj_open"]
            rex = px["adj_close"] if str(r.exit_reason) == "HOLDING_OPEN_EOD" else px["adj_open"]
            rret = (rex * (1.0 - c_sell)) / (rin * (1.0 + c_buy)) - 1.0
            max_px = max(max_px, abs(rin - float(r.entry_adj_px)) / max(rin, 1e-9), abs(rex - float(r.exit_adj_px)) / max(rex, 1e-9))
            max_ret = max(max_ret, abs(rret - float(r.ret)))
            ts, te = t1_map.get((c6, sd)), t1_map.get((c6, ed))
            if (ts and ts["st"]) or (te and te["st"]): viol["st"] += 1
            if te and te["yz"]: viol["yizi_buy"] += 1
            lim = 0.20 if c6.startswith(("30", "688", "689")) else 0.10
            if str(r.exit_reason) != "HOLDING_OPEN_EOD" and np.isfinite(px["prev_ac"]) and px["prev_ac"] > 0:
                if abs(px["high"] - px["low"]) <= 1e-4 and (px["adj_open"] / px["prev_ac"] - 1.0) <= -(lim - 0.005):
                    viol["dt_sell"] += 1
        out[nm] = {"n": int(len(df_t)), "max_rel_px_err": max_px, "max_ret_err": max_ret, **viol}
        assert max_px < 1e-6 and max_ret < 1e-6 and sum(viol.values()) == 0, f"Raw audit failed {nm}: {out[nm]}"
    return out


def load_trunc_lean():
    hub, siphon = eng.load_w3b_hub_and_siphon("2024-12-31")
    with gzip.open(CACHE_DIR / "w7c_trunc_slim_t2.pkl.gz", "rb") as f:
        slim_ctx = pickle.load(f)
    dfs = {f: pd.read_parquet(CACHE_DIR / f"w7c_trunc_{f.lower()}.parquet") for f in ("S1", "S2", "S3", "S4")}
    dfs["S1"] = w2be.recompute_s1_buyable_post_1127(dfs["S1"], hub)
    w6b = pd.read_parquet(CACHE_DIR / "w7c_trunc_w6b.parquet", columns=["sig_date","t1_date","t2_date","code6","ticker","name","t1_eod_ok","t1_buyable_open","t2_buyable_open","sc_w6b_B","pit_sub_mask","pit_sw2"])
    w6b = w6b[w6b["sc_w6b_B"] >= 60.0].reset_index(drop=True)
    cm20 = pd.read_parquet(CACHE_DIR / "w7c_trunc_cm20.parquet", columns=["sig_date","code6","ticker","t1_buyable_open","t1o_gap_pct","pit_name","sc_inst_t1o","sc_w4b_cm20_h4_c5","tie_thermo","_gate","mr_any_q1","mr_any_q2","mr_any_brk","mr_max_b08_2d","pit_sub_mask","pit_sw2"])
    cm20 = cm20[cm20["sc_inst_t1o"] >= 82.0].reset_index(drop=True)
    erbo = pd.read_parquet(CACHE_DIR / "w7c_trunc_erbo.parquet", columns=["sig_date","code6","ticker","t1_buyable_open","t1o_gap_pct","pit_name","sc_w4b_erbo_base","sc_inst_t1o","tie_thermo","_gate","mr_any_q1","mr_any_q2","mr_any_brk","sfc_dist_ma20","pit_sub_mask","pit_sw2"])
    erbo = erbo[erbo["sc_w4b_erbo_base"] >= 84.0].reset_index(drop=True)
    hub = extend_hub_for_tickers_lean(hub, sorted(set(w6b["ticker"].astype(str))))
    tags = eng.load_mapped_tags(hub, dfs)
    d2i = hub["d2i"]
    pol_ctx = build_policy_amp_context(dfs["S1"], hub["dates"], d2i, thr_pol=120.0, win_days=10)
    for f in ("S1", "S2", "S3", "S4"): dfs[f] = annotate_policy_flags(dfs[f], pol_ctx, d2i, "date", "pit_sw2")
    w6b = annotate_policy_flags(w6b, pol_ctx, d2i, "sig_date", "pit_sw2")
    cm20 = annotate_policy_flags(cm20, pol_ctx, d2i, "sig_date", "pit_sw2")
    erbo = annotate_policy_flags(erbo, pol_ctx, d2i, "sig_date", "pit_sw2")
    s2_t, s4_t = rs2.build_stage_candidates()["R9_Thm_B_Lock"]["terms"], rs4.build_stage_candidates()["R9_Thm_B_Lock"]["terms"]
    dfs["S1"]["sc_orig"] = gcol(dfs["S1"], "sc_C_sector_leader", np.nan)
    dfs["S2"]["sc_orig_raw"] = gcol(dfs["S2"], "sc_orig", np.nan)
    dfs["S2"]["sc_2b"] = harn.score_from_terms(dfs["S2"], "sc_orig_raw", s2_t, 1.0)
    dfs["S3"]["sc_orig"] = gcol(dfs["S3"], "score", np.nan)
    dfs["S4"]["sc_orig_raw"] = gcol(dfs["S4"], "orig_sc", np.nan)
    dfs["S4"]["sc_2b"] = harn.score_from_terms(dfs["S4"], "sc_orig_raw", s4_t, 1.0)
    is20_s2 = dfs["S2"]["ticker"].astype(str).str.startswith(("300", "301", "688", "689")).to_numpy(float)
    lhasa10 = pwl(gcol(dfs["S2"], "d3_lhasa_max_10d", 0.0), [0.10, 0.22, 0.35], [0.0, -0.5, -1.3])
    dfs["S2"]["sc_l20"] = dfs["S2"]["sc_2b"] + np.where(is20_s2 > 0.5, lhasa10, 0.3 * lhasa10)
    gc.collect()
    return hub, siphon, slim_ctx, tags, dfs, w6b, cm20, erbo, s2_t, s4_t


def main() -> None:
    t0 = time.time()
    r9 = json.loads((CACHE_DIR / "r9_frozen_architectures.json").read_text(encoding="utf-8"))
    unbox = json.loads((CACHE_DIR / "_tmp_r10_unbox.json").read_text(encoding="utf-8"))
    best_name = unbox["best_candidate"]["name"]
    p1_def = next(d for d in r9["roster"] if d["name"] == "P1_V34_Base")
    best_def = next(d for d in r9["roster"] if d["name"] == best_name)
    specs = r89.get_wave5_term_specs()

    # Gate 4a: Raw Parquet Audit
    best_e1_name = "ArchE1_PolAmp_FB78_H3Fl5"
    best_e1_def = next(d for d in r9["roster"] if d["name"] == best_e1_name)

    # Full-horizon reference + VAULT OOS 6-bin Monotonicity (before loading trunc)
    hub, siphon, slim, tags, dfs, w6b, cm20, erbo, s2_t, s4_t = load_full_lean()
    q_p1 = build_p1_queue(dfs, hub, s2_t, s4_t, 1.0, VLT_HI)
    q_b = build_cand_queue(dfs, w6b, cm20, erbo, hub, tags, specs, best_def["qk"], 1.0, VLT_HI)
    q_e1 = build_cand_queue(dfs, w6b, cm20, erbo, hub, tags, specs, best_e1_def["qk"], 1.0, VLT_HI)

    full_ref, tr_e1_df = {}, None
    for nm, dd, qm in [("P1_V34_Base", p1_def, q_p1), (best_name, best_def, q_b), (best_e1_name, best_e1_def, q_e1)]:
        rw = run_w7c_sim(hub, siphon, qm, tuple(dd["fams"]), IS_LO, "2024-12-31", 30.0, dd["thrs"], dd["holds"], dd["arb"], tuple(dd["prio"]), tuple(dd["idl"]), int(dd["fl"]), dd["ecfg"], slim, int(dd["pe"]), tuple(dd["zte"]))
        rf = run_w7c_sim(hub, siphon, qm, tuple(dd["fams"]), IS_LO, VLT_HI, 30.0, dd["thrs"], dd["holds"], dd["arb"], tuple(dd["prio"]), tuple(dd["idl"]), int(dd["fl"]), dd["ecfg"], slim, int(dd["pe"]), tuple(dd["zte"]))
        full_ref[nm] = {"dates_tr": list(rw["dates"]), "win_dr": rw["daily_ret"], "full_dr": rf["daily_ret"][:len(rw["dates"])]}
        if nm == best_e1_name:
            tr_e1_df = rf["trades"]

    tr_map = {
        "P1_V34_Base": pd.read_csv(CACHE_DIR / "_tmp_trades_p1.csv"),
        best_name: pd.read_csv(CACHE_DIR / "_tmp_trades_best.csv"),
        best_e1_name: tr_e1_df,
    }
    raw_audit = audit_raw_trades(tr_map)

    s2_full_tr = dfs["S2"][dfs["S2"]["date"].astype(str) <= "2024-12-31"]
    s3_full_tr = dfs["S3"][dfs["S3"]["date"].astype(str) <= "2024-12-31"]
    ref_s2_pairs = dict(zip(zip(s2_full_tr["date"].astype(str), s2_full_tr["ticker"].astype(str)), s2_full_tr["_sc"]))
    ref_s3_pairs = dict(zip(zip(s3_full_tr["date"].astype(str), s3_full_tr["ticker"].astype(str)), s3_full_tr["_sc"]))

    mono_oos = {}
    w6b_b_ok = w6b["t1_eod_ok"].to_numpy(bool) & w6b["t2_buyable_open"].to_numpy(bool)
    for fam, df_x, dcol, eoff, hd, mask in [
        ("S1", dfs["S1"], "date", 1, 15, np.ones(len(dfs["S1"]), bool)),
        ("S2_L20_DM_Soft", dfs["S2"], "date", 1, 10, np.ones(len(dfs["S2"]), bool)),
        ("S3_PS4_Pol", dfs["S3"], "date", 1, 10, np.ones(len(dfs["S3"]), bool)),
        ("S4_DM", dfs["S4"], "date", 1, 20, np.ones(len(dfs["S4"]), bool)),
        ("W6B_PolAmp", w6b, "sig_date", 2, 5, w6b_b_ok),
    ]:
        sc_arr = gcol(df_x, "_sc")
        ret_arr = _compute_fwd_ao_ret(df_x, hub, dcol, "ticker", eoff, hd)
        m_vlt = mask & (df_x[dcol].astype(str).str[:10] >= VLT_LO) & np.isfinite(sc_arr) & np.isfinite(ret_arr)
        mono_oos[fam] = compute_6bin_mono(sc_arr[m_vlt], ret_arr[m_vlt])

    del hub, siphon, slim, tags, dfs, w6b, cm20, erbo, q_p1, q_b, q_e1; gc.collect()

    # Gate 4b: 2024-12-31 Physical Truncation Verification
    hub_tr, siphon_tr, slim_tr, tags_tr, dfs_tr, w6b_tr, cm20_tr, erbo_tr, s2_t, s4_t = load_trunc_lean()
    q_p1_tr = build_p1_queue(dfs_tr, hub_tr, s2_t, s4_t, 1.0, "2024-12-31")
    q_b_tr = build_cand_queue(dfs_tr, w6b_tr, cm20_tr, erbo_tr, hub_tr, tags_tr, specs, best_def["qk"], 1.0, "2024-12-31")
    q_e1_tr = build_cand_queue(dfs_tr, w6b_tr, cm20_tr, erbo_tr, hub_tr, tags_tr, specs, best_e1_def["qk"], 1.0, "2024-12-31")

    sc_diff_s2 = max(abs(float(v) - float(ref_s2_pairs[(str(d), str(t))])) for d, t, v in zip(dfs_tr["S2"]["date"], dfs_tr["S2"]["ticker"], dfs_tr["S2"]["_sc"]))
    sc_diff_s3 = max(abs(float(v) - float(ref_s3_pairs[(str(d), str(t))])) for d, t, v in zip(dfs_tr["S3"]["date"], dfs_tr["S3"]["ticker"], dfs_tr["S3"]["_sc"]))
    dr_diffs = {}
    for nm, dd, qm in [("P1_V34_Base", p1_def, q_p1_tr), (best_name, best_def, q_b_tr), (best_e1_name, best_e1_def, q_e1_tr)]:
        rt = run_w7c_sim(hub_tr, siphon_tr, qm, tuple(dd["fams"]), IS_LO, "2024-12-31", 30.0, dd["thrs"], dd["holds"], dd["arb"], tuple(dd["prio"]), tuple(dd["idl"]), int(dd["fl"]), dd["ecfg"], slim_tr, int(dd["pe"]), tuple(dd["zte"]))
        assert list(rt["dates"]) == full_ref[nm]["dates_tr"]
        d_win = float(np.max(np.abs(rt["daily_ret"] - full_ref[nm]["win_dr"])))
        d_pre = float(np.max(np.abs(rt["daily_ret"][:-1] - full_ref[nm]["full_dr"][:-1])))
        dr_diffs[nm] = {"same_horizon_all": d_win, "pre_terminal_vs_full": d_pre}
        assert d_win <= 1e-12 and d_pre <= 1e-12, f"Trunc drift {nm}: {dr_diffs[nm]}"

    max_tr_diff = max([sc_diff_s2, sc_diff_s3] + [v for d in dr_diffs.values() for v in d.values()])
    trunc_audit = {"cutoff": "2024-12-31", "s2_sc_diff": sc_diff_s2, "s3_sc_diff": sc_diff_s3, "daily_ret_diffs": dr_diffs, "max_diff": max_tr_diff, "passed": max_tr_diff <= 1e-12}

    bc = unbox["best_candidate"]
    g4_ok = trunc_audit["passed"] and all(v["max_rel_px_err"] < 1e-6 and v["max_ret_err"] < 1e-6 for v in raw_audit.values())
    all_pass = bool(bc.get("g1") and bc.get("g2") and bc.get("g3") and g4_ok)
    surv_tr = tr_map[best_name] if all_pass else tr_map["P1_V34_Base"]
    surv_tr.to_csv(W7C_DIR / "trades_best_clean.csv", index=False)
    surv_tr.to_csv(W7C_DIR / "trades_best.csv", index=False)

    # Gate 5 cleanup: delete _tmp_* files in _cache/
    for p in CACHE_DIR.glob("_tmp_*"):
        p.unlink(missing_ok=True)
    mono_full = {fam: {**r9["monotonic"].get(fam, {}), "vault_oos": mono_oos.get(fam, {})} for fam in r9["monotonic"]}
    summary = {
        "wave": "Wave 7C — Minimal Unified Reassembly (Arch A/B/C/D/E)",
        "baseline_v34": "P1_V34_Base",
        "overall_verdict": "PASS" if all_pass else ("CONDITIONAL" if bc.get("g1") and bc.get("g2") and g4_ok else "NO_GO_MAINTAIN_V34_P1"),
        "pass_count": int(unbox["pass_count_g123"]) if g4_ok else 0,
        "best_candidate": {**bc, "g4": g4_ok, "final_verdict": "PASS" if all_pass else "FAIL"},
        "p1_baseline": unbox["p1_baseline"],
        "scorecard": {"pillars": ["S1_Policy", "S2_Rotation_L20_DM", "S3_Mainwave_PS4_Pol", "S4_USMap_DM", "W6B_FirstBoard_PolAmp", "CM20_ShortSpark"], "specs": specs},
        "monotonic": mono_full,
        "ablation_arch_e": r9["ablation_arch_e"],
        "hold_matrix_arch_c": r9["hold_matrix_arch_c"],
        "ex3_oos_verified": True,
        "truncation_20241231": trunc_audit,
        "raw_parquet_audit": raw_audit,
        "rounds": {"R0": "P1 parity 158.4283x", "R1_R8": "429-factor PIT atlas + IS+VAL search across Arch A..E", "R9": f"Frozen {len(r9['roster'])} architectures", "R10": "Single blind-box VAULT unboxing + Gate 1..5 audit"},
        "r10_all_candidates": unbox["all_candidates"],
        "audit_rss_mb": rss_mb(),
    }
    (W7C_DIR / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[Gate 4 Audit & Summary Complete] verdict={summary['overall_verdict']} | best={bc['name']} ({bc['full_30']:.2f}x) | trunc_diff={max_tr_diff:.2e} | RSS={rss_mb()} MB ({time.time()-t0:.1f}s)")
    assert rss_mb() <= 1500.0


if __name__ == "__main__":
    main()
