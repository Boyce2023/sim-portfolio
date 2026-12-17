#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""build_s62_backtest_ssot.py — Audit 5Y stale-pool gaps & build clean S6.2 5Y SSOT."""
from __future__ import annotations
import hashlib, json, pickle, sys, time
from pathlib import Path
import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
import _s62_ssot_lib as lib
from _s62_ssot_lib import SIM, RD_S62, apply_oh3, load_base_ctx, load_aux_packs, load_w2_astock2_helper, op_3to4_zombies, op_5ban_yizi_le2, op_l4_tox_clean, op_s1c_5y, p3

SSOT_DIR = SIM / "data/backtest_ssot"
SSOT_DIR.mkdir(parents=True, exist_ok=True)

def _run(df_s5, df_t2, cal, ctx, rk, zd_on=True, fee=120.0):
    return p3.run_s6_forward_mirror(df_s5, df_t2, ctx["stk_map"], rk, cal, ctx["prev_all"], ctx["hs300_map"], fee, 30.0, "plan_A", zdjk_fn=(ctx["zdjk_fn"] if zd_on else None), apply_u1_zdjk=zd_on, mkt_amt_map=ctx["mkt_amt_t"])

def _tag_t2_exact(tdf: pd.DataFrame, abn_leg_map: dict) -> pd.DataFrame:
    d = tdf.copy()
    if d.empty:
        return d
    d["code6"] = d["code6"].astype(str).str.zfill(6)
    d["buy_date"] = d["buy_date"].astype(str).str[:10]
    d["exit_date"] = d["exit_date"].astype(str).str[:10]
    def _cn(r):
        if str(r.sid) == "tier2_fill":
            st = str(getattr(r, "strategy", ""))
            if st == "Abn_1s":
                leg = abn_leg_map.get((r.buy_date, r.code6), "Abn_1s")
                return lib.CN_NAME.get(leg, f"控异动({leg})")
            return lib.CN_NAME.get(st, st)
        return lib.CN_NAME.get(str(r.sid), str(r.sid))
    d["cn_strategy"] = [_cn(r) for r in d.itertuples(index=False)]
    return d

def _diff_tdf(a: pd.DataFrame, b: pd.DataFrame, label: str, win: str) -> list[dict]:
    ka = {(r.buy_date, r.code6, r.cn_strategy): r for r in a.itertuples(index=False)}
    kb = {(r.buy_date, r.code6, r.cn_strategy): r for r in b.itertuples(index=False)}
    out = []
    for k in sorted(set(ka) | set(kb)):
        ra, rb = ka.get(k), kb.get(k)
        if ra is None:
            out.append({"stage": label, "window": win, "action": "ADDED", "buy_date": k[0], "exit_date": rb.exit_date, "code6": k[1], "name": rb.name, "cn_strategy": k[2], "old_ret120%": np.nan, "new_ret120%": round(float(rb.net_ret)*100, 2)})
        elif rb is None:
            out.append({"stage": label, "window": win, "action": "DROPPED", "buy_date": k[0], "exit_date": ra.exit_date, "code6": k[1], "name": ra.name, "cn_strategy": k[2], "old_ret120%": round(float(ra.net_ret)*100, 2), "new_ret120%": np.nan})
        elif abs(float(ra.net_ret) - float(rb.net_ret)) > 1e-4 or str(ra.exit_date) != str(rb.exit_date):
            out.append({"stage": label, "window": win, "action": "RET_CHANGED", "buy_date": k[0], "exit_date": f"{ra.exit_date}->{rb.exit_date}", "code6": k[1], "name": rb.name, "cn_strategy": k[2], "old_ret120%": round(float(ra.net_ret)*100, 2), "new_ret120%": round(float(rb.net_ret)*100, 2)})
    return out

def main() -> None:
    t0 = time.time()
    w2h = load_w2_astock2_helper()
    l4_c = set(pickle.load(open(RD_S62 / "w3_hard_gates_20cm/_cache_w3_20cm_gates.pkl", "rb"))["df_l4"]["code6"].astype(str).str.zfill(6))
    w2_c = set(w2h["pool_2y"]["code6"].astype(str).str.zfill(6))
    kd_t1 = lib.build_kayidong_tier1({}, {})  # first pass just for codes
    kd_c = set(kd_t1["code6"].astype(str).str.zfill(6))
    ctx = load_base_ctx(l4_c | w2_c | kd_c)
    aux = load_aux_packs(ctx)
    kd_t1 = lib.build_kayidong_tier1(ctx["prev_all"], ctx["ice_3d_max"])

    # Unified M3 calendar through 2026-12-14 (merge cal_l + cal_26 tail)
    cal_m2 = ctx["cal_h"]
    cal_m3 = sorted(set(ctx["cal_l"]) | set(ctx["cal_26"]))
    cal_m3 = [d for d in cal_m3 if d >= "2025-02-13"]
    hi_dt = cal_m3[-1]

    # Exact abn_1s sub-strategy lookup (S4_Pure vs C3_A14)
    abn_raw = p3._norm_tr(p3.RD_V3 / "track2_abn_m5b/abn_combo/opt_trades.parquet")
    abn_leg_map = {(str(r.buy_date)[:10], str(r.code6).zfill(6)): str(r.strategy) for r in abn_raw.itertuples(index=False)}

    # Merge v3_p0 (to 12-03) + ve_p0 (>12-03 to 12-14) for unified continuous M3
    v2_old = ctx["v2_p0"].copy()
    v3_ext_tail = ctx["ve_p0"][ctx["ve_p0"]["buy_date"] > "2026-12-03"].copy()
    v3_old_full = pd.concat([ctx["v3_p0"], v3_ext_tail], ignore_index=True)
    t2_abn_all = ctx["t2_abn"].copy()
    t2_abn_25 = t2_abn_all[t2_abn_all["buy_date"] >= "2025-01-01"].copy().reset_index(drop=True)
    t2_d4b = ctx["t2_ext"][ctx["t2_ext"]["strategy"] == "Duli4b"].copy().reset_index(drop=True)
    t2_m3_true = pd.concat([t2_abn_25, t2_d4b], ignore_index=True)

    # 1) OLD STALE P0 (what W6 called P0_S61_Base, extended to 12-14 so dates match)
    rk_old = lib.make_s62_rank_fn(use_cprot=False)
    r2_old = _run(v2_old, t2_abn_all, cal_m2, ctx, rk_old, zd_on=False)
    r3_old = _run(v3_old_full, t2_abn_all, cal_m3, ctx, rk_old, zd_on=True)

    # 2) TRUE 13-SEAT S6.1 (S1c 5Y + 5ban >=2026-07 & yizi<=2 + kayidong P0.2 + d4b P15 + abn>=2025)
    v2_s61 = op_s1c_5y(v2_old, aux)
    v3_s61 = op_5ban_yizi_le2(v3_old_full, aux)
    v3_s61 = v3_s61[~((v3_s61["sid"] == "s_5ban") & (v3_s61["buy_date"] < "2026-07-01"))].copy()
    for c in v3_s61.columns:
        if c not in kd_t1.columns:
            kd_t1[c] = np.nan
    v3_s61 = pd.concat([v3_s61, kd_t1[v3_s61.columns]], ignore_index=True)
    t2_empty = t2_abn_all.iloc[:0].copy()
    r2_s61 = _run(v2_s61, t2_empty, cal_m2, ctx, rk_old, zd_on=False)
    r3_s61 = _run(v3_s61, t2_m3_true, cal_m3, ctx, rk_old, zd_on=True)

    # 3) TRUE S6.2 (S6.1 + OH3 + 3to4 drop 4 zombies + L4 TOX_TRUE_EVIL + CProt_aiTop2 + a2 Tech Top2 Yield)
    v2_s62 = op_3to4_zombies(apply_oh3(v2_s61), aux)
    v3_s62 = op_3to4_zombies(apply_oh3(v3_s61), aux)
    v2_s62, v3_s62, _ = op_l4_tox_clean(v2_s62, v3_s62, v3_s62, aux, ctx)
    v3_s62 = w2h["tag_fn"](v3_s62, ctx["prev_all"], w2h["daily_sig"], w2h["l3_info"], w2h["code_to_l3"])
    t2_a2y = lib.build_a2_yield_t2(w2h, v3_s62, ctx["prev_all"], ctx["mkt_amt_t"], ctx["ice_3d_max"], "2025-02-13", hi_dt)
    t2_m3_s62 = pd.concat([t2_m3_true, t2_a2y], ignore_index=True) if not t2_a2y.empty else t2_m3_true.copy()

    rk_s62 = lib.make_s62_rank_fn(use_cprot=True)
    r2_s62_80 = _run(v2_s62, t2_empty, cal_m2, ctx, rk_old, zd_on=False, fee=80.0)
    r2_s62 = _run(v2_s62, t2_empty, cal_m2, ctx, rk_old, zd_on=False, fee=120.0)
    r3_s62_80 = _run(v3_s62, t2_m3_s62, cal_m3, ctx, rk_s62, zd_on=True, fee=80.0)
    r3_s62 = _run(v3_s62, t2_m3_s62, cal_m3, ctx, rk_s62, zd_on=True, fee=120.0)
    r2_s61_80 = _run(v2_s61, t2_empty, cal_m2, ctx, rk_old, zd_on=False, fee=80.0)
    r3_s61_80 = _run(v3_s61, t2_m3_true, cal_m3, ctx, rk_old, zd_on=True, fee=80.0)

    # Print comparison metrics
    def _summ(tag, r2_80, r2_120, r3_80, r3_120):
        c5 = np.concatenate([r2_120["cal"], r3_120["cal"]])
        d80, d120 = np.concatenate([r2_80["dr"], r3_80["dr"]]), np.concatenate([r2_120["dr"], r3_120["dr"]])
        c3 = np.concatenate([r2_120["c300"], r3_120["c300"]])
        t5 = pd.concat([r2_120["tdf"], r3_120["tdf"]], ignore_index=True)
        out = {}
        for wn, lo, hi in [("M2_IS", "2021-11-16", "2024-12-31"), ("M3_OOS", "2025-02-13", hi_dt), ("5Y", "2021-11-16", hi_dt), ("2025", "2025-02-13", "2025-12-31"), ("2026", "2026-01-01", hi_dt), ("2026H2", "2026-07-01", hi_dt)]:
            p80, p120 = p3._compute_perf(c5, d80, c3, lo, hi), p3._compute_perf(c5, d120, c3, lo, hi)
            st = t5[(t5["buy_date"] >= lo) & (t5["buy_date"] <= hi)]
            wr = round(float((st["net_ret"] > 0).mean() * 100), 1) if len(st) else 0.0
            out[wn] = {"n": len(st), "wr120%": wr, "nav80": p80["nav"], "nav120": p120["nav"], "mdd120%": p120["mdd%"], "ex300_pp": p120["ex300_pp"]}
            print(f"[{tag:10s} | {wn:6s}] n={len(st):3d} wr120={wr:5.1f}% nav80={p80['nav']:12.2f}x nav120={p120['nav']:12.2f}x mdd={p120['mdd%']:6.2f}% ex300={p120['ex300_pp']:+.1f}pp")
        return out

    r2_old_80 = _run(v2_old, t2_abn_all, cal_m2, ctx, rk_old, zd_on=False, fee=80.0)
    r3_old_80 = _run(v3_old_full, t2_abn_all, cal_m3, ctx, rk_old, zd_on=True, fee=80.0)
    m_old = _summ("STALE_P0", r2_old_80, r2_old, r3_old_80, r3_old)
    m_s61 = _summ("TRUE_S61", r2_s61_80, r2_s61, r3_s61_80, r3_s61)
    m_s62 = _summ("TRUE_S62", r2_s62_80, r2_s62, r3_s62_80, r3_s62)

    # Tag exact Chinese strategy names & compute diffs
    t2_old, t3_old = _tag_t2_exact(r2_old["tdf"], abn_leg_map), _tag_t2_exact(r3_old["tdf"], abn_leg_map)
    t2_61, t3_61 = _tag_t2_exact(r2_s61["tdf"], abn_leg_map), _tag_t2_exact(r3_s61["tdf"], abn_leg_map)
    t2_62, t3_62 = _tag_t2_exact(r2_s62["tdf"], abn_leg_map), _tag_t2_exact(r3_s62["tdf"], abn_leg_map)

    diffs = (
        _diff_tdf(t2_old, t2_61, "1_STALE_TO_TRUE_S61", "M2_IS")
        + _diff_tdf(t3_old, t3_61, "1_STALE_TO_TRUE_S61", "M3_OOS")
        + _diff_tdf(t2_61, t2_62, "2_TRUE_S61_TO_S62", "M2_IS")
        + _diff_tdf(t3_61, t3_62, "2_TRUE_S61_TO_S62", "M3_OOS")
    )
    diff_df = pd.DataFrame(diffs)
    diff_df.to_csv(SSOT_DIR / "audit_5y_stale_vs_true_s61_vs_s62_diffs.csv", index=False)

    # Full 5Y S6.2 ledger + Integrity checks
    full_s62 = pd.concat([t2_62.assign(window="M2_IS"), t3_62.assign(window="M3_OOS")], ignore_index=True)
    full_s62["net_ret_120%"] = (full_s62["net_ret"].astype(float) * 100.0).round(2)
    keep_cols = ["window", "buy_date", "exit_date", "buy_hhmm", "exit_hhmm", "code6", "name", "cn_strategy", "sid", "score", "net_ret_120%", "was_yielded"]
    for c in keep_cols:
        if c not in full_s62.columns:
            full_s62[c] = ""
    full_s62[keep_cols].to_csv(SSOT_DIR / "s62_5y_full_trades_120bps.csv", index=False)

    # Integrity audit on full 5Y S6.2 ledger
    bad_untrig = int(full_s62.get("is_untrig", pd.Series(False)).astype(bool).sum())
    bad_5ban_pre = int(((full_s62["sid"] == "s_5ban") & (full_s62["buy_date"] < "2026-07-01")).sum())
    bad_kd_pre = int(((full_s62["sid"] == "s_duli_kayidong") & (full_s62["buy_date"] < "2026-10-01")).sum())
    bad_d4b_pre = int(((full_s62["cn_strategy"] == "独立四板") & (full_s62["buy_date"] < "2026-10-01")).sum())
    bad_abn_pre = int(((full_s62["cn_strategy"].str.startswith("控异动")) & (full_s62["buy_date"] < "2025-01-01")).sum())
    overlaps = 0
    for wn in ("M2_IS", "M3_OOS"):
        s = full_s62[full_s62["window"] == wn].sort_values(["buy_date", "buy_hhmm"]).reset_index(drop=True)
        for i in range(1, len(s)):
            if s.loc[i, "buy_date"] < s.loc[i-1, "exit_date"]:
                overlaps += 1
    print(f"\n[INTEGRITY] total_5y_trades={len(full_s62)} untrig={bad_untrig} 5ban_pre2607={bad_5ban_pre} kd_pre2610={bad_kd_pre} d4b_pre2610={bad_d4b_pre} abn_pre25={bad_abn_pre} date_overlaps={overlaps}")

    # Save clean S6.2 SSOT pickle + manifest
    ssot_pkl = SSOT_DIR / "s62_5y_portfolio_ssot.pkl"
    with open(ssot_pkl, "wb") as f:
        pickle.dump({
            "version": "S6.2", "built_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "cal_m2": cal_m2, "cal_m3": cal_m3, "hi_dt": hi_dt,
            "v2_s62": v2_s62, "v3_s62": v3_s62, "t2_m2_s62": t2_empty, "t2_m3_s62": t2_m3_s62,
            "v2_s61": v2_s61, "v3_s61": v3_s61, "t2_m3_s61": t2_m3_true,
            "prev_all": ctx["prev_all"], "mkt_amt_t": ctx["mkt_amt_t"],
            "ice_3d_max": ctx["ice_3d_max"], "hs300_map": ctx["hs300_map"],
            "abn_leg_map": abn_leg_map,
        }, f, protocol=pickle.HIGHEST_PROTOCOL)
    sha = hashlib.sha256(ssot_pkl.read_bytes()).hexdigest()
    manifest = {
        "schema": "astock_backtest_ssot_v1", "version": "S6.2", "built_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "pkl_path": "sim-portfolio/data/backtest_ssot/s62_5y_portfolio_ssot.pkl", "pkl_sha256": sha,
        "date_range": {"M2_IS": ["2021-11-16", "2024-12-31"], "M3_OOS": ["2025-02-13", hi_dt]},
        "metrics_stale_p0": m_old, "metrics_true_s61": m_s61, "metrics_true_s62": m_s62,
        "integrity": {"total_5y_trades": len(full_s62), "untrig": bad_untrig, "5ban_pre2607": bad_5ban_pre, "kd_pre2610": bad_kd_pre, "d4b_pre2610": bad_d4b_pre, "abn_pre25": bad_abn_pre, "date_overlaps": overlaps},
    }
    (SSOT_DIR / "s62_ssot_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[SSOT WRITTEN] {ssot_pkl} sha={sha[:12]} in {time.time()-t0:.1f}s")

if __name__ == "__main__":
    main()
