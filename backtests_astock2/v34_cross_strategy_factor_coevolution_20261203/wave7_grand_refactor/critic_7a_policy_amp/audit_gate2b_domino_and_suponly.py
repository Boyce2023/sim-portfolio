#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Audit Gate 2B: Exact Slot-Domino Trade Diffs (P1 -> HA6c -> HA6d) + SupOnly_S2 (fixed ti=0 & no tech_match bug) full check."""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import gc
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

W7A_DIR = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock2/v34_cross_strategy_factor_coevolution_20261203/wave7_grand_refactor/step_a_smash_and_prune")
OUT_DIR = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock2/v34_cross_strategy_factor_coevolution_20261203/wave7_grand_refactor/critic_7a_policy_amp")
sys.path.insert(0, str(W7A_DIR))
sys.path.insert(0, str(OUT_DIR))

from _w7a_common import CACHE_DIR, IS_HI, IS_LO, VAL_HI, VAL_LO, VLT_HI, VLT_LO, load_unified_hub, rss_mb, slice_d15_metrics
from _w7a_graft_lib import compute_base_scores, load_w7a_tags, patch_w7a_exit
from _w7a_policy_amp import score_policy_amplifier_for_df
from audit_gate1_2_pit_and_locked import load_clean_policy_ctx, locked_trade_ret
import w5_sim_engine as sim_e
import wave3_unified_engine as w3e

assert "yfinance" not in sys.modules
TH0 = {"S1": 125.0, "S2": 91.0, "S3": 118.0, "S4": 118.0}
H0 = {"S1": 15, "S2": 10, "S3": 10, "S4": 20}
ANCHORS_12 = [f"2025-{m:02d}-01" for m in range(1, 13)]


def diff_trades(base_tr: pd.DataFrame, alt_tr: pd.DataFrame, label: str) -> list[str]:
    lines = [f"\n=== TRADE DIFF: Base_P1 vs {label} ==="]
    b_map = {(str(r.entry_date), str(r.code), str(r.strat)): r for r in base_tr.itertuples(index=False)}
    a_map = {(str(r.entry_date), str(r.code), str(r.strat)): r for r in alt_tr.itertuples(index=False)}
    only_b = sorted(set(b_map) - set(a_map))
    only_a = sorted(set(a_map) - set(b_map))
    both = sorted(set(b_map) & set(a_map))
    changed_h = []
    for k in both:
        rb, ra = b_map[k], a_map[k]
        if int(rb.hold_days) != int(ra.hold_days) or abs(float(rb.ret) - float(ra.ret)) > 1e-6:
            changed_h.append((k, int(rb.hold_days), float(rb.ret_pct), int(ra.hold_days), float(ra.ret_pct)))
    lines.append(f"Same entry ({len(both)}), Changed hold/ret ({len(changed_h)}), Only in Base ({len(only_b)}), Only in Alt ({len(only_a)})")
    for k, hb, rtb, ha, rta in changed_h:
        lines.append(f"  [HOLD_CHG] {k}: {hb}d({rtb:+.2f}%) -> {ha}d({rta:+.2f}%) [d={rta-rtb:+.2f}pp]")
    lines.append("  --- Dropped from Base_P1 ---")
    for k in only_b:
        r = b_map[k]
        lines.append(f"  [-BASE] {r.entry_date}..{r.exit_date} {r.strat} {r.code} {r.name} ({r.hold_days}d) {r.ret_pct:+.2f}%")
    lines.append("  --- Added in Alt (Domino Picks) ---")
    for k in only_a:
        r = a_map[k]
        lines.append(f"  [+ALT ] {r.entry_date}..{r.exit_date} {r.strat} {r.code} {r.name} ({r.hold_days}d) {r.ret_pct:+.2f}%")
    return lines


def main() -> None:
    tr_p1 = pd.read_csv(OUT_DIR / "trades_base_p1.csv")
    tr_6c = pd.read_csv(OUT_DIR / "trades_ha6c_s2.csv")
    tr_6d = pd.read_csv(OUT_DIR / "trades_ha6d_s2s3.csv")

    lines = diff_trades(tr_p1, tr_6c, "HA6c_850x") + diff_trades(tr_p1, tr_6d, "HA6d_3537x")
    (OUT_DIR / "domino_trade_diffs.txt").write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote domino_trade_diffs.txt ({len(lines)} lines)")

    # Test SupOnly_S2 (fixed ti=0 + pol_amp_super_score >= 3.0) thoroughly
    patch_w7a_exit(True)
    hub, siphon = load_unified_hub("2026-12-02")
    dfs = {f: pd.read_parquet(CACHE_DIR / f"s3p_full_{f}.parquet") for f in ("s1", "s2", "s3", "s4", "w6b")}
    tags = load_w7a_tags(hub, dfs)
    bsc = compute_base_scores(dfs, hub)
    del dfs["w6b"]; gc.collect()

    pol_clean = load_clean_policy_ctx(hub["dates"], VLT_HI, drop_pre_cal=True)
    pa_s2 = score_policy_amplifier_for_df(dfs["s2"], pol_clean, date_col="date", sector_col="sw2")
    m_s2_sup = (pa_s2["pol_amp_super_score"] >= 3.0).to_numpy()
    d2i, t2m = hub["d2i"], hub["t2m"]

    def mk_sup_hold(h: int, thr_sup: float = 3.0):
        m = (pa_s2["pol_amp_super_score"] >= thr_sup).to_numpy()
        hm = {}
        for i in np.flatnonzero(m):
            st = d2i.get(str(dfs["s2"]["date"].iloc[i])[:10], -1)
            mi = t2m.get(str(dfs["s2"]["ticker"].iloc[i]), -1)
            if st >= 0 and mi >= 0:
                hm[("S2", st, mi)] = h
        return hm

    q_v3_0 = {f: sim_e.build_fam_queue_w5(dfs[f.lower()].assign(sc_run=bsc[f.lower()]), f, hub, "sc_run", TH0[f], end_cutoff=VLT_HI) for f in ("S1", "S2", "S3", "S4")}

    # Locked entry on Base_P1 for SupOnly_S2
    c_buy, c_sell = w3e.calc_fee_rates(30.0, fee_mode="fusion")
    sup_keys = set(mk_sup_hold(15, 3.0).keys())
    for h_tgt in (15, 20):
        recs = []
        for row in tr_p1.itertuples(index=False):
            key = (row.strat, int(row.sig_t), int(t2m[str(row.ticker)]))
            hit = (row.strat == "S2" and key in sup_keys)
            nr = locked_trade_ret(hub, row, h_tgt, c_buy, c_sell)[0] if hit else float(row.ret)
            recs.append((str(row.entry_date), hit, float(row.ret), nr))
        rdf = pd.DataFrame(recs, columns=["ed", "hit", "orig", "new"])
        hits = rdf[rdf["hit"]]
        print(f"SupOnly_S2 Locked H={h_tgt}d | hits={len(hits)} (vlt={int((hits['ed']>=VLT_LO).sum())}) | FULL={np.prod(1+rdf['new']):.2f}x | VLT={np.prod(1+rdf[rdf['ed']>=VLT_LO]['new']):.2f}x | hit_mean: {hits['orig'].mean()*100:+.2f}% -> {hits['new'].mean()*100:+.2f}% ({int((hits['new']>hits['orig']).sum())}/{len(hits)})")

    # 12 Monthly anchors for SupOnly_S2 15d & 20d
    sup_anc = {}
    for h_tgt in (15, 20):
        psh = mk_sup_hold(h_tgt, 3.0)
        vals, bvals = [], []
        for ad in ANCHORS_12:
            ra = sim_e.run_w5_sim(hub, siphon, q_v3_0, tags, None, ("S1", "S2", "S3", "S4"), ad, VLT_HI, 30.0, "fusion", TH0, {"mode": "FIXED", "holds": H0}, {"mode": "FIXED", "per_sig_hold": psh}, None, prio_order=("S1", "S3", "S2", "S4"))
            rb = sim_e.run_w5_sim(hub, siphon, q_v3_0, tags, None, ("S1", "S2", "S3", "S4"), ad, VLT_HI, 30.0, "fusion", TH0, {"mode": "FIXED", "holds": H0}, {"mode": "FIXED"}, None, prio_order=("S1", "S3", "S2", "S4"))
            vals.append(slice_d15_metrics(ra, ad, VLT_HI)["mult"])
            bvals.append(slice_d15_metrics(rb, ad, VLT_HI)["mult"])
        w = sum(v > bv + 1e-6 for v, bv in zip(vals, bvals))
        t = sum(abs(v - bv) <= 1e-6 for v, bv in zip(vals, bvals))
        l = sum(v < bv - 1e-6 for v, bv in zip(vals, bvals))
        sup_anc[h_tgt] = {"wtl": f"{w}/{t}/{l}", "min": min(vals), "med": float(np.median(vals)), "max": max(vals)}
        print(f"SupOnly_S2 12-Anchor H={h_tgt}d | W/T/L={w}/{t}/{l} | min/med/max={min(vals):.2f}/{np.median(vals):.2f}/{max(vals):.2f}x")

    # 15-cell perturbation for SupOnly_S2 (14,15,16) x All4 (-2..+2)
    q_by_off = {}
    for off in (-2.0, -1.0, 0.0, 1.0, 2.0):
        th = {k: v + off for k, v in TH0.items()}
        q_by_off[off] = (th, {f: sim_e.build_fam_queue_w5(dfs[f.lower()].assign(sc_run=bsc[f.lower()]), f, hub, "sc_run", th[f], end_cutoff=VLT_HI) for f in ("S1", "S2", "S3", "S4")})
    cells = []
    for h_tgt in (14, 15, 16):
        psh = mk_sup_hold(h_tgt, 3.0)
        for off in (-2.0, -1.0, 0.0, 1.0, 2.0):
            th, qv = q_by_off[off]
            r = sim_e.run_w5_sim(hub, siphon, qv, tags, None, ("S1", "S2", "S3", "S4"), IS_LO, VLT_HI, 30.0, "fusion", th, {"mode": "FIXED", "holds": H0}, {"mode": "FIXED", "per_sig_hold": psh}, None, prio_order=("S1", "S3", "S2", "S4"))
            mf = slice_d15_metrics(r, IS_LO, VLT_HI)
            mvlt = slice_d15_metrics(r, VLT_LO, VLT_HI)
            mv = slice_d15_metrics(r, VAL_LO, VAL_HI, exclude_924=True)
            cells.append({"h": h_tgt, "off": off, "full": mf["mult"], "vault": mvlt["mult"], "val": mv["mult"], "mdd": mf["mdd_pct"]})
    print(f"SupOnly_S2 15-cell(14..16 x off-2..2) | FULL min/med/max={min(c['full'] for c in cells):.2f}/{np.median([c['full'] for c in cells]):.2f}/{max(c['full'] for c in cells):.2f}x | VLT min/med={min(c['vault'] for c in cells):.2f}/{np.median([c['vault'] for c in cells]):.2f}x | VAL min={min(c['val'] for c in cells):.2f}x | worstMDD={min(c['mdd'] for c in cells):.2f}%")

    # Also check Standalone S2 locked hits detail (why S2 standalone locked gained 15.72x -> 43.25x)
    r_sa = sim_e.run_w5_sim(hub, siphon, q_v3_0, tags, None, ("S2",), IS_LO, VLT_HI, 30.0, "fusion", TH0, {"mode": "FIXED", "holds": H0}, {"mode": "FIXED"}, None, prio_order=("S2",))
    sa_lines = ["\n=== Standalone S2 Locked Hits (10d -> 15d vs 20d) ==="]
    s2_w7a_keys = {( "S2", d2i.get(str(dfs["s2"]["date"].iloc[i])[:10], -1), t2m.get(str(dfs["s2"]["ticker"].iloc[i]), -1) )
                   for i in np.flatnonzero(((dfs["s2"]["pol_amp_super_score"] >= 3.0) | (dfs["s2"]["pol_amp_tech_match"] > 0.0)).to_numpy())}
    for row in r_sa["trades"].itertuples(index=False):
        k = ("S2", int(row.sig_t), int(t2m[str(row.ticker)]))
        if k in s2_w7a_keys:
            r15 = locked_trade_ret(hub, row, 15, c_buy, c_sell)[0] * 100
            r20 = locked_trade_ret(hub, row, 20, c_buy, c_sell)[0] * 100
            sa_lines.append(f"  {row.entry_date} {row.code} {row.name}: 10d={row.ret_pct:+.2f}% -> 15d={r15:+.2f}% -> 20d={r20:+.2f}%")
    (OUT_DIR / "domino_trade_diffs.txt").write_text("\n".join(lines + sa_lines), encoding="utf-8")

    (OUT_DIR / "audit_gate2b_suponly.json").write_text(json.dumps({"sup_anc": sup_anc, "sup_15cell": cells, "peak_rss_mb": rss_mb()}, indent=2, ensure_ascii=False))
    print(f"Done Gate 2B. Peak RSS={rss_mb()} MB")

if __name__ == "__main__":
    main()
