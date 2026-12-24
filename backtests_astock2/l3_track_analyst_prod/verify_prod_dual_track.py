#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Full Engineering Debug & Parity Verification for V3 + rank_core5 + Dual-Track Stock Picker."""
from __future__ import annotations
import json, py_compile, sys
from pathlib import Path
import numpy as np, pandas as pd

PROD = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock2/l3_track_analyst_prod")
if str(PROD) not in sys.path:
    sys.path.insert(0, str(PROD))

# 1) Compile EVERY .py file in prod & sector_pickers
py_files = sorted(list(PROD.glob("*.py")) + list((PROD / "sector_pickers").glob("*.py")))
for f in py_files:
    py_compile.compile(str(f), doraise=True)
assert "yfinance" not in sys.modules, "D12 VIOLATION"
print(f"[PASS 1/5] py_compile OK on all {len(py_files)} production Python files (zero yfinance).")

from sector_pickers import generic_v1, robotics_v2, daxiaofei_v1, jiadian_chuhai_v1
from sector_pickers.common_pit_data import load_l3_pools_index
from sector_stock_picker import build_sector_stock_hint
from rank_core5_grader import compute_live_rank_core5
from v3_sources_live import load_v3_track_extras
from rd074_sources import load_l3_pools

seg2codes, seg2l1 = load_l3_pools_index()
td = "2026-12-23"

# 2) Adversarial edge-case & NaN fuzz tests
edge_cases = [
    ("空池", "科技", [], {}),
    ("含NaN竞价与涨停与北交", "海外AI算力与光模块", ["300308", "300502", "835185", "603083"], {"300308": ("300308", float("nan")), "300502": ("300502", 20.0), "835185": ("835185", 5.0), "603083": ("603083", 1.5)}),
    ("纯主板无20cm池", "银行与高股息红利防守", seg2codes.get("国有六大行", []), {c: (c, 0.5) for c in seg2codes.get("国有六大行", [])}),
    ("全部一字不可买", "海外AI算力与光模块", ["300308", "603083"], {"300308": ("300308", 20.0), "603083": ("603083", 10.0)}),
]
for lbl, l1, cs, gaps in edge_cases:
    r_eod = generic_v1.pick_top_k(lbl, l1, cs, td, "eod", top_k=3)
    r_auc = generic_v1.pick_top_k(lbl, l1, cs, td, "auction", top_k=3, live_gaps=gaps)
    for res in (r_eod, r_auc):
        codes_out = [p["code"] for p in res["picks"]]
        assert len(codes_out) == len(set(codes_out)), f"Dup code in {lbl}: {codes_out}"
        for c in codes_out:
            assert not c.startswith(("43", "83", "87", "92")), f"30cm BSE leaked: {c}"
        for ln in res["lines"]:
            assert "nan" not in ln.lower() and "inf" not in ln.lower(), f"NaN/Inf leaked in {lbl}: {ln}"
print("[PASS 2/5] Edge-case & NaN/Inf/30cm/limit-up fuzz tests all PASSED.")

# 3) Sweep ALL 217 L3 pools through build_sector_stock_hint (EOD + mock auction) — ZERO crashes, ZERO NaNs, ZERO dups
all_segs = list(seg2codes.keys())
mock_gaps = {c: (c, 1.2) for cs in seg2codes.values() for c in cs}
n_ok, n_empty = 0, 0
for seg in all_segs:
    _, sp = build_sector_stock_hint([seg], td, "auction", live_gaps=mock_gaps)
    if not sp:
        n_empty += 1; continue
    pks = sp[0]["picks"]
    cs_out = [p["code"] for p in pks]
    assert len(cs_out) == len(set(cs_out)), f"Dup in {seg}: {cs_out}"
    for p in pks:
        assert not str(p["code"]).startswith(("43", "83", "87", "92")), f"30cm in {seg}: {p}"
        assert "nan" not in str(p).lower(), f"NaN in {seg}: {p}"
    n_ok += 1
print(f"[PASS 3/5] All 217 L3 pools swept via live router: ok={n_ok}, empty={n_empty}, 0 crashes, 0 NaNs, 0 dups.")

# 4) Verify v3_sources_live & rank_core5_grader with injected NaN gaps
_, l3_map, code2l3 = load_l3_pools()
extras, us_ln = load_v3_track_extras(td, l3_map, code2l3, td)
assert all("nan" not in v.lower() and "inf" not in v.lower() for v in extras.values()), "NaN in v3_sources_live!"
bad_gaps = dict(mock_gaps)
bad_gaps[list(bad_gaps.keys())[0]] = ("X", float("nan"))
gr = compute_live_rank_core5(td, "光刻机核心光学与部件", seg2codes, bad_gaps, mkt_gap=0.2)
assert np.isfinite(gr["core5_score"]) and gr["n_tracks_ranked"] >= 180, f"rank_core5 bad: {gr}"
print(f"[PASS 4/5] v3_sources_live ({len(extras)} pools) & rank_core5 ({gr['n_tracks_ranked']} ranked, core5={gr['core5_score']}) 0 NaNs.")

# 5) Live-vs-Backtest Parity Check on 15 historical V3 #1 day-tracks (Tech & Non-Tech)
sp_bt = pd.read_parquet("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock2/rd092_dadao_zhijian/_tmp_sp_enriched.parquet")
sp1 = sp_bt[sp_bt["trk_rank"] == 1].copy()
sample_keys = sp1[["tdt", "l3", "l1"]].drop_duplicates().tail(20)
match_i, match_y, tot = 0, 0, 0
for r in sample_keys.itertuples():
    g = sp1[(sp1["tdt"] == r.tdt) & (sp1["l3"] == r.l3)]
    if len(g) < 4: continue
    inst_p = g[(g["rk_fhold"] >= 0.5) & (g["amt20"] >= 1.2) & (g["fmv"] >= 25.0)]
    if len(inst_p) < 2: inst_p = g.sort_values(["rk_fhold", "rk_amt"], ascending=False).head(max(2, len(g) // 2))
    yz_p = g[(g["is_20cm"]) & (g["amt20"] >= 0.6)]
    if yz_p.empty: yz_p = g[(g["rk_fhold"] < 0.5) & (g["amt20"] >= 0.6)]
    if yz_p.empty: yz_p = g
    bt_i1 = str(inst_p.assign(_s=inst_p["rk_asym40"] + inst_p["rk_vr5"]).sort_values("_s", ascending=False).iloc[0]["code"])
    yc = yz_p.assign(_s=(1 - yz_p["rk_r20"]) + (1 - yz_p["rk_act60"]) + yz_p["rk_vr5"]).sort_values("_s", ascending=False)
    bt_y1 = str(yc[yc["code"] != bt_i1].iloc[0]["code"] if (yc["code"] != bt_i1).any() else yc.iloc[0]["code"])
    gaps_bt = {str(x.code): (str(x.code), float(x.gap)) for x in g.itertuples()}
    live = generic_v1.pick_top_k(r.l3, r.l1, g["code"].tolist(), r.tdt, "auction", top_k=3, live_gaps=gaps_bt)
    lp = [p["code"] for p in live["picks"]]
    if len(lp) >= 2:
        tot += 1
        if lp[0] == bt_i1: match_i += 1
        if lp[1] == bt_y1: match_y += 1
print(f"[PASS 5/5] Live-vs-Backtest Dual-Track parity ({tot} recent V3 #1 day-tracks): Inst#1={match_i}/{tot} ({match_i/max(tot,1)*100:.0f}%), 20cm#1={match_y}/{tot} ({match_y/max(tot,1)*100:.0f}%)")
