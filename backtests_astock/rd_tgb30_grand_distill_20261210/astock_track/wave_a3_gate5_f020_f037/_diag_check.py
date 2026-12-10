#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
from __future__ import annotations
import importlib.util, os, pickle, sys
from pathlib import Path
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
import numpy as np, pandas as pd

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
for p in ("sim-portfolio/factor_lab", "sim-portfolio/backtests_astock/rd_s44_marathon_20261209/wave5b_forward_mirror_audit",
          "sim-portfolio/backtests_astock/rd_s44_marathon_20261209/wave4a_s44_final_showdown",
          "sim-portfolio/backtests_astock/rd_s44_marathon_20261209/wave2a_10cm_ladder_ablation"):
    sys.path.insert(0, str(ROOT / p))
import _kit_core as kc, _w4a_builder as wb, _q32_helpers as qh, step3_q32_l2_abear_and_b2_agri as q32

comp = wb.load_w4a_bundle()
d12 = pickle.load(open(ROOT / "sim-portfolio/backtests_astock/rd_s44_marathon_20261209/wave2a_10cm_ladder_ablation/_cache/w2a_1to2_data.pkl", "rb"))
d23 = pickle.load(open(ROOT / "sim-portfolio/backtests_astock/rd_s44_marathon_20261209/wave2a_10cm_ladder_ablation/_cache/w2a_2to3_data.pkl", "rb"))
d34 = pickle.load(open(ROOT / "sim-portfolio/backtests_astock/rd_s44_marathon_20261209/wave2a_10cm_ladder_ablation/_cache/w2a_3to4_data.pkl", "rb"))
w3 = comp["w3a"]["modes"]["kpl_zsxq_fixed"]["d80"]
d80_9 = comp["pack"]["d80_9"]
tpairs = (
    set(zip(comp["pack"]["l1"]["dt"].astype(str).str[:10], comp["pack"]["l1"]["c6"].astype(str).str.zfill(6)))
    | set(zip(comp["pack"]["l2"]["dt"].astype(str).str[:10], comp["pack"]["l2"]["c6"].astype(str).str.zfill(6)))
    | set(zip(comp["pack"]["l4"]["dt"].astype(str).str[:10], comp["pack"]["l4"]["c6"].astype(str).str.zfill(6)))
    | set(zip(w3["buy_date"].astype(str).str[:10], w3["code6"].astype(str).str.zfill(6)))
    | set(zip(d34["df_all"]["dt"].astype(str).str[:10], d34["df_all"]["c6"].astype(str).str.zfill(6)))
    | set(zip(d12["df_h"]["d2_dt"].astype(str).str[:10], d12["df_h"]["c6"].astype(str).str.zfill(6)))
    | set(zip(d12["df_tf"]["dt"].astype(str).str[:10], d12["df_tf"]["c6"].astype(str).str.zfill(6)))
    | set(zip(d23["df_h"]["dt"].astype(str).str[:10], d23["df_h"]["c6"].astype(str).str.zfill(6)))
    | set(zip(d23["df_tf"]["dt"].astype(str).str[:10], d23["df_tf"]["c6"].astype(str).str.zfill(6)))
    | set(zip(d80_9["buy_date"].astype(str).str[:10], d80_9["code6"].astype(str).str.zfill(6)))
)
fmap = {"F020": "f020_leader_break_midtier_veto.py", "F025": "f025_rebound_zt_high_gap_overdraft.py",
        "F027": "f027_dormant_dredge_no_memory_veto.py", "F029": "f029_high_open_intraday_dump_neg.py",
        "F031": "f031_high_freq_zt60_memory_gene.py", "F034": "f034_yizi_open_leak_turn_surge.py",
        "F036": "f036_mkt_yizi_cnt_extreme_regime.py", "F037": "f037_zero_inst_high_price_retail.py"}
mods, extra = {}, []
for fid, fn in fmap.items():
    sp = importlib.util.spec_from_file_location(f"p_{fid}", str(ROOT / "sim-portfolio/factor_lab/plugins" / fn))
    m = importlib.util.module_from_spec(sp); sp.loader.exec_module(m); mods[fid] = m
    extra.extend(m.FACTOR_META.get("extra_sfc_cols", []))
sfc = kc.load_sfc(list(dict.fromkeys(extra)))
mp = pd.Series(list(zip(sfc["date"], sfc["code6"]))).isin(tpairs).to_numpy(bool)
lus = {}
for fid, m in mods.items():
    sub = m.compute_sfc_factor(sfc).loc[mp]
    cols, dts, c6s = list(m.FACTOR_META["factor_cols"]), sub["date"].tolist(), sub["code6"].tolist()
    arrs = {c: sub[c].tolist() for c in cols}
    lus[fid] = {(dts[i], c6s[i]): {c: arrs[c][i] for c in cols} for i in range(len(dts))}
def _h(fid, key, df, dc, cc):
    return np.array([lus[fid].get((str(d)[:10], str(c).zfill(6)), {}).get(key, 0.0) >= 1.0 for d, c in zip(df[dc], df[cc])], bool)

l2_21 = qh.attach_l2_seesaw_5y(comp["pack"]["l2"]); l2_21 = l2_21[l2_21["dt"] < "2025-01-01"].copy().reset_index(drop=True)
sc2_r, _, km2 = qh.compute_l2_live_5y(l2_21, w_us_bear=0.0, use_seesaw=True); sc2 = qh.apply_l2_c2_yield(l2_21, sc2_r)
w3_ab = q32._adj_l2_abear(w3, 0.0, 0.0, comp["pre_c2_lu"]); w3_l2 = w3_ab[w3_ab["sid"] == "s_20cm_l2_inst"].copy().reset_index(drop=True)
print("=== L2_C2 ===")
for fid, key in [("F025","rebound_1b_gap4"), ("F029","t2_ho_dump_before_zt"), ("F034","t1_yizi_leak_vol")]:
    h21, h25 = _h(fid, key, l2_21, "dt", "c6"), _h(fid, key, w3_l2, "buy_date", "code6")
    print(fid, "21-24:", int((h21&km2&(sc2>=70)).sum()), int((h21&km2&(sc2>=61)&(sc2<70)).sum()),
          "| 25-26:", int((h25&(w3_l2["score"]>=70)).sum()), int((h25&(w3_l2["score"]>=61)&(w3_l2["score"]<70)).sum()))
    if (h25 & (w3_l2["score"] >= 61)).any():
        print(" ", w3_l2.loc[h25 & (w3_l2["score"] >= 61), ["buy_date","code6","name","score","l2_c2_yield_elig","c2_yield_pen","net_ret"]].to_dict("records"))

df34 = d34["df_all"].copy(); sc34 = df34["base_sc"].to_numpy(float) - df34["f_T17_to_out"].to_numpy(float)
m34 = df34["bmask"].to_numpy(bool) & df34["can_buy"].to_numpy(bool) & (sc34 >= 90.0)
h37 = _h("F037", "t1_no_inst_hi_px", df34, "dt", "c6")
print("=== 3to4 S4.4 F037 ===")
print("Hits:", int((m34&h37&(df34["dt"]<"2025-01-01")).sum()), int((m34&h37&(df34["dt"]>="2025-01-01")&(df34["dt"]<"2026-01-01")).sum()), int((m34&h37&(df34["dt"]>="2026-01-01")).sum()))
print(df34.loc[m34 & h37, ["dt","c6","name","net_ret_080"]].assign(sc=sc34[m34 & h37]).to_dict("records"))

h23, t23 = d23["df_h"], d23["df_tf"]
mh23 = h23["bmask"].to_numpy(bool) & (h23["plate_sz"].to_numpy(int) < 15) & (h23["base_sc"].to_numpy(float) >= 90.0)
mt23 = t23["nonpsz_ok"].to_numpy(bool) & (t23["plate_sz"].to_numpy(int) < 15) & (t23["base_sc"].to_numpy(float) >= 90.0)
f36h, f36t = _h("F036", "t1_yizi_hot15", h23, "dt", "c6"), _h("F036", "t1_yizi_hot15", t23, "dt", "c6")
print("=== 2to3 F036 ===", int((mh23&f36h).sum()), int((mt23&f36t).sum()))
print("hist:", h23.loc[mh23 & f36h, ["dt","c6","name","base_sc","open_pct","plate_sz"]].to_dict("records"))
print("tf:", t23.loc[mt23 & f36t, ["dt","c6","name","base_sc","open_pct","plate_sz"]].to_dict("records"))
