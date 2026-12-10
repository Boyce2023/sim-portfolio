#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
from __future__ import annotations
import importlib.util, json, os, pickle, sys
from pathlib import Path
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
import numpy as np, pandas as pd

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
for p in ("sim-portfolio/factor_lab", "sim-portfolio/backtests_astock/rd_s44_marathon_20261209/wave5b_forward_mirror_audit",
          "sim-portfolio/backtests_astock/rd_s44_marathon_20261209/wave4a_s44_final_showdown",
          "sim-portfolio/backtests_astock/rd_s44_marathon_20261209/wave2a_10cm_ladder_ablation"):
    sys.path.insert(0, str(ROOT / p))
import _kit_core as kc, _w4a_builder as wb, _fm_pit_audit as pa, _fm_daybyday_engine as fe
import run_wave5b_audit as w5, step2b_9strat_swap_sim as s2b, step1_lo_factor_ablation as s1
from _s7b_common import S42_BUNDLE_PKL, TRIB_PKL

comp = wb.load_w4a_bundle()
raw_pit = pa.recompute_causal_sfc_tables()
cal_all = raw_pit["cal_all"]
prev_all = {cal_all[i]: cal_all[i - 1] for i in range(1, len(cal_all))}
enr = pa.enrich_missing_pit_features([
    comp["pack"]["d30_9"], comp["pack"]["d80_9"], pd.DataFrame(comp["o34_d"][0]),
    pd.DataFrame(comp["o34_d"][1]), pd.DataFrame(comp["o45_h"][0]), pd.DataFrame(comp["o45_h"][1]),
], prev_all, raw_pit["ice_3d_max"])
comp["pack"]["d30_9"], comp["pack"]["d80_9"] = enr[0], enr[1]
comp["o34_d"] = (enr[2].to_dict("records"), enr[3].to_dict("records"))
comp["o45_h"] = (enr[4].to_dict("records"), enr[5].to_dict("records"))

d12 = pickle.load(open(ROOT / "sim-portfolio/backtests_astock/rd_s44_marathon_20261209/wave2a_10cm_ladder_ablation/_cache/w2a_1to2_data.pkl", "rb"))
d23 = pickle.load(open(ROOT / "sim-portfolio/backtests_astock/rd_s44_marathon_20261209/wave2a_10cm_ladder_ablation/_cache/w2a_2to3_data.pkl", "rb"))
s42 = pickle.load(open(S42_BUNDLE_PKL, "rb"))
p_trib = pickle.load(open(TRIB_PKL, "rb"))
audit_tf = json.loads(s1.spl.w2.AUDIT_TF_JSON.read_text(encoding="utf-8"))
tf30_12 = {(str(x["buy_date"])[:10], str(x["code6"]).zfill(6)): x for x in s1.s4.build_tf_base_records(p_trib["tf_data_full"], audit_tf, fee_rt=0.0030).get("1to2", [])}
tf80_12 = {(str(x["buy_date"])[:10], str(x["code6"]).zfill(6)): float(x["net_ret"]) for x in s1.s4.build_tf_base_records(p_trib["tf_data_full"], audit_tf, fee_rt=0.0080).get("1to2", [])}

# Load F027 & F036
def _load_lu(fid, fn):
    sp = importlib.util.spec_from_file_location(f"p_{fid}", str(ROOT / "sim-portfolio/factor_lab/plugins" / fn))
    m = importlib.util.module_from_spec(sp); sp.loader.exec_module(m)
    sfc = kc.load_sfc(m.FACTOR_META.get("extra_sfc_cols", []))
    df_f = m.compute_sfc_factor(sfc)
    cols, dts, c6s = list(m.FACTOR_META["factor_cols"]), df_f["date"].tolist(), df_f["code6"].tolist()
    arrs = {c: df_f[c].tolist() for c in cols}
    return m, {(dts[i], c6s[i]): {c: arrs[c][i] for c in cols} for i in range(len(dts))}

m27, lu27 = _load_lu("F027", "f027_dormant_dredge_no_memory_veto.py")
m36, lu36 = _load_lu("F036", "f036_mkt_yizi_cnt_extreme_regime.py")

# Check F027 POS_+30 / POS_+45 on d12 exact adds/drops
hf, tf = d12["df_h"], d12["df_tf"]
sc_h0, sp_h0 = hf["score_active"].to_numpy(float), hf["sp_v"].to_numpy(float)
nt3_h0 = sc_h0 - hf["f_v18_t3"].to_numpy(float)
sc_t0, sp_t0 = tf["sc_kpl"].to_numpy(float), tf["sp_kpl"].to_numpy(float)
nt3_t0 = sc_t0 - tf["f_v18_t3"].to_numpy(float)
ev12_b = s1.eval_1to2_variant(d12, s42, p_trib, tf30_12, tf80_12, sc_h0, sp_h0, nt3_h0, sc_t0, sp_t0, nt3_t0)
pk12_b = ev12_b["_picked"]
bk12 = set(zip(pk12_b["dt"], pk12_b["c6"]))
for nm, dh in dict(m27.make_deltas_10cm("1to2", hf, "d2_dt", lu27)).items():
    if nm not in ("POS_+15", "POS_+30", "POS_+45"): continue
    dt_ = dict(m27.make_deltas_10cm("1to2", tf, "dt", lu27))[nm]
    ev = s1.eval_1to2_variant(d12, s42, p_trib, tf30_12, tf80_12, sc_h0 + dh, sp_h0, nt3_h0 + dh, sc_t0 + dt_, sp_t0, nt3_t0 + dt_)
    pk = ev["_picked"]; vk = set(zip(pk["dt"], pk["c6"]))
    print(f"F027 {nm}: n={len(pk)}, drop={sorted(bk12-vk)}, add={sorted(vk-bk12)}")
    for _, r in pk[pk.apply(lambda r: (r["dt"], r["c6"]) in (vk - bk12), axis=1)].iterrows():
        print("  ADD:", r["dt"], r["c6"], r["name"], round(float(r["_sc_use"]),1), round(float(r["net_ret_080"])*100,2))
    for _, r in pk12_b[pk12_b.apply(lambda r: (r["dt"], r["c6"]) in (bk12 - vk), axis=1)].iterrows():
        print("  DRP:", r["dt"], r["c6"], r["name"], round(float(r["_sc_use"]),1), round(float(r["net_ret_080"])*100,2))

# Check d23 BASE vs hist_lu coverage & 2to3 F036 adds/drops
h23, t23 = d23["df_h"], d23["df_tf"]
mh23 = h23["bmask"].to_numpy(bool) & (h23["plate_sz"].to_numpy(int) < 15) & (h23["base_sc"].to_numpy(float) >= 90.0)
miss_h23 = [(h23.at[i, "dt"], h23.at[i, "c6"]) for i in np.flatnonzero(mh23) if (h23.at[i, "dt"], h23.at[i, "c6"]) not in d23["hist_lu"] and (h23.at[i, "dt"], h23.at[i, "c6"]) not in d23["hist_sim_cache"]]
print("2to3 miss_h23 in BASE:", miss_h23)
mt23 = t23["nonpsz_ok"].to_numpy(bool) & (t23["plate_sz"].to_numpy(int) < 15) & (t23["base_sc"].to_numpy(float) >= 90.0)
miss_t23 = [(t23.at[i, "dt"], t23.at[i, "c6"]) for i in np.flatnonzero(mt23) if (t23.at[i, "dt"], t23.at[i, "c6"]) not in d23["tf30_23"] and (t23.at[i, "dt"], t23.at[i, "c6"]) not in d23["tf_sim_cache"]]
print("2to3 miss_t23 in BASE:", miss_t23)
