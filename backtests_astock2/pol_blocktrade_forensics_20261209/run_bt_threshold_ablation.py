#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Test exact L4.8 grand merge variants: No-BT vs Counterparty/Size/Discount BT rules + exact trade diff."""
import os, sys
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"
from pathlib import Path
import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION"

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
D1 = ROOT / "sim-portfolio/backtests_astock2/l47_attention_split_and_merged_20261209"
D2 = ROOT / "sim-portfolio/backtests_astock2/l47_new_attention_3src_20261209"
SEESAW = ROOT / "sim-portfolio/backtests_astock2/seesaw_b_end_joint_20261209"
OUT = ROOT / "sim-portfolio/backtests_astock2/pol_blocktrade_forensics_20261209"
for p in (str(D1), str(D2), str(SEESAW)):
    if p not in sys.path:
        sys.path.insert(0, p)

import eval_l47_helpers as evh
import stage2_schemes as s2s
import step2_stage2_merged_l47 as s2m
import run_block1_l47_joint as rb1
import l47_common as c2
import step3_branch_solo_and_joint_ablation as s3b
import attention_pit_lib as apl

def build_bt_detail_grid(ctx, cutoff):
    df = ctx["b"]["df"]
    n = len(df)
    ds = df["date"].astype(str).str[:10].to_numpy()
    c6 = df["code6"].astype(str).str.zfill(6).to_numpy()
    m_w = (ctx["b"]["sc0"] >= 75.0)
    idx_w = np.flatnonzero(m_w).astype(np.int32)

    sf_pq = pd.read_parquet(apl.SF_PQ, columns=["date", "code6", "real_free_mcap_yi", "float_mv_yi"], filters=[("date", "<=", cutoff)])
    sf_pq["date"] = sf_pq["date"].astype(str).str[:10]
    sf_pq["code6"] = sf_pq["code6"].astype(str).str[:6].str.zfill(6)
    m_rf = pd.DataFrame({"date": ds[idx_w], "code6": c6[idx_w]}).merge(sf_pq.drop_duplicates(["date", "code6"]), on=["date", "code6"], how="left")
    rfm = np.full(n, 50.0, dtype=np.float32)
    r_v = pd.to_numeric(m_rf["real_free_mcap_yi"], errors="coerce").to_numpy(np.float32)
    f_v = pd.to_numeric(m_rf["float_mv_yi"], errors="coerce").to_numpy(np.float32)
    rfm[idx_w] = np.where(np.isfinite(r_v) & (r_v >= 1.0), r_v, np.where(np.isfinite(f_v), f_v, 50.0))

    bt = pd.read_parquet(ROOT / "sim-portfolio/data/attention_pit/block_trade_pit_2021_2026.parquet")
    bt = bt[bt["pit_avail_date"] <= cutoff].copy()
    bt["td"] = pd.to_datetime(bt["trade_date"]).map(pd.Timestamp.toordinal)
    bt["c6"] = bt["code6"].astype(str).str.zfill(6)
    grp = {c: g.sort_values("td") for c, g in bt.groupby("c6")}

    inst_min_disc = np.full(n, np.nan, dtype=np.float32)
    oi_rfm_pct = np.zeros(n, dtype=np.float32)
    oi_min_disc = np.full(n, np.nan, dtype=np.float32)
    oi_any = np.zeros(n, dtype=np.int8)
    for i in idx_w:
        g = grp.get(c6[i])
        if g is None: continue
        d0 = pd.Timestamp(ds[i]).toordinal()
        sub = g[(g["td"] <= d0) & (g["td"] >= d0 - 30)]
        if len(sub) == 0: continue
        ins = sub[sub["is_inst_buyer"] == True]
        if len(ins):
            inst_min_disc[i] = float(ins["premium_ratio"].min()) * 100.0
        oi = sub[(sub["is_inst_buyer"] == True) & (sub["is_inst_seller"] == False)]
        if len(oi):
            oi_any[i] = 1
            oi_rfm_pct[i] = float(oi["deal_amt_yuan"].sum()) / 1e8 / max(float(rfm[i]), 1.0) * 100.0
            oi_min_disc[i] = float(oi["premium_ratio"].min()) * 100.0
    return {"inst_min_disc": inst_min_disc, "oi_rfm_pct": oi_rfm_pct, "oi_min_disc": oi_min_disc, "oi_any": oi_any}

def apply_mode(mode, sc0, br0, bun, ab, det):
    sc = s2s.apply_stage2_scheme("S5_BRANCH_ABCDE_C", sc0, br0, bun, p_hot=0.0)
    elig = sc >= 95.0
    is_pol = (br0 == "POL") & elig
    is_pb = (br0 == "PB") & elig
    hn10 = np.isfinite(ab["hn_clean"]) & (ab["hn_clean"] >= 10.0)
    sc[is_pb & hn10] = -1e9
    if mode == "S5_HNVETO_NOBT":
        return sc
    rfm_pct = np.where(np.isfinite(ab["bt_inst_rfm_pct_30d"]), ab["bt_inst_rfm_pct_30d"], 0.0)
    inst_d5 = np.isfinite(det["inst_min_disc"]) & (det["inst_min_disc"] <= -5.0)
    oi_pct = det["oi_rfm_pct"]
    oi_d5 = np.isfinite(det["oi_min_disc"]) & (det["oi_min_disc"] <= -5.0)
    oi_any = det["oi_any"] == 1
    if mode == "BT_ANY_5U":
        m = is_pol & (ab["bt_inst_buy_30d"] == 1)
    elif mode == "BT_OI_ANY_5U":
        m = is_pol & oi_any
    elif mode == "BT_INST_DEEP5_5U":
        m = is_pol & inst_d5
    elif mode == "BT_OI_DEEP5_5U":
        m = is_pol & oi_d5
    elif mode == "BT_RFM03_5U":
        m = is_pol & (rfm_pct >= 0.3)
    elif mode == "BT_RFM05_5U":
        m = is_pol & (rfm_pct >= 0.5)
    elif mode == "BT_RFM10_5U":
        m = is_pol & (rfm_pct >= 1.0)
    elif mode == "BT_RFM03_OR_DEEP5":
        m = is_pol & ((rfm_pct >= 0.3) | inst_d5)
    elif mode == "BT_RFM05_OR_DEEP5":
        m = is_pol & ((rfm_pct >= 0.5) | inst_d5)
    elif mode == "BT_OI_03_OR_DEEP5":
        m = is_pol & ((oi_pct >= 0.3) | oi_d5)
    elif mode == "BT_OI_05_OR_DEEP5":
        m = is_pol & ((oi_pct >= 0.5) | oi_d5)
    sc[m] -= 5.0
    return sc

def main():
    full_cut = c2.VLT_HI
    tm = pd.read_parquet(ROOT / "sim-portfolio/data/local_stock_theme_master.parquet", columns=["code6", "sw1"])
    sw1_map = dict(zip(tm["code6"].astype(str).str.zfill(6), tm["sw1"].astype(str)))

    (_, _, _), (f5a_ctx, _, _) = rb1.build_f5a_pair(full_cut, "full")
    qs_f = c2.build_fast_queue_static(f5a_ctx, full_cut)
    rc_f = f5a_ctx["b"]["rc0"]
    top_k = int(c2.FROZEN_FINAL_SPECS["T10_Lean4_Spread"]["cfg"].get("top_k", 999))
    sc0_f, tr0_f, br0_f, hd0_f, bun_f = s2m._load_bun(D1 / "_cache/attn_full.npz")
    ab_f = s3b.build_att_bundle(f5a_ctx, full_cut)
    det_f = build_bt_detail_grid(f5a_ctx, full_cut)

    modes = [
        "S5_HNVETO_NOBT", "BT_ANY_5U", "BT_OI_ANY_5U",
        "BT_INST_DEEP5_5U", "BT_OI_DEEP5_5U",
        "BT_RFM03_5U", "BT_RFM05_5U", "BT_RFM10_5U",
        "BT_RFM03_OR_DEEP5", "BT_RFM05_OR_DEEP5",
        "BT_OI_03_OR_DEEP5", "BT_OI_05_OR_DEEP5",
    ]
    rows, tr_map = [], {}
    for m in modes:
        sc_m = apply_mode(m, sc0_f, br0_f, bun_f, ab_f, det_f)
        r, tr_df, _ = evh.eval_full_l47(f5a_ctx, qs_f, sw1_map, full_cut, sc_m, tr0_f, br0_f, hd0_f, rc_f, top_k)
        tr_map[m] = tr_df
        print(f"{m:<18} | DEV={r['DEV5Y_30x']:6.2f}x | Z25={r['Z25_30x']:5.2f}x(EW {r['EW_Z25_30x']:4.2f}x) | 26={r['OOS26_30x']:4.2f}x(VLT {r['VLT_30x']:4.2f}x) | FULL={r['FULL_30x']:7.2f}x(120={r['FULL_120x']:6.2f}x,Cal={r['FULL_cal']:4.2f}) | EW_FULL={r['EW_FULL_30x']:5.2f}x(DEV={r['EW_DEV5Y_30x']:5.2f}x,VLT={r['EW_VLT_30x']:4.2f}x)")
        rows.append({"mode": m, **r})
    pd.DataFrame(rows).to_csv(OUT / "bt_threshold_ablation.csv", index=False)

    # Trade-by-trade diff: S5_HNVETO_NOBT vs BT_ANY_5U, and vs BT_OI_DEEP5_5U / BT_OI_03_OR_DEEP5
    base = tr_map["S5_HNVETO_NOBT"].copy()
    for cmp_m in ("BT_ANY_5U", "BT_OI_DEEP5_5U", "BT_OI_03_OR_DEEP5", "BT_RFM03_OR_DEEP5"):
        alt = tr_map[cmp_m].copy()
        bk = set(zip(base["entry_date"].astype(str), base["code6"].astype(str)))
        ak = set(zip(alt["entry_date"].astype(str), alt["code6"].astype(str)))
        rem = base[[((str(d), str(c)) not in ak) for d, c in zip(base["entry_date"], base["code6"])]]
        add = alt[[((str(d), str(c)) not in bk) for d, c in zip(alt["entry_date"], alt["code6"])]]
        print(f"\n=== TRADE DIFF: NOBT vs {cmp_m} (removed={len(rem)}, added={len(add)}) ===")
        if len(rem):
            print("  REMOVED from NOBT:")
            print(rem[["entry_date", "exit_date", "code6", "branch", "ret_net_30bps"]].to_string(index=False))
        if len(add):
            print("  ADDED in " + cmp_m + ":")
            print(add[["entry_date", "exit_date", "code6", "branch", "ret_net_30bps"]].to_string(index=False))

if __name__ == "__main__":
    main()
