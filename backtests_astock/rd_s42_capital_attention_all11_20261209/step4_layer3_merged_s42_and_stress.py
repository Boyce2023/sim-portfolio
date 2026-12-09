#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step4_layer3_merged_s42_and_stress.py — Exact S4.2 F2c_KeepZT single-slot merged showdown, uniform control, ablation & plateau."""
from __future__ import annotations
import os, pickle, sys, time
from pathlib import Path
import numpy as np
import pandas as pd

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
OUT_DIR = Path(__file__).resolve().parent
C_DIR = SIM / "backtests_astock/rd_s41_11strat_collision_matrix_20261204"
YF_DIR = SIM / "backtests_astock/rd_s4_20cm_yield0925_fusion_20261204"
for p in (C_DIR, YF_DIR, OUT_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import _yf_data_lib as ydl  # noqa: E402
import step2b_9strat_swap_sim as s2b  # noqa: E402

# Live S4.2 priority (4to5 promoted before 1to2 per Section 11)
S42_PRIO = {
    "s_3to4": 1.0, "s_high": 2.0, "s_2to3": 4.0, "s_4to5": 4.5, "s_1to2": 5.0,
    "s_fangong": 12.0, "s_20cm_l4_v11": 13.0, "s_20cm_l2_inst": 13.0, "s_20cm_l1_lowopen": 13.0,
}


def attach_att_to_s41(df_in: pd.DataFrame, att_df: pd.DataFrame) -> pd.DataFrame:
    d = df_in.copy()
    d["buy_date"] = d["buy_date"].astype(str).str[:10]
    d["code6"] = d["code6"].astype(str).str.zfill(6)
    d["_key_st"] = d["sid"].astype(str)
    cols = ["strategy", "buy_date", "code6", "zsxq_win", "zsxq_gap_any", "zsxq_cnt30_any", "zsxq_cnt30_foc",
            "brok_gap", "brok_cnt90", "brok_orgs90", "lhb_cnt60", "lhb_inst_cnt60", "lhb_inst_net60_yi",
            "zt_cnt_60d", "fund_cnt", "fund_cnt_qoq", "top50_pm_cnt", "hn_chg_pct", "hn_consec2_dec",
            "bt_inst_buy_30d", "bt_deepdisc_noinst_60d", "sv_cnt_30d", "sv_org_60d", "sv_cnt_90d", "rzye_chg20"]
    am = att_df[cols].drop_duplicates(["strategy", "buy_date", "code6"])
    m = d.merge(am, left_on=["_key_st", "buy_date", "code6"], right_on=["strategy", "buy_date", "code6"], how="left", suffixes=("", "_att"))
    return m.drop(columns=["_key_st", "strategy_att"], errors="ignore")


def apply_scheme(df: pd.DataFrame, sid: str, p_sv: float = 20.0, p_qoq: float = 5.0, p_rz: float = 0.10) -> pd.DataFrame:
    d = df.copy()
    if sid == "M0_LIVE_BASE":
        return d
    sc = d["score"].astype(float).to_numpy(copy=True)
    st = d["sid"].astype(str).to_numpy()
    zw = d["zsxq_win"].fillna(0).to_numpy() == 1
    sil = zw & ((d["zsxq_gap_any"].fillna(9999).to_numpy() > 14) | (d["zsxq_cnt30_any"].fillna(0).to_numpy() < 3))
    b0 = d["brok_cnt90"].fillna(0).to_numpy() == 0
    bo2 = d["brok_orgs90"].fillna(0).to_numpy() >= 2
    lhbi = d["lhb_inst_cnt60"].fillna(0).to_numpy() >= 1
    pm = d["top50_pm_cnt"].fillna(0).to_numpy() >= 1
    hns = d["hn_chg_pct"].fillna(0.0).to_numpy() >= 10.0
    bti = d["bt_inst_buy_30d"].fillna(0).to_numpy() == 1
    sv20 = d["sv_org_60d"].fillna(0).to_numpy() >= p_sv
    fqoq = d["fund_cnt_qoq"].fillna(0.0).to_numpy() >= p_qoq
    rz10 = d["rzye_chg20"].fillna(0.0).to_numpy() >= p_rz
    keep = np.ones(len(d), dtype=bool)

    if sid == "M1_UNIFORM_A2_L48_COPY":
        # Blind copy-paste of astock2 L4.8 onto all S4.2 strategies
        sc += np.where(sil, -5.0, 0.0) + np.where(b0, -3.0, 0.0) + np.where(lhbi, 3.0, 0.0) + np.where(pm, 3.0, 0.0) + np.where(bti, -5.0, 0.0)
        keep &= ~hns
    elif sid == "M2_PURE_RANK_ONLY":
        # Zero cash forcing: pure intra-day rank swaps on multi-candidate 20cm legs
        sc[(st == "s_20cm_l2_inst") & (hns | bo2)] -= 5.0
        sc[(st == "s_20cm_l1_lowopen") & lhbi] -= 5.0
        sc[(st == "s_20cm_l4_v11") & hns] -= 5.0
    elif sid == "M3a_2to3_SV20":
        keep &= ~((st == "s_2to3") & sv20)
    elif sid == "M3b_L2_FundQoQ":
        keep &= ~((st == "s_20cm_l2_inst") & fqoq)
    elif sid == "M3b_L2_FundQoQ_RANK":
        sc[(st == "s_20cm_l2_inst") & fqoq] -= 6.0
    elif sid == "M3c_L1_RZ10":
        keep &= ~((st == "s_20cm_l1_lowopen") & rz10)
    elif sid == "M3c_L1_RZ10_RANK":
        sc[(st == "s_20cm_l1_lowopen") & rz10] -= 6.0
    elif sid == "M3d_20cm_DualAntiCrowd":
        keep &= ~((st == "s_20cm_l2_inst") & fqoq)
        keep &= ~((st == "s_20cm_l1_lowopen") & rz10)
    elif sid == "M4_CLEAN_3AVOID":
        keep &= ~((st == "s_2to3") & sv20)
        keep &= ~((st == "s_20cm_l2_inst") & fqoq)
        keep &= ~((st == "s_20cm_l1_lowopen") & rz10)
    elif sid == "M4b_3AVOID_PLUS_RANK":
        keep &= ~((st == "s_2to3") & sv20)
        keep &= ~((st == "s_20cm_l2_inst") & fqoq)
        keep &= ~((st == "s_20cm_l1_lowopen") & rz10)
        sc[(st == "s_20cm_l2_inst") & (hns | bo2)] -= 5.0
        sc[(st == "s_20cm_l1_lowopen") & lhbi] -= 5.0
        sc[(st == "s_20cm_l4_v11") & hns] -= 5.0
    elif sid == "M5_20cm_RANK_AND_ZSXQ":
        sc[(st == "s_20cm_l1_lowopen") & sil] -= 5.0
        sc[(st == "s_20cm_l4_v11") & sil] -= 5.0
        sc[(st == "s_20cm_l2_inst") & (hns | bo2)] -= 5.0
        sc[(st == "s_20cm_l1_lowopen") & lhbi] -= 5.0
    d["score"] = sc
    return d[keep].reset_index(drop=True)


def summarize_sim(res30: dict, res80: dict, lo: str, hi: str) -> dict:
    cal = res30["cal"]
    m = (cal >= lo) & (cal <= hi)
    dr30, dr80, c3 = res30["dr"][m], res80["dr"][m], res30["c300"][m]
    nav30 = np.cumprod(1.0 + dr30)
    nav80 = np.cumprod(1.0 + dr80)
    pk30 = np.maximum.accumulate(np.concatenate([[1.0], nav30]))[1:]
    mdd = float(np.min(nav30 / pk30 - 1.0) * 100.0) if len(nav30) else 0.0
    tdf = res30["tdf"]
    ts = tdf[(tdf["buy_date"] >= lo) & (tdf["buy_date"] <= hi)] if not tdf.empty else tdf
    r_tr = ts["net_ret"].to_numpy(float) if not ts.empty else np.array([])
    if len(r_tr) > 3:
        ex3 = float(np.prod(1.0 + np.sort(r_tr)[:-3]))
    else:
        ex3 = float(nav30[-1]) if len(nav30) else 1.0
    c3_x = float(np.prod(1.0 + c3)) if len(c3) else 1.0
    yrs = max(len(dr30) / 242.0, 0.25)
    cagr = (float(nav30[-1]) ** (1.0 / yrs) - 1.0) * 100.0 if len(nav30) else 0.0
    calmar = cagr / max(abs(mdd), 1.0)
    return {
        "n": int(len(r_tr)), "x30": round(float(nav30[-1]), 2), "x80": round(float(nav80[-1]), 2),
        "ex3": round(ex3, 2), "mdd": round(mdd, 2), "cal": round(calmar, 2),
        "wr": round(float((r_tr > 0).mean() * 100.0), 1) if len(r_tr) else 0.0,
        "avg": round(float(r_tr.mean() * 100.0), 2) if len(r_tr) else 0.0,
        "c3x": round(c3_x, 3), "ex300_x": round(float(nav30[-1]) - c3_x, 2),
    }


def main() -> None:
    t0 = time.time()
    assets = ydl.load_all_assets()
    bundle = pickle.load(open(C_DIR / "_cache/s41_11strat_datasets.pkl", "rb"))
    att = pd.read_parquet(OUT_DIR / "unified_all11_attention_pit_full.parquet")
    df30_0 = attach_att_to_s41(bundle["df30_9"], att)
    df80_0 = attach_att_to_s41(bundle["df80_9"], att)
    rank_fn = s2b.make_custom_rank_key(S42_PRIO, "s4_default", None)

    schemes = [
        "M0_LIVE_BASE", "M1_UNIFORM_A2_L48_COPY", "M2_PURE_RANK_ONLY",
        "M3a_2to3_SV20", "M3b_L2_FundQoQ", "M3b_L2_FundQoQ_RANK",
        "M3c_L1_RZ10", "M3c_L1_RZ10_RANK", "M3d_20cm_DualAntiCrowd",
        "M4_CLEAN_3AVOID", "M4b_3AVOID_PLUS_RANK", "M5_20cm_RANK_AND_ZSXQ",
    ]
    rows, sim_cache = [], {}
    print("=== LAYER 3: 精确 S4.2 F2c_KeepZT 纯单仓合体总对比 (2025-02-13 至 2026-12-03) ===")
    for sid in schemes:
        d30 = apply_scheme(df30_0, sid); d80 = apply_scheme(df80_0, sid)
        r30, r80 = s2b.run_9strat_slot_sim(assets, d30, d80, rank_fn, lo_dt="2025-02-13", hi_dt="2026-12-03")
        sim_cache[sid] = r30
        s25 = summarize_sim(r30, r80, "2025-02-13", "2025-12-31")
        s26 = summarize_sim(r30, r80, "2026-01-01", "2026-12-03")
        sall = summarize_sim(r30, r80, "2025-02-13", "2026-12-03")
        rows.append({
            "sid": sid, "d25_n": s25["n"], "d25_x30": s25["x30"], "d25_x80": s25["x80"], "d25_mdd": s25["mdd"], "d25_wr": s25["wr"],
            "o26_n": s26["n"], "o26_x30": s26["x30"], "o26_x80": s26["x80"], "o26_ex3": s26["ex3"], "o26_mdd": s26["mdd"], "o26_wr": s26["wr"],
            "f2y_n": sall["n"], "f2y_x30": sall["x30"], "f2y_x80": sall["x80"], "f2y_ex3": sall["ex3"], "f2y_mdd": sall["mdd"], "f2y_cal": sall["cal"], "f2y_wr": sall["wr"],
        })
        print(f"  {sid:24s} | DEV25({s25['n']:3d}): {s25['x30']:6.2f}x/{s25['x80']:6.2f}x(mdd{s25['mdd']:6.1f}%) | "
              f"OOS26({s26['n']:3d}): {s26['x30']:6.2f}x/{s26['x80']:6.2f}x(ex3={s26['ex3']:5.2f}x mdd{s26['mdd']:6.1f}% wr{s26['wr']:4.1f}%) | "
              f"2Y: {sall['x30']:8.1f}x/{sall['x80']:8.1f}x mdd{sall['mdd']:6.1f}% cal={sall['cal']:5.1f}")
    pd.DataFrame(rows).to_csv(OUT_DIR / "layer3_s42_merged_results.csv", index=False)

    # Parameter plateau for M3a, M3b, M3c
    print("\n=== 参数高原检验 (逐项敏感度) ===")
    p_rows = []
    for tag, sid, kw_list in [
        ("2to3_SV", "M3a_2to3_SV20", [{"p_sv": v} for v in (10, 15, 20, 30, 50)]),
        ("L2_QoQ", "M3b_L2_FundQoQ", [{"p_qoq": v} for v in (1, 3, 5, 8, 10)]),
        ("L1_RZ", "M3c_L1_RZ10", [{"p_rz": v} for v in (0.05, 0.08, 0.10, 0.12, 0.15)]),
    ]:
        for kw in kw_list:
            d30 = apply_scheme(df30_0, sid, **kw); d80 = apply_scheme(df80_0, sid, **kw)
            r30, r80 = s2b.run_9strat_slot_sim(assets, d30, d80, rank_fn, lo_dt="2025-02-13", hi_dt="2026-12-03")
            s25 = summarize_sim(r30, r80, "2025-02-13", "2025-12-31")
            s26 = summarize_sim(r30, r80, "2026-01-01", "2026-12-03")
            sall = summarize_sim(r30, r80, "2025-02-13", "2026-12-03")
            p_rows.append({"grp": tag, "param": str(kw), "d25_x80": s25["x80"], "o26_x80": s26["x80"], "o26_mdd": s26["mdd"], "f2y_x80": sall["x80"], "f2y_mdd": sall["mdd"]})
            print(f"  {tag:8s} {str(kw):16s} | DEV25_80={s25['x80']:6.2f}x | OOS26_80={s26['x80']:6.2f}x(mdd{s26['mdd']:5.1f}%) | 2Y_80={sall['x80']:8.1f}x")
    pd.DataFrame(p_rows).to_csv(OUT_DIR / "layer3_s42_plateau.csv", index=False)

    # Trade-by-trade diff for key winners vs M0_LIVE_BASE
    base_t = sim_cache["M0_LIVE_BASE"]["tdf"][["buy_date", "sid", "code6", "name", "net_ret"]].copy()
    base_keys = {(r.buy_date, r.sid, r.code6): (r.name, round(r.net_ret * 100, 2)) for r in base_t.itertuples(index=False)}
    diff_rows = []
    for sid in ("M2_PURE_RANK_ONLY", "M3a_2to3_SV20", "M3b_L2_FundQoQ", "M3c_L1_RZ10", "M4_CLEAN_3AVOID", "M4b_3AVOID_PLUS_RANK"):
        mt = sim_cache[sid]["tdf"][["buy_date", "sid", "code6", "name", "net_ret"]].copy()
        m_keys = {(r.buy_date, r.sid, r.code6): (r.name, round(r.net_ret * 100, 2)) for r in mt.itertuples(index=False)}
        dropped = sorted(set(base_keys) - set(m_keys))
        added = sorted(set(m_keys) - set(base_keys))
        print(f"\n--- [{sid}] 单仓换票明细: 剔除={len(dropped)} 笔 (均={np.mean([base_keys[k][1] for k in dropped]) if dropped else 0:+.2f}%), 新增={len(added)} 笔 (均={np.mean([m_keys[k][1] for k in added]) if added else 0:+.2f}%) ---")
        for k in dropped[:12]:
            diff_rows.append({"scheme": sid, "act": "DROP", "buy_date": k[0], "sid": k[1], "code6": k[2], "name": base_keys[k][0], "ret_pct": base_keys[k][1]})
            print(f"    DROP {k[0]} {k[1]:14s} {k[2]}{base_keys[k][0]} ({base_keys[k][1]:+.2f}%)")
        for k in added[:12]:
            diff_rows.append({"scheme": sid, "act": "ADD", "buy_date": k[0], "sid": k[1], "code6": k[2], "name": m_keys[k][0], "ret_pct": m_keys[k][1]})
            print(f"    ADD  {k[0]} {k[1]:14s} {k[2]}{m_keys[k][0]} ({m_keys[k][1]:+.2f}%)")
    pd.DataFrame(diff_rows).to_csv(OUT_DIR / "layer3_s42_trade_diffs.csv", index=False)
    print(f"\nAll done in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
