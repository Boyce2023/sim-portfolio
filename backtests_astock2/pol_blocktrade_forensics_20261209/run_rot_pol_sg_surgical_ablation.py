#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Surgical L4.8 backtest: DROP_ROT, ROT_NO_DEF (bank/util/trans/oil/agri), ROT_THR, ROT_SAME_2_5, SG_SAME_LE3, and combos with POL_GE2."""
from __future__ import annotations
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
import rolling_pit_bt_lib as rpit

DEF_SW1_5 = {"银行", "公用事业", "交通运输", "石油石化", "农林牧渔"}
DEF_SW1_2 = {"银行", "公用事业"}


def main() -> None:
    full_cut = c2.VLT_HI
    tm = pd.read_parquet(ROOT / "sim-portfolio/data/local_stock_theme_master.parquet", columns=["code6", "sw1"])
    sw1_map = dict(zip(tm["code6"].astype(str).str.zfill(6), tm["sw1"].astype(str)))

    (_, _, _), (f5a_ctx, _, _) = rb1.build_f5a_pair(full_cut, "full")
    qs_f = c2.build_fast_queue_static(f5a_ctx, full_cut)
    rc_f = f5a_ctx["b"]["rc0"]
    top_k = int(c2.FROZEN_FINAL_SPECS["T10_Lean4_Spread"]["cfg"].get("top_k", 999))
    sc0_f, tr0_f, br0_f, hd0_f, bun_f = s2m._load_bun(D1 / "_cache/attn_full.npz")
    ab_f = s3b.build_att_bundle(f5a_ctx, full_cut)

    sc_base = s2s.apply_stage2_scheme("S5_BRANCH_ABCDE_C", sc0_f, br0_f, bun_f, p_hot=0.0)
    sc_base[(br0_f == "PB") & (sc_base >= 95.0) & np.isfinite(ab_f["hn_clean"]) & (ab_f["hn_clean"] >= 10.0)] = -1e9

    df_b = f5a_ctx["b"]["df"]
    ds_arr = df_b["date"].astype(str).str[:10].to_numpy()
    c6_arr = df_b["code6"].astype(str).str.zfill(6).to_numpy()
    sw1_arr = np.array([sw1_map.get(c, "") for c in c6_arr], dtype=object)

    p95 = sc_base >= 95.0
    cnt_pol = pd.Series((p95 & (br0_f == "POL")).astype(np.int32)).groupby(ds_arr).transform("sum").to_numpy()
    cnt_rot = pd.Series((p95 & (br0_f == "ROT")).astype(np.int32)).groupby(ds_arr).transform("sum").to_numpy()
    cnt_sg = pd.Series((p95 & (br0_f == "SG")).astype(np.int32)).groupby(ds_arr).transform("sum").to_numpy()

    is_def5 = np.isin(sw1_arr, list(DEF_SW1_5))
    is_def2 = np.isin(sw1_arr, list(DEF_SW1_2))
    m_pol1 = (br0_f == "POL") & (cnt_pol < 2)
    m_rot = (br0_f == "ROT")
    m_sg4 = (br0_f == "SG") & (cnt_sg >= 4)

    # First print L48_BASE actual executed 82 trades breakdown by branch!
    r0, tr0_df, _ = evh.eval_full_l47(f5a_ctx, qs_f, sw1_map, full_cut, sc_base, tr0_f, br0_f, hd0_f, rc_f, top_k)
    print("=== L48_BASE 实盘 82 笔交易按分支贡献拆解 ===")
    for br, g in tr0_df.groupby("strat"):
        eq = (1.0 + g["ret"].to_numpy()).prod()
        print(f"  {br:<3}: 笔数={len(g):2d} | 均益={g['ret'].mean()*100:+6.2f}% | 中位={g['ret'].median()*100:+5.2f}% | 胜率={(g['ret']>0).mean()*100:4.1f}% | 复利贡献={eq:6.2f}x")
    print("  [其中 ROT 实盘交易明细]:")
    rot_tr = tr0_df[tr0_df["strat"] == "ROT"].copy()
    rot_tr["sw1"] = [sw1_map.get(str(c).zfill(6), "") for c in rot_tr["code"]]
    print(rot_tr[["signal_date", "entry_date", "code", "name", "sw1", "ret"]].to_string(index=False))

    specs = [
        ("L48_BASE", sc_base.copy(), None),
        ("DROP_ROT", np.where(m_rot, -1e9, sc_base), None),
        ("ROT_NO_DEF2_ROW", np.where(m_rot & is_def2, -1e9, sc_base), None),
        ("ROT_NO_DEF5_ROW", np.where(m_rot & is_def5, -1e9, sc_base), None),
        ("ROT_NO_DEF5_DAY", sc_base.copy(), DEF_SW1_5),
        ("ROT_THR_102", np.where(m_rot & (sc_base < 102.0), -1e9, sc_base), None),
        ("ROT_THR_105", np.where(m_rot & (sc_base < 105.0), -1e9, sc_base), None),
        ("ROT_SAME_2_5", np.where(m_rot & ((cnt_rot < 2) | (cnt_rot > 5)), -1e9, sc_base), None),
        ("SG_SAME_LE3", np.where(m_sg4, -1e9, sc_base), None),
        ("DROP_ROT+POL_GE2", np.where(m_rot | m_pol1, -1e9, sc_base), None),
        ("ROT_NODEF5+POL_GE2", np.where((m_rot & is_def5) | m_pol1, -1e9, sc_base), None),
        ("ROT_NODEF5_DAY+POL2", np.where(m_pol1, -1e9, sc_base), DEF_SW1_5),
        ("DROP_ROT+POL2+SG3", np.where(m_rot | m_pol1 | m_sg4, -1e9, sc_base), None),
        ("ROT_NODEF5+SG3", np.where((m_rot & is_def5) | m_sg4, -1e9, sc_base), None),
    ]
    print("\n=== 针对性手术回测汇总 ===")
    rows = []
    for nm, sc_m, extra_rot_veto in specs:
        if extra_rot_veto is None:
            r, tr_df, _ = evh.eval_full_l47(f5a_ctx, qs_f, sw1_map, full_cut, sc_m, tr0_f, br0_f, hd0_f, rc_f, top_k)
        else:
            # Custom whole-day veto when ROT #1 is in CONS_SW1 or extra_rot_veto
            veto_sw = set(rpit.CONS_SW1) | set(extra_rot_veto)
            vf = lambda top, vs=veto_sw: (str(top["branch"]) == "ROT") and (sw1_map.get(str(top["code"]).zfill(6), "") in vs)
            qd = c2.build_queue_fast(qs_f, sc_m, tr0_f, br0_f, hd0_f, rc_f, 95.0, top_k=top_k)
            sim = rpit.run_l47_sim_h4(f5a_ctx, qd, c2.IS_LO, full_cut, 30.0, 95.0, vf, None)
            sim120 = rpit.run_l47_sim_h4(f5a_ctx, qd, c2.IS_LO, full_cut, 120.0, 95.0, vf, None)
            tr_df = sim["trades"].reset_index(drop=True)
            t_dev = tr_df[tr_df["entry_date"].astype(str) <= "2025-12-31"]
            t_26 = tr_df[tr_df["entry_date"].astype(str) >= "2026-01-01"]
            t_vlt = tr_df[tr_df["entry_date"].astype(str) >= "2025-05-15"]
            r = {
                "DEV5Y_30x": float((1.0 + t_dev["ret"].to_numpy()).prod()) if len(t_dev) else 1.0,
                "Z25_30x": float((1.0 + tr_df[(tr_df["entry_date"].astype(str) >= "2025-05-15") & (tr_df["entry_date"].astype(str) <= "2025-12-31")]["ret"].to_numpy()).prod()),
                "OOS26_30x": float((1.0 + t_26["ret"].to_numpy()).prod()) if len(t_26) else 1.0,
                "VLT_30x": float((1.0 + t_vlt["ret"].to_numpy()).prod()) if len(t_vlt) else 1.0,
                "FULL_30x": float(sim["mult"]),
                "FULL_120x": float(sim120["mult"]),
                "FULL_mdd": float(sim["mdd"]) * 100.0,
                "FULL_cal": float(sim.get("calmar", 0.0)),
                "EW_FULL_30x": np.nan, "EW_DEV5Y_30x": np.nan, "EW_OOS26_30x": np.nan, "EW_VLT_30x": np.nan,
            }
        print(f"{nm:<20} | nTr={len(tr_df):2d} | DEV={r['DEV5Y_30x']:6.2f}x | 26={r['OOS26_30x']:4.2f}x(VLT {r['VLT_30x']:4.2f}x) | FULL={r['FULL_30x']:7.2f}x(120={r['FULL_120x']:6.2f}x,MDD={r['FULL_mdd']:6.2f}%,Cal={r['FULL_cal']:4.2f}) | EW={r['EW_FULL_30x']:5.2f}x(VLT={r['EW_VLT_30x']:4.2f}x)")
        rows.append({"spec": nm, "n_trades": len(tr_df), **r})
    pd.DataFrame(rows).to_csv(OUT / "rot_pol_sg_surgical_ablation.csv", index=False)


if __name__ == "__main__":
    main()
