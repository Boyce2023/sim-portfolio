#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""04_inspect_and_finalize_data.py — Fix Arch7 2-slot stripCasc vs Arch7a, refresh Live-4, dump exact T9b path."""
from __future__ import annotations

import importlib, json, os, pickle, sys
from pathlib import Path

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd

CUR = Path(__file__).resolve().parent
SIM = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio")
RD_V3 = SIM / "backtests_astock/rd_subacct_v3_opt_20261214"
for _p in (CUR, SIM / "backtests_astock/rd_subacct_v3_opt_20261214/track4_v3_critic", SIM / "backtests_astock/rd_lingering_dragon_repeat_20261214/w3_integration"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from _w3_joint_eval import load_track1_fast_ctx  # noqa: E402
from _t2_yield_data import load_universal_stk_map  # noqa: E402
from s5_tier2_uncond_yield_engine import prepare_tier2_candidates  # noqa: E402
from run_stage2_full_showdown import _norm_tr  # noqa: E402
from _w4d_eval_engine import strip_luck_vs_base  # noqa: E402

m02 = importlib.import_module("02_build_live4_table")


def main() -> None:
    ctx = load_track1_fast_ctx()
    cache, base = ctx["cache"], ctx["base"]
    rp, prev_all = base["raw_pit"], base["prev_all"]
    cal_h, cal_l = cache["cal_h"], cache["cal_l"]
    v2_base, v3_base = cache["v2_p13"], cache["v3_clean"]

    plus_cache = pickle.load(open(CUR / "w4d_s5_plus_cache.pkl", "rb"))
    v2_pa, v3_pa = plus_cache["v2_plus_a"], plus_cache["v3_plus_a"]
    v2_pb, v3_pb = plus_cache["v2_plus_b"], plus_cache["v3_plus_b"]
    mc = pickle.load(open(CUR / "w4d_master_cache.pkl", "rb"))
    stored = mc["stored"]

    abn = _norm_tr(RD_V3 / "track2_abn_m5b/abn_combo/opt_trades.parquet")
    t2_abn = prepare_tier2_candidates(abn, "Abn_1s", prev_all, rp["mkt_amt_t"], rp["ice_3d_max"], min_amt_t=1.3, sub_prio=0.0)
    stk_map = load_universal_stk_map(set(abn["code6"]), min_date="2021-01-01")

    # Fix Arch7 stripCasc relative to Arch7a_Pure_2Slot_Base (2-slot vs 2-slot)
    df_mat = pd.read_csv(CUR / "w4d_arch_showdown_matrix.csv")
    b2_tdf = stored["Arch7a_Pure_2Slot_Base"]["tdf2"]
    b3_tdf = stored["Arch7a_Pure_2Slot_Base"]["tdf3"]
    for aid, v2_d, v3_d, t2_d, ym in [
        ("Arch7a_Pure_2Slot_Base", v2_base, v3_base, None, "no_yield"),
        ("Arch7b_Pure_2Slot_T9a", v2_pa, v3_pa, None, "no_yield"),
        ("Arch7c_Pure_2Slot_T9b", v2_pb, v3_pb, None, "no_yield"),
        ("Arch7d_Pure_2Slot_T9a_Gold_pA", v2_pa, v3_pa, t2_abn, "plan_A"),
    ]:
        st2 = strip_luck_vs_base(base["assets"], v2_base, b2_tdf, v2_d, t2_d, stored[aid]["res2"], stk_map, ctx["rk_h"], cal_h, prev_all, rp["hs300_map"], 120.0, ym, 2)
        st3 = strip_luck_vs_base(base["assets"], v3_base, b3_tdf, v3_d, t2_d, stored[aid]["res3"], stk_map, ctx["rk_l"], cal_l, prev_all, rp["hs300_map"], 120.0, ym, 2, zdjk_fn=base["zdjk_fn"], apply_u1_zdjk=True, mkt_amt_map=rp["mkt_amt_t"])
        m = df_mat["arch_id"] == aid
        df_mat.loc[m, "M2_stripCasc_120x"] = st2["stripCasc_120x"]
        df_mat.loc[m, "M2_casc_n"] = st2["casc_n"]
        df_mat.loc[m, "M3_stripCasc_120x"] = st3["stripCasc_120x"]
        df_mat.loc[m, "M3_casc_n"] = st3["casc_n"]
        df_mat.loc[m, "M3_stripAdd1_120x"] = st3["stripAddTop1_120x"]
        df_mat.loc[m, "M3_stripAdd3_120x"] = st3["stripAddTop3_120x"]
    df_mat.to_csv(CUR / "w4d_arch_showdown_matrix.csv", index=False)

    # Refresh Live-4 using Arch1a_S5_T9a_L2M30
    raw_peers = m02._build_raw_peer_pools()
    tdf_t9a = pd.concat([stored["Arch1a_S5_T9a_L2M30"]["tdf2"], stored["Arch1a_S5_T9a_L2M30"]["tdf3"]], ignore_index=True).sort_values(["buy_date", "code6"])
    tdf_t9a["ret80"] = (1.0 + tdf_t9a["net_ret"].to_numpy(float)) / 0.988 * 0.992 - 1.0
    rows_l4 = []
    for sid, (grp, pr, vd, sw_s, red_s) in m02.MAIN_META.items():
        if sid == "s_high":
            vd = "KEEP_ACTIVE_TRIM_6F(T9a)"
            sw_s = "全量能全天候(T9a删f_kpl_theme/f_top_locked+4死因子; 保留f_n_zt护26-09-28防线)"
        sub = tdf_t9a[tdf_t9a["sid"] == sid].sort_values(["buy_date", "code6"]).tail(25)
        r80 = sub["ret80"].to_numpy(float)
        dts = sub["buy_date"].to_numpy()
        rp_df = raw_peers[sid]
        rp_w = rp_df[(rp_df["date"] >= str(dts[0])[:10]) & (rp_df["date"] <= str(dts[-1])[:10])]
        raw_avg = float(rp_w["raw_ret80"].mean() * 100.0) if not rp_w.empty else 0.0
        rows_l4.append(m02._calc_live4_row(sid, grp, pr, vd, sw_s, red_s, r80, dts, raw_avg, scope_note="T9a+L2M30实成近25笔(不足全取)", extra_excess_note="对比同期同板未过滤原始池T+1收盘"))
    for sid, (grp, pr, vd, sw_s, red_s, rel_dir, n_sl) in m02.SUB_META.items():
        tr = _norm_tr(RD_V3 / rel_dir / "opt_trades.parquet")
        sj = json.loads((RD_V3 / rel_dir / "summary.json").read_text(encoding="utf-8"))
        pick_col = f"picked_{n_sl}slot" if f"picked_{n_sl}slot" in tr.columns else f"slot{n_sl}_picked"
        pk = tr[tr[pick_col].fillna(False)].sort_values(["buy_date", "code6"]).tail(25) if pick_col in tr.columns else tr.sort_values(["buy_date", "code6"]).tail(25)
        r80 = pk["net_ret_080"].to_numpy(float) if "net_ret_080" in pk.columns else ((1.0 + pk["gross_ret"].to_numpy(float)) * 0.992 - 1.0)
        r120 = pk["net_ret_120"].to_numpy(float) if "net_ret_120" in pk.columns else None
        r150 = pk["net_ret_150"].to_numpy(float) if "net_ret_150" in pk.columns else None
        dts = pk["buy_date"].to_numpy()
        r4 = sj.get("rolling_live_4metrics") or sj.get("real_trading_4_numbers") or {}
        gv = sj.get("gate_v3", {})
        if "raw_pool_avg_80_pct" in r4:
            raw_avg, ex_note = float(r4["raw_pool_avg_80_pct"]), "同期同源V3原始基础池"
        elif "raw_pool_oos_dew80_pct" in r4:
            raw_avg, ex_note = float(r4["raw_pool_oos_dew80_pct"]), f"OOS原始池均益(选股超额{gv.get('selection_alpha_oos_pp', 0):+.2f}pp)"
        else:
            sel_pp = float(gv.get("selection_alpha_oos_pp", 0.0) or 0.0)
            raw_avg, ex_note = round(float(r80.mean() * 100.0) - sel_pp, 2), f"V3 Gate选股超额锚定({sel_pp:+.2f}pp)"
        rows_l4.append(m02._calc_live4_row(sid, grp, pr, vd, sw_s, red_s, r80, dts, raw_avg, r120, r150, scope_note=f"V3 {n_sl}槽实成近25笔(不足全取)", extra_excess_note=ex_note))
    pd.DataFrame(rows_l4).to_csv(CUR / "w4d_live4_metrics.csv", index=False)

    # Print T9a vs T9b path interaction details around 2026-09-24..2026-10-10
    print("\n=== T9a vs T9b Trade Interaction (2026-09-20 .. 2026-10-10) ===")
    for k in ("Arch1a_S5_T9a_L2M30", "Arch1b_S5_T9b_L2M30", "Arch2b_T9a_Gold_pA_BestW4", "Arch2c_T9b_Gold_pA", "Arch2b_T9a_Gold_pB", "Arch2c_T9b_Gold_pB"):
        t3 = stored[k]["tdf3"]
        sub = t3[(t3["buy_date"] >= "2026-09-20") & (t3["buy_date"] <= "2026-10-10")][["buy_date", "exit_date", "exit_hhmm", "sid", "strategy", "code6", "name", "net_ret", "was_yielded"]]
        print(f"--- {k} ---")
        print(sub.to_string(index=False))

    print("\n=== FULL 29-ROW ARCH SHOWDOWN SUMMARY ===")
    cols = ["arch_id", "M2_120x", "P1a_120x", "P1a_damage%", "P2_120x", "P3_120x", "P4_120x", "M3_80x", "M3_120x", "M3_150x", "M3_200x", "M3_mdd120%", "M3_stripCasc_120x", "M3_stripAdd1_120x", "M3_stripAdd3_120x", "M3_portEx1_120x", "M3_rand150_p10", "M3_sharpe120", "M3_calmar120", "M3_ex300_120x", "M3_m_wr%"]
    print(df_mat[cols].to_string(index=False))
    print("\n=== Unrebalanced Split Comparison ===")
    print(json.dumps(mc["unreb_notes"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
