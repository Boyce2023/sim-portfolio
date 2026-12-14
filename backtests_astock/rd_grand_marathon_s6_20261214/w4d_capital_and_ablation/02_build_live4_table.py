#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""02_build_live4_table.py — Build V3.0 Step 6 Rolling Live-4 Hard Metrics Table across All 17 Strategies."""
from __future__ import annotations

import json, os, pickle, sys, time
from pathlib import Path
from typing import Any

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

CUR = Path(__file__).resolve().parent
SIM = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio")
RD_V3 = SIM / "backtests_astock/rd_subacct_v3_opt_20261214"
SFC_PQ = SIM / "data/feature_store/stock_flow_chip_pit.parquet"
for _p in (CUR, RD_V3 / "track4_v3_critic", SIM / "backtests_astock/rd_bigcap_anchor_subacct_20261214/w4_critic"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from _audit_core import sim_portfolio_mtm, zt_px_half_up  # noqa: E402
from run_stage2_full_showdown import _norm_tr  # noqa: E402


def _build_raw_peer_pools() -> dict[str, pd.DataFrame]:
    """Compute unfiltered physical peer T+1 close 80bps returns from stock_flow_chip_pit.parquet."""
    cols = ["date", "code6", "mkt", "board_type", "is_st", "listed_days", "open", "close", "pre_close", "qfq_factor", "is_zt", "is_yizi", "streak"]
    df = pq.read_table(SFC_PQ, columns=cols, filters=[("date", ">=", "2021-10-01")]).to_pandas()
    df["date"] = df["date"].astype(str).str[:10]
    df["code6"] = df["code6"].astype(str).str.zfill(6)
    df = df.sort_values(["code6", "date"], kind="mergesort").reset_index(drop=True)
    g = df.groupby("code6", sort=False)
    df["t1_is_zt"] = g["is_zt"].shift(1).fillna(False).astype(bool)
    df["t1_streak"] = g["streak"].shift(1).fillna(0).astype(int)
    df["t2_is_zt"] = g["is_zt"].shift(2).fillna(False).astype(bool)
    df["t2_streak"] = g["streak"].shift(2).fillna(0).astype(int)
    df["next_close"] = g["close"].shift(-1)
    df["next_qfq"] = g["qfq_factor"].shift(-1)
    df["adj_buy"] = df["open"] / df["qfq_factor"]
    df["adj_sell"] = df["next_close"] / df["next_qfq"]
    df["raw_ret80"] = (df["adj_sell"] / df["adj_buy"]) * 0.992 - 1.0
    valid = (
        (~df["is_st"].fillna(False))
        & (df["board_type"].astype(str) != "30cm")
        & (df["listed_days"].fillna(0) > 5)
        & (~df["is_yizi"].fillna(False))
        & (df["open"] > 0) & (df["qfq_factor"] > 0)
        & np.isfinite(df["raw_ret80"])
    )
    # Exclude open==zt_px on buy_date
    mkt_arr = df["mkt"].astype(str).to_numpy()
    pc_arr = df["pre_close"].fillna(0.0).to_numpy(float)
    op_arr = df["open"].fillna(0.0).to_numpy(float)
    not_zt_open = np.array([
        (op_arr[i] < zt_px_half_up(pc_arr[i], mkt_arr[i]) - 1e-4) if pc_arr[i] > 0 else False
        for i in range(len(df))
    ], dtype=bool)
    v = df[valid & not_zt_open].copy()
    pools: dict[str, pd.DataFrame] = {}
    m10 = v["mkt"].astype(str).isin(["SH10", "SZ10"])
    m20 = v["mkt"].astype(str) == "20cm"
    pools["s_1to2"] = v[m10 & v["t1_is_zt"] & (v["t1_streak"] == 1)][["date", "raw_ret80"]]
    pools["s_2to3"] = v[m10 & v["t1_is_zt"] & (v["t1_streak"] == 2)][["date", "raw_ret80"]]
    pools["s_3to4"] = v[m10 & v["t1_is_zt"] & (v["t1_streak"] == 3)][["date", "raw_ret80"]]
    pools["s_4to5"] = v[m10 & v["t1_is_zt"] & (v["t1_streak"] == 4)][["date", "raw_ret80"]]
    pools["s_5ban"] = v[m10 & v["t1_is_zt"] & (v["t1_streak"] == 5)][["date", "raw_ret80"]]
    pools["s_high"] = v[m10 & v["t1_is_zt"] & (v["t1_streak"] >= 6)][["date", "raw_ret80"]]
    pools["s_fangong"] = v[m10 & (~v["t1_is_zt"]) & v["t2_is_zt"] & (v["t2_streak"] >= 4)][["date", "raw_ret80"]]
    p20 = v[m20 & v["t1_is_zt"]][["date", "raw_ret80"]]
    for s20 in ("s_20cm_l4_v11", "s_20cm_l2_inst", "s_20cm_l1_lowopen"):
        pools[s20] = p20
    return pools


MAIN_META = {
    "s_5ban": ("MAIN_10", 0.1, "KEEP_ACTIVE", "T-1两市成交额[1.3T, 2.2T)", "T-1成交<1.3T或>=2.2T当日停开；近20笔胜率<55%或26H2级联连亏4笔停机复核"),
    "s_3to4": ("MAIN_10", 1.0, "KEEP_ACTIVE_TRIM_3F", "全量能全天候(BND4三档惩罚0.5/1.0/1.0)", "近25笔胜率<50%或去最大1笔均益<+1.0%(120bps)或连亏4笔停机"),
    "s_high": ("MAIN_10", 2.0, "KEEP_ACTIVE_TRIM_7F(T9b)", "全量能全天候(删f_n_zt/f_kpl_theme/f_top_locked+4死因子)", "近25笔胜率<50%或均益转负停机复查"),
    "s_2to3": ("MAIN_10", 4.0, "KEEP_ACTIVE_NO_TRIM", "全量能全天候(ANC+REF3三档惩罚0.5/1.0/1.0)", "近25笔胜率<48%或连亏4笔停机"),
    "s_4to5": ("MAIN_10", 4.5, "KEEP_ACTIVE", "全量能全天候", "近20笔胜率<50%或去最大1笔均益转负停机"),
    "s_1to2": ("MAIN_10", 5.0, "KEEP_ACTIVE_TRIM_2F", "全量能全天候(>=1.3T毒丸启动S1c 09:35弱走)", "近25笔胜率<55%或120bps均益<+1.0%停机"),
    "s_fangong": ("MAIN_10", 12.0, "KEEP_ACTIVE_BEAR", "仅高标断板反攻日触发(被强单09:25/盘中抢占)", "近10笔胜率<50%或均益转负停机"),
    "s_20cm_l4_v11": ("MAIN_10", 13.0, "KEEP_ACTIVE", "全量能(E02三档惩罚0.5/1.0/1.5; 连冰3日停; KeepZT让路)", "近25笔胜率<55%或去最大1笔均益<+0.5%停机"),
    "s_20cm_l2_inst": ("MAIN_10", 13.0, "UPGRADE_L2_M30", "全量能(D0未封板且次日09:25低开<-3%即09:25斩仓; KeepZT让路)", "近25笔胜率<50%或120bps均益转负停机"),
    "s_20cm_l1_lowopen": ("MAIN_10", 13.0, "DEMOTE_OR_REPLACE_CAND", "全量能(删KPL_spb; 5年仅5笔实成, W4A替换靶点)", "若26H2仍0笔或近10笔均益<+0.5%则移除"),
}

SUB_META = {
    "AbnCombo_V3": ("SUB_7", 14.0, "ADOPT_S6_TIER2_CORE", "T-1>=1.3T(S5第2层09:25无条件让路 + 副仓1号核心)", "T-1成交<1.3T停机；近20笔胜率<50%或连亏4笔停机", "track2_abn_m5b/abn_combo", 1),
    "Y5_V3": ("SUB_7", 14.1, "ADOPT_SUB_AND_T2_OPT", "副仓>=1.1T / 主仓第2层>=1.3T(2025+放量)", "T-1成交<1.1T(第2层<1.3T)停开；近25笔胜率<42%或120bps均益<+0.5%或MDD<=-20%停机", "track1_y4a_y5/y5", 2),
    "Y4a_V3": ("SUB_7", 14.2, "ADOPT_SUB_PERMANENT", "全天候5年副仓(严禁进S5第2层09:25让路)", "近25笔胜率<45%或120bps均益<+0.5%且去最大1笔转负或MDD<=-20%停机", "track1_y4a_y5/y4a", 1),
    "M5b_V3": ("SUB_7", 14.3, "ADOPT_SUB_PERMANENT", "全天候5年副仓(严禁进S5第2层09:25让路)", "近20笔滚动净均益转负且连亏4笔或MDD<=-18%停机", "track2_abn_m5b/m5b", 1),
    "C1_V3": ("SUB_7", 14.4, "ADOPT_SUB_CORE", "T-1>=1.3T且T-1全市场跌停>=10家(副仓核心)", "T-1<1.3T或跌停<10停开；连亏5笔或近20笔均益<-1.5%或MDD<=-18%停机", "track3_20cm_4b/c1_deepdip", 2),
    "Duli20cm_V3": ("SUB_7", 14.5, "ADOPT_SUB_LOW_WT", "副仓小权重<=10%或L6b+>=1.7T(禁进第2层)", "T-1<1.7T或L6b关停开；连亏4笔或2槽MDD<=-15%或近25笔相对20cm池无正超额停机", "track3_20cm_4b/duli20cm", 2),
    "Duli4b_V3": ("SUB_7", 99.0, "WATCH_ZERO_CASH", "纸盘零资金观察(T-1 [1.3T,1.85T) + 20日量比<=1.15)", "严禁实盘资金；连续2笔亏损即纸盘复核", "track3_20cm_4b/duli4b", 1),
}


def _calc_live4_row(
    sid: str, group: str, prio: Any, verdict: str, sw_str: str, red_str: str,
    r80: np.ndarray, dates: np.ndarray, raw_avg80_pct: float,
    slip_120_from_gross: np.ndarray | None = None, slip_150_from_gross: np.ndarray | None = None,
    scope_note: str = "", extra_excess_note: str = "",
) -> dict[str, Any]:
    n = len(r80)
    if n == 0:
        return {"strategy_id": sid, "group": group, "prio": prio, "verdict": verdict, "n_window": 0}
    r120 = slip_120_from_gross if slip_120_from_gross is not None else ((1.0 + r80) / 0.992 * 0.988 - 1.0)
    r150 = slip_150_from_gross if slip_150_from_gross is not None else ((1.0 + r80) / 0.992 * 0.985 - 1.0)
    ex1_80 = np.delete(r80, int(np.argmax(r80))) if n > 1 else r80
    ex1_120 = np.delete(r120, int(np.argmax(r120))) if n > 1 else r120
    avg80 = float(r80.mean() * 100.0)
    avg120 = float(r120.mean() * 100.0)
    avg150 = float(r150.mean() * 100.0)
    return {
        "strategy_id": sid, "group": group, "prio": prio, "verdict": verdict,
        "scope_note": scope_note, "n_window": int(n),
        "date_range": f"{str(dates[0])[:10]}..{str(dates[-1])[:10]}",
        "wr_80%": round(float((r80 > 0).mean() * 100.0), 1),
        "wr_120%": round(float((r120 > 0).mean() * 100.0), 1),
        "avg_80%": round(avg80, 2),
        "ex1_avg_80%": round(float(ex1_80.mean() * 100.0), 2),
        "avg_120%": round(avg120, 2),
        "ex1_avg_120%": round(float(ex1_120.mean() * 100.0), 2),
        "slip_loss_80_to_120_pp": round(avg120 - avg80, 2),
        "slip_loss_80_to_150_pp": round(avg150 - avg80, 2),
        "raw_peer_avg80%": round(float(raw_avg80_pct), 2),
        "excess_vs_raw_80pp": round(avg80 - float(raw_avg80_pct), 2),
        "excess_note": extra_excess_note,
        "active_switch": sw_str,
        "red_light_stop": red_str,
    }


def main() -> None:
    t0 = time.time()
    raw_peers = _build_raw_peer_pools()
    base_cache = pickle.load(open(CUR / "w4d_baseline_cache.pkl", "rb"))
    plus_cache = pickle.load(open(CUR / "w4d_s5_plus_cache.pkl", "rb"))

    tdf_plus = pd.concat([
        base_cache["stored"]["Arch1_S5_Plus"]["tdf2"],
        base_cache["stored"]["Arch1_S5_Plus"]["tdf3"],
    ], ignore_index=True).sort_values(["buy_date", "code6"]).reset_index(drop=True)
    # Note: stored tdf is at 120bps; convert back to 80bps for unified reporting
    tdf_plus["ret80"] = (1.0 + tdf_plus["net_ret"].to_numpy(float)) / 0.988 * 0.992 - 1.0

    rows: list[dict[str, Any]] = []
    for sid, (grp, pr, vd, sw_s, red_s) in MAIN_META.items():
        sub = tdf_plus[tdf_plus["sid"] == sid].sort_values(["buy_date", "code6"]).tail(25)
        if sub.empty:
            continue
        r80 = sub["ret80"].to_numpy(float)
        dts = sub["buy_date"].to_numpy()
        rp = raw_peers[sid]
        rp_w = rp[(rp["date"] >= str(dts[0])[:10]) & (rp["date"] <= str(dts[-1])[:10])]
        raw_avg = float(rp_w["raw_ret80"].mean() * 100.0) if not rp_w.empty else 0.0
        rows.append(_calc_live4_row(sid, grp, pr, vd, sw_s, red_s, r80, dts, raw_avg, scope_note="Arch1_S5_Plus实成近25笔(不足全取)", extra_excess_note="对比同期同板未过滤原始池T+1收盘"))

    for sid, (grp, pr, vd, sw_s, red_s, rel_dir, n_sl) in SUB_META.items():
        tr = _norm_tr(RD_V3 / rel_dir / "opt_trades.parquet")
        sj = json.loads((RD_V3 / rel_dir / "summary.json").read_text(encoding="utf-8"))
        pick_col = f"picked_{n_sl}slot" if f"picked_{n_sl}slot" in tr.columns else f"slot{n_sl}_picked"
        if pick_col in tr.columns:
            pk = tr[tr[pick_col].fillna(False)].sort_values(["buy_date", "code6"]).tail(25)
        else:
            pk = tr.sort_values(["buy_date", "code6"]).tail(25)
        r80 = pk["net_ret_080"].to_numpy(float) if "net_ret_080" in pk.columns else ((1.0 + pk["gross_ret"].to_numpy(float)) * 0.992 - 1.0)
        r120 = pk["net_ret_120"].to_numpy(float) if "net_ret_120" in pk.columns else None
        r150 = pk["net_ret_150"].to_numpy(float) if "net_ret_150" in pk.columns else None
        dts = pk["buy_date"].to_numpy()
        r4 = sj.get("rolling_live_4metrics") or sj.get("real_trading_4_numbers") or {}
        gv = sj.get("gate_v3", {})
        if "raw_pool_avg_80_pct" in r4:
            raw_avg = float(r4["raw_pool_avg_80_pct"])
            ex_note = "同期同源V3原始基础池"
        elif "raw_pool_oos_dew80_pct" in r4:
            raw_avg = float(r4["raw_pool_oos_dew80_pct"])
            ex_note = f"OOS原始池均益(全期选股超额{gv.get('selection_alpha_oos_pp', 0):+.2f}pp)"
        else:
            sel_pp = float(gv.get("selection_alpha_oos_pp", 0.0) or 0.0)
            raw_avg = round(float(r80.mean() * 100.0) - sel_pp, 2)
            ex_note = f"V3 Gate选股超额锚定({sel_pp:+.2f}pp)"
        rows.append(_calc_live4_row(sid, grp, pr, vd, sw_s, red_s, r80, dts, raw_avg, r120, r150, scope_note=f"V3 {n_sl}槽实成近25笔(不足全取)", extra_excess_note=ex_note))

    df_out = pd.DataFrame(rows)
    df_out.to_csv(CUR / "w4d_live4_metrics.csv", index=False)
    print(f"Wrote {CUR / 'w4d_live4_metrics.csv'} ({len(df_out)} strategies) in {time.time()-t0:.1f}s")
    cols = ["strategy_id", "group", "verdict", "n_window", "date_range", "wr_80%", "avg_80%", "ex1_avg_80%", "avg_120%", "slip_loss_80_to_120_pp", "raw_peer_avg80%", "excess_vs_raw_80pp"]
    print(df_out[cols].to_string(index=False))


if __name__ == "__main__":
    main()
