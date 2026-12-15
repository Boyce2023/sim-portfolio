#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_lib_transient.py — Self-contained 2026-only (to 2026-12-14) transient evaluator & S6.0 extender."""
from __future__ import annotations

import gc, json, os, pickle, sys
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
PREV_PW = SIM / "backtests_astock/rd_prewave_abn_t1t3_dev_20261215"
GATE5_DIR = SIM / "backtests_astock/rd_abn10d_oneboard_veto_20261215"
S5_CACHE = SIM / "backtests_astock/rd_lingering_dragon_repeat_20261214/w3_integration/s5_p13_baseline_cache.pkl"
W4D_PKL = SIM / "backtests_astock/rd_grand_marathon_s6_20261214/w4d_capital_and_ablation/w4d_s5_plus_cache.pkl"
TIER0_PQ = SIM / "backtests_astock/rd_s5_3tier_nopromote_20261214/regime_prio/tier0_full_25_26_pit.parquet"
RD_V3 = SIM / "backtests_astock/rd_subacct_v3_opt_20261214"

for _p in (
    CUR, PREV_PW, GATE5_DIR,
    SIM / "backtests_astock/rd_grand_marathon_s6_20261214/w4d_capital_and_ablation",
    RD_V3 / "track4_v3_critic",
    SIM / "backtests_astock/rd_s5_3tier_nopromote_20261214/regime_prio",
    SIM / "backtests_astock/rd_s44_marathon_20261209/wave5b_forward_mirror_audit",
):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import _lib_prewave as lp  # noqa: E402
import _lib_sim as ls  # noqa: E402
import _rp_common as rpc  # noqa: E402
import _rp_eval_fast as rpe  # noqa: E402
import _fm_pit_audit as pa  # noqa: E402
from _t2_yield_data import load_universal_stk_map  # noqa: E402
from s5_tier2_uncond_yield_engine import prepare_tier2_candidates  # noqa: E402
from run_stage2_full_showdown import _norm_tr  # noqa: E402
from _gate5_engine_helper import compute_d15_window, run_s6_forward_mirror, strip_luck_vs_ref  # noqa: E402
from _w4d_eval_engine import compute_perf_stats, eval_subaccount_dr  # noqa: E402

CACHE_DIR = CUR / "_cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)
SFC_PQ = lp.SFC_PQ
ONE_MIN_PQ = SIM / "data/qmt_daily_1m_archive.parquet"

WINDOWS_2026 = [
    ("W1_2610_Plus", "2026-10-01", "2026-12-14"),
    ("W2_2607_Plus", "2026-07-01", "2026-12-14"),
    ("W3_2026_Full", "2026-01-01", "2026-12-14"),
]


def _build_dec_market_context(cal_all: list[str]) -> tuple[dict[str, float], dict[str, int]]:
    """Compute mkt_amt_t (trillion) & ice_3d_max strictly from 2025-11-01..2026-12-14 SFC_PQ."""
    cols = ["date", "code6", "mkt", "is_st", "listed_days", "high", "pre_close", "ret", "amt_yi", "is_zt", "is_dt", "streak"]
    df = pq.read_table(SFC_PQ, columns=cols, filters=[("date", ">=", "2025-11-01")]).to_pandas()
    df["date"] = df["date"].astype(str).str[:10]
    df["code6"] = df["code6"].astype(str).str.zfill(6)
    shsz = df[df["mkt"].isin(["SH10", "SZ10", "20cm"])].sort_values(["code6", "date"], kind="mergesort").reset_index(drop=True)
    mkt_t_map = (shsz.groupby("date")["amt_yi"].sum() / 10000.0).to_dict()
    same_prev = shsz["code6"] == shsz["code6"].shift(1)
    shsz["prev_lb"] = np.where(same_prev, shsz["streak"].shift(1).fillna(0) >= 2, False)
    shsz["up_flag"] = shsz["ret"].fillna(0.0) > 0.0
    dm = shsz.groupby("date").agg(mkt_n=("code6", "count"), mkt_zt=("is_zt", "sum"), mkt_dt=("is_dt", "sum"), mkt_up=("up_flag", "sum")).sort_index()
    dm["mkt_up_ratio"] = dm["mkt_up"] / dm["mkt_n"].clip(lower=1)
    dm["mkt_prev_lb_prem"] = shsz[shsz["prev_lb"]].groupby("date")["ret"].mean()
    ice_flag = (dm["mkt_up_ratio"] < 0.30) | (dm["mkt_dt"] >= dm["mkt_zt"]) | (dm["mkt_prev_lb_prem"].fillna(0.0) < -0.015)
    st_arr, cur = [], 0
    for f in ice_flag.fillna(False).astype(bool):
        cur = cur + 1 if f else 0
        st_arr.append(cur)
    dm["ice_3d_max"] = pd.Series(st_arr, index=dm.index).rolling(3, min_periods=1).max().astype(int)
    ice_map = dm["ice_3d_max"].to_dict()
    del df, shsz
    gc.collect()
    return {k: float(v) for k, v in mkt_t_map.items()}, {k: int(v) for k, v in ice_map.items()}


def _make_001255_s3to4_row(ice_map: dict[str, int]) -> dict[str, Any]:
    """Exact verified 2026-12-08 s_3to4 trade (001255 博菲电气 trig 29.88 @09:32 -> 2026-12-09 09:25 cut 28.50)."""
    df = pq.read_table(SFC_PQ, columns=["date", "code6", "close", "open", "qfq_factor"],
                       filters=[("code6", "==", "001255"), ("date", ">=", "2026-12-07"), ("date", "<=", "2026-12-09")]).to_pandas()
    df["date"] = df["date"].astype(str).str[:10]
    by_d = df.set_index("date")
    buy_adj = 29.88 / float(by_d.loc["2026-12-08", "qfq_factor"])
    c08_adj = float(by_d.loc["2026-12-08", "close"]) / float(by_d.loc["2026-12-08", "qfq_factor"])
    o09_adj = 28.50 / float(by_d.loc["2026-12-09", "qfq_factor"])
    m1 = c08_adj / buy_adj
    m2 = (o09_adj * 0.992) / c08_adj
    net80 = (o09_adj / buy_adj) * 0.992 - 1.0
    return {
        "buy_date": "2026-12-08", "sig_date": "2026-12-07", "buy_hhmm": 932,
        "exit_date": "2026-12-09", "exit_hhmm": 925,
        "code6": "001255", "name": "博菲电气", "sid": "s_3to4", "strategy": "3to4", "tier": "3to4_A(90-101)",
        "score": 94.0, "net_ret": float(net80), "is_untrig": False,
        "mtm_pairs_json": json.dumps([["2026-12-08", float(m1)], ["2026-12-09", float(m2)]]),
        "tie_amt_bps": float(by_d.loc["2026-12-07", "close"]) if "close" in by_d else 3.0,
        "is_wide": False, "mkt_ice_3d_max": int(ice_map.get("2026-12-07", 0)),
    }


def _make_601579_d4b_row() -> dict[str, Any]:
    """Exact verified 2026-12-11 14:55 s_duli_4b trade (601579 会稽山 27.70 -> 2026-12-14 13:45 30.20)."""
    df = pq.read_table(SFC_PQ, columns=["date", "code6", "close", "qfq_factor", "amt_yi", "real_free_mcap_yi"],
                       filters=[("code6", "==", "601579"), ("date", "in", ["2026-12-11", "2026-12-14"])]).to_pandas()
    df["date"] = df["date"].astype(str).str[:10]
    by_d = df.set_index("date")
    m1 = pq.read_table(ONE_MIN_PQ, columns=["c6", "trade_date", "hhmmss", "close"],
                       filters=[("c6", "==", "601579"), ("trade_date", "==", "20261214"), ("hhmmss", "==", "134500")]).to_pandas()
    sell_raw = float(m1["close"].iloc[0]) if not m1.empty else float(by_d.loc["2026-12-14", "close"])
    buy_adj = float(by_d.loc["2026-12-11", "close"]) / float(by_d.loc["2026-12-11", "qfq_factor"])
    sell_adj = sell_raw / float(by_d.loc["2026-12-14", "qfq_factor"])
    gross = sell_adj / buy_adj - 1.0
    net80 = (1.0 + gross) * 0.992 - 1.0
    net120 = (1.0 + gross) * 0.988 - 1.0
    sc = float(by_d.loc["2026-12-11", "amt_yi"]) / float(by_d.loc["2026-12-11", "real_free_mcap_yi"]) * 100.0
    return {
        "sig_date": "2026-12-11", "buy_date": "2026-12-11", "buy_hhmm": 1455,
        "exit_date": "2026-12-14", "exit_hhmm": 1345,
        "code6": "601579", "name": "会稽山", "strategy": "s_duli_4b",
        "score": float(sc), "gross_ret": float(gross),
        "net_ret_080": float(net80), "net_ret_120": float(net120),
        "mtm_pairs_json": json.dumps([["2026-12-14", float(1.0 + net80)]]),
        "t1_mkt_t": 1.6672,
    }


def load_or_build_2026_s6_ext(force: bool = False) -> dict[str, Any]:
    out_p = CACHE_DIR / "s6_ext_2026_1214.pkl"
    if out_p.exists() and not force:
        pkg = pickle.load(open(out_p, "rb"))
        pkg["zdjk_fn"] = pa.make_strict_zdjk_checker(pa.load_zdjk_records())
        return pkg

    s5 = pickle.load(open(S5_CACHE, "rb"))
    w4d = pickle.load(open(W4D_PKL, "rb"))
    _, c3_px, c3_ret, d2prev_full = lp.load_indices()
    cal_full = sorted(c3_px.keys())
    cal_2026 = [d for d in cal_full if "2026-01-01" <= d <= "2026-12-14"]
    prev_all = dict(s5["prev_all"])
    prev_all.update(d2prev_full)

    mkt_t_new, ice_new = _build_dec_market_context(cal_full)
    mkt_amt_t = dict(s5["mkt_amt_t"])
    mkt_amt_t.update(mkt_t_new)
    ice_3d_max = dict(s5["ice_3d_max"])
    ice_3d_max.update(ice_new)

    v3_26 = w4d["v3_plus_a"][w4d["v3_plus_a"]["buy_date"] >= "2026-01-01"].copy()
    t0 = pd.read_parquet(TIER0_PQ)
    t0_dec = t0[(t0["sid"] == "s_5ban") & (t0["buy_date"] >= "2026-12-04") & (t0["buy_date"] <= "2026-12-14")].copy()
    t0_dec["tie_amt_bps"] = 3.0
    row_1255 = pd.DataFrame([_make_001255_s3to4_row(ice_3d_max)])
    v3_ext = pd.concat([v3_26, t0_dec, row_1255], ignore_index=True)

    # Also store yizi<=2 sensitivity variant on s_5ban (drops 2026-09-02 002084/002855, 2026-12-02 002197, 2026-12-04 000158)
    t5 = pd.read_parquet(SIM / "backtests_astock/rd_s5_3tier_nopromote_20261214/transient_26h2/5ban_trades.parquet")
    yizi_bad = set(zip(t5.loc[t5["yizi_cnt_5b"] >= 3, "buy_date"].astype(str), t5.loc[t5["yizi_cnt_5b"] >= 3, "code6"].astype(str)))
    mask_yz2 = ~((v3_ext["sid"] == "s_5ban") & [((str(b)[:10], str(c).zfill(6)) in yizi_bad) for b, c in zip(v3_ext["buy_date"], v3_ext["code6"])])
    v3_ext_yz2 = v3_ext[mask_yz2].copy()

    abn_raw = _norm_tr(RD_V3 / "track2_abn_m5b/abn_combo/opt_trades.parquet")
    abn_26 = abn_raw[abn_raw["buy_date"] >= "2026-01-01"].copy()
    t2_abn = prepare_tier2_candidates(abn_26, "Abn_1s", prev_all, mkt_amt_t, ice_3d_max, min_amt_t=1.3, sub_prio=0.0)

    d4b_raw = _norm_tr(RD_V3 / "track3_20cm_4b/duli4b/opt_trades.parquet")
    d4b_26 = pd.concat([d4b_raw[d4b_raw["buy_date"] >= "2026-01-01"], pd.DataFrame([_make_601579_d4b_row()])], ignore_index=True)
    t2_d4b = prepare_tier2_candidates(d4b_26, "Duli4b", prev_all, mkt_amt_t, ice_3d_max, min_amt_t=1.3, sub_prio=0.5)

    # Collect all codes across S6.0 + sub5 + prewave 2026
    pw_pool = pd.read_parquet(PREV_PW / "_cache/prewave_mother_pool.parquet")
    pw_26_codes = set(pw_pool.loc[pw_pool["t1_date"] >= "2026-01-01", "code6"].astype(str).str.zfill(6))
    all_codes = set(v3_ext["code6"].astype(str)) | set(t2_abn["code6"]) | set(t2_d4b["code6"]) | pw_26_codes
    for lj in v3_ext["legs_json"].dropna():
        for lg in json.loads(lj):
            all_codes.add(str(lg["code6"]).zfill(6))

    stk_map = load_universal_stk_map(all_codes, min_date="2025-12-01")
    hs300_map = {d: float(px) for d, px in c3_px.items() if d >= "2025-12-01"}

    pkg = {
        "cal_full": cal_full, "cal_2026": cal_2026, "prev_all": prev_all,
        "mkt_amt_t": mkt_amt_t, "ice_3d_max": ice_3d_max,
        "c3_px": c3_px, "c3_ret": c3_ret, "d2prev": d2prev_full, "hs300_map": hs300_map,
        "v3_ext": v3_ext, "v3_ext_yz2": v3_ext_yz2,
        "t2_abn": t2_abn, "t2_d4b": t2_d4b, "stk_map": stk_map,
    }
    pickle.dump(pkg, open(out_p, "wb"))
    pkg["zdjk_fn"] = pa.make_strict_zdjk_checker(pa.load_zdjk_records())
    return pkg


if __name__ == "__main__":
    p = load_or_build_2026_s6_ext(force=True)
    print(f"Built s6_ext_2026_1214.pkl: cal_2026={p['cal_2026'][0]}..{p['cal_2026'][-1]} ({len(p['cal_2026'])}d), v3_ext={len(p['v3_ext'])}, t2_abn={len(p['t2_abn'])}, t2_d4b={len(p['t2_d4b'])}")
