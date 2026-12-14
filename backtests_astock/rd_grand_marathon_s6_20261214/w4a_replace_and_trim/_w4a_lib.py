#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_w4a_lib.py — Shared loader, S5_PLUS builder, luck-stripper & 7-window evaluator for Wave 4A."""
from __future__ import annotations

import json, os, pickle, sys
from pathlib import Path
from typing import Any, Callable

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

CUR = Path(__file__).resolve().parent
CACHE_DIR = CUR / "_cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)
SIM = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio")
W3_DIR = SIM / "backtests_astock/rd_lingering_dragon_repeat_20261214/w3_integration"
V3_CRITIC = SIM / "backtests_astock/rd_subacct_v3_opt_20261214/track4_v3_critic"
W2A_DIR = SIM / "backtests_astock/rd_grand_marathon_s6_20261214/w2a_main_factor_trim"

for _p in (V3_CRITIC, W3_DIR, W2A_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from _w3_joint_eval import load_track1_fast_ctx  # noqa: E402
from _t2_yield_data import dt_px_half_up, load_universal_stk_map  # noqa: E402
from s5_tier2_uncond_yield_engine import (  # noqa: E402
    make_tier2_aware_rank_fn,
    prepare_tier2_candidates,
    run_s5_tier2_forward_mirror,
)

FEES = (80.0, 120.0, 150.0, 200.0)
MANIFEST_PATH = V3_CRITIC / "wave3_verified_17strats_manifest.json"
WANTED_V3_COLS = [
    "buy_date", "sig_date", "signal_date", "buy_hhmm", "exit_date", "exit_hhmm",
    "code6", "name", "score", "gross_ret", "net_ret_080", "mtm_pairs_json",
    "tie_amt_bps", "strategy", "leg",
]


def apply_l2_weak_open_m30(df: pd.DataFrame, stk_map: dict[str, dict[str, Any]], cal_set: set[str]) -> pd.DataFrame:
    """Apply W2B s_20cm_l2_inst T1_WEAK_OPEN_M30 exit rule using universal PIT stk_map."""
    recs = []
    for r in df.to_dict("records"):
        if str(r.get("sid", "")) == "s_20cm_l2_inst" and not bool(r.get("is_untrig", False)):
            c6 = str(r["code6"]).zfill(6)
            bd, ed_nat = str(r["buy_date"])[:10], str(r["exit_date"])[:10]
            dc = stk_map.get(c6)
            mpj = r.get("mtm_pairs_json")
            segs = json.loads(mpj) if isinstance(mpj, str) else (list(mpj) if mpj else [])
            if dc is not None and bd in dc["d2i"] and ed_nat in dc["d2i"] and segs:
                b0, e_nat = dc["d2i"][bd], dc["d2i"][ed_nat]
                if not bool(dc["is_zt"][b0]) and b0 + 1 <= e_nat:
                    k1 = b0 + 1
                    pc1, o1 = float(dc["pre_close"][k1]), float(dc["open"][k1])
                    dt1 = dt_px_half_up(pc1, str(dc["mkt"][k1]), bool(dc["is_st"][k1]))
                    if pc1 > 0 and (o1 / pc1 - 1.0) < -0.030 and o1 > dt1 + 0.005:
                        buy_adj = float(dc["ao"][b0]) if int(r["buy_hhmm"]) <= 925 else float(dc["ac"][b0]) / float(segs[0][1])
                        ex_adj = float(dc["ao"][k1])
                        nr = (ex_adj / buy_adj) * 0.992 - 1.0
                        pairs, prev_adj = [], buy_adj
                        for tk in range(b0, k1 + 1):
                            ds_s = dc["dates"][tk]
                            if tk < k1:
                                ac_t = float(dc["ac"][tk]) if float(dc["ac"][tk]) > 0 else prev_adj
                                m = ac_t / prev_adj
                                prev_adj = ac_t
                            else:
                                m = (ex_adj * 0.992) / prev_adj
                            if ds_s in cal_set or ds_s in dc["d2i"]:
                                pairs.append([ds_s, float(m)])
                        r = {**r, "exit_date": dc["dates"][k1], "exit_hhmm": 925, "net_ret": float(nr), "mtm_pairs_json": json.dumps(pairs)}
        recs.append(r)
    return pd.DataFrame(recs)


def build_or_load_s5plus_pools(ctx: dict[str, Any]) -> tuple[dict[str, tuple[pd.DataFrame, pd.DataFrame]], dict[str, dict[str, Any]]]:
    """Build or load cached S5.0, T9a, T9b, L2_M30, S5_PLUS_T9a, S5_PLUS_T9b pools + universal stk_map."""
    cache_pkl = CACHE_DIR / "w4a_pools_and_stk.pkl"
    if cache_pkl.exists():
        with open(cache_pkl, "rb") as f:
            return pickle.load(f)

    import _trim_common as wc  # noqa: E402
    import _step3_hooks as s3h  # noqa: E402
    from step3_s5_trim_portfolio_verify import _build_s5_pools  # noqa: E402
    import _relay_exit_builder as reb, _relay_mtm_lib as rmtm  # noqa: E402
    from _s5_specs import build_all_candidate_specs  # noqa: E402

    env = wc.load_s5_env()
    st, cache = env["st"], env["cache"]
    hub, _ = wc.gh.build_full_hub(st)
    pkg = pickle.load(open(wc.gh.RELAY_G5.parent / "_cache/relay_master.pkl", "rb"))
    tox_lu = reb.load_strict_tox_lookup()
    strict_df = reb.make_strict_truedef_fn(tox_lu)
    ov_maps = {
        "ov_s1c": reb.build_exit_override_map(pkg, "1to2", {"mode": "cut_0935_weak", "cond_fn": strict_df}),
        "ov_s2c": reb.build_exit_override_map(pkg, "1to2", {"mode": "tight_1030_vwap", "cond_fn": strict_df}),
    }
    all_codes = set(st["b2"]["code6"].astype(str).str.zfill(6)) | set(st["b3"]["code6"].astype(str).str.zfill(6))
    sfc_map = rmtm.load_sfc_daily_map(all_codes)
    specs_map = {sp["cid"]: sp for sp in build_all_candidate_specs(hub, st)}
    env["hub"], env["tox_lu"], env["ov_maps"], env["sfc_map"], env["specs_map"] = hub, tox_lu, ov_maps, sfc_map, specs_map

    t5_clean = cache["v3_clean"][cache["v3_clean"]["sid"] == "s_5ban"].copy()
    lu = s3h.load_trim_lookups()
    l4_hk = wc.s5p._l4_f061_hook()
    hk_t9a = s3h.build_hooks(lu, l4_hk, sh_drops=("f_kpl_theme", "f_top_locked"), l1_drop_spb=True)
    v2_9a, v3_9a = _build_s5_pools(env, hk_t9a, t5_clean)
    hk_t9b = s3h.build_hooks(lu, l4_hk, sh_drops=("f_n_zt", "f_kpl_theme", "f_top_locked"), l1_drop_spb=True)
    v2_9b, v3_9b = _build_s5_pools(env, hk_t9b, t5_clean)

    v3_strats = load_v3_candidates()
    need_codes = set(pd.concat([cache["v2_p13"], cache["v3_clean"], v2_9a, v3_9a, v2_9b, v3_9b])["code6"].astype(str).str.zfill(6))
    for df in v3_strats.values():
        need_codes.update(df["code6"].astype(str).str.zfill(6).tolist())
    stk_map = load_universal_stk_map(need_codes, min_date="2021-01-01")
    cal_set = set(cache["cal_h"]) | set(cache["cal_l"])

    pools = {
        "00_S5_BASE": (cache["v2_p13"].copy(), cache["v3_clean"].copy()),
        "01_S5_T9a": (v2_9a, v3_9a),
        "02_S5_T9b": (v2_9b, v3_9b),
        "03_S5_L2_M30": (apply_l2_weak_open_m30(cache["v2_p13"], stk_map, cal_set), apply_l2_weak_open_m30(cache["v3_clean"], stk_map, cal_set)),
        "04_S5_PLUS_T9a_L2M30": (apply_l2_weak_open_m30(v2_9a, stk_map, cal_set), apply_l2_weak_open_m30(v3_9a, stk_map, cal_set)),
        "05_S5_PLUS_T9b_L2M30": (apply_l2_weak_open_m30(v2_9b, stk_map, cal_set), apply_l2_weak_open_m30(v3_9b, stk_map, cal_set)),
    }
    with open(cache_pkl, "wb") as f:
        pickle.dump((pools, stk_map), f, protocol=pickle.HIGHEST_PROTOCOL)
    return pools, stk_map


def load_v3_candidates() -> dict[str, pd.DataFrame]:
    """Load the 6 V3.0 passed strategies with explicit column projection."""
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    out: dict[str, pd.DataFrame] = {}
    name_map = {
        "AbnCombo": "AbnCombo_V3", "Y5": "Y5_V3", "Y4a": "Y4a_V3",
        "D1_M5b": "M5b_V3", "C1_DeepDip": "C1_V3", "Duli20cm": "Duli20cm_V3",
    }
    for entry in manifest["subacct_7"]:
        if entry["id"] not in name_map:
            continue
        p = Path(entry["parquet_path"])
        avail = set(pq.ParquetFile(p).schema_arrow.names)
        cols = [c for c in WANTED_V3_COLS if c in avail]
        df = pq.read_table(p, columns=cols).to_pandas()
        df["code6"] = df["code6"].astype(str).str.zfill(6)
        df["buy_date"] = df["buy_date"].astype(str).str[:10]
        df["exit_date"] = df["exit_date"].astype(str).str[:10]
        if "gross_ret" not in df.columns and "net_ret_080" in df.columns:
            df["gross_ret"] = (1.0 + df["net_ret_080"].astype(float)) / 0.992 - 1.0
        if "score" not in df.columns:
            df["score"] = 0.0
        if "buy_hhmm" not in df.columns:
            df["buy_hhmm"] = 925
        if "exit_hhmm" not in df.columns:
            df["exit_hhmm"] = 1500
        out[name_map[entry["id"]]] = df
    return out


def make_slot_rank_fn(base_rk: Callable[[dict[str, Any], str, Any], tuple], slot_sid: str, rep_sid: str) -> Callable[[dict[str, Any], str, Any], tuple]:
    """Rank rep_sid identically to slot_sid without triggering slot_sid's hardcoded exit hooks."""
    def _rk(r: dict[str, Any], dt: str = "", m: Any = None) -> tuple:
        if str(r.get("sid", "")) == rep_sid:
            try:
                return base_rk({**r, "sid": slot_sid, "tier": rep_sid}, dt, m)
            except KeyError:
                is_w = 1 if bool(r.get("is_wide", False)) else 0
                return (is_w, 0.0, 0, 0.1, -float(r["score"]), int(r["buy_hhmm"]), -float(r.get("tie_amt_bps", 0.0) or 0.0))
        return base_rk(r, dt, m)
    return _rk


def prep_tier1_rep_df(df: pd.DataFrame, rep_sid: str, prev_all: dict[str, str], mkt_amt_t: dict[str, float], ice_3d_max: dict[str, int], min_amt_t: float | None = None) -> pd.DataFrame:
    """Convert a V3.0 candidate dataframe into Tier-1 S5-compatible rows with sid=rep_sid."""
    t2 = prepare_tier2_candidates(df, rep_sid, prev_all, mkt_amt_t, ice_3d_max, min_amt_t=min_amt_t, sub_prio=0.0)
    if t2.empty:
        return t2
    t2["sid"] = rep_sid
    t2["strategy"] = rep_sid
    t2["tier"] = rep_sid
    t2["is_tier2"] = False
    return t2


def window_stats_ext(res: dict[str, Any], lo: str, hi: str, target_sid: str | None = None) -> dict[str, Any]:
    """Compute MTM NAV, MDD, HS300 excess, portfolio exTop1/exTop3, and target leg stats."""
    cal = [str(d) for d in res["cal"]]
    dr = np.asarray(res["dr"], dtype=np.float64)
    c300 = np.asarray(res["c300"], dtype=np.float64)
    idx = [i for i, d in enumerate(cal) if lo <= d <= hi]
    if not idx:
        return {"nav": 1.0, "mdd%": 0.0, "c300_x": 1.0, "ex300_x": 1.0, "arith_ex300_pp": 0.0,
                "n_tot": 0, "wr%": 0.0, "avg%": 0.0, "exTop1_avg%": 0.0, "nav_exTop1_all": 1.0, "nav_exTop3_all": 1.0,
                "inj_n": 0, "inj_wr%": 0.0, "inj_avg%": 0.0, "inj_exTop1_avg%": 0.0, "inj_nav_exTop1": 1.0, "inj_nav_exTop3": 1.0, "yield_n": 0}
    dr_w, c3_w = dr[idx], c300[idx]
    eq = np.cumprod(1.0 + dr_w)
    pk = np.maximum.accumulate(np.concatenate([[1.0], eq]))[1:]
    nav = float(eq[-1])
    mdd = float(np.min(eq / pk - 1.0) * 100.0)
    c3x = float(np.prod(1.0 + c3_w))

    tdf = res["tdf"]
    tw = tdf[(tdf["buy_date"] >= lo) & (tdf["buy_date"] <= hi)] if not tdf.empty else pd.DataFrame()
    rets = tw["net_ret"].to_numpy(float) if not tw.empty else np.array([], float)
    s_rets = np.sort(rets)[::-1]
    ex1_all = nav / float(1.0 + s_rets[0]) if len(s_rets) >= 1 and s_rets[0] > 0 else nav
    top3_all = [r for r in s_rets[:3] if r > 0]
    ex3_all = nav / float(np.prod([1.0 + r for r in top3_all])) if top3_all else nav
    ex1_avg = float(np.delete(rets, int(np.argmax(rets))).mean() * 100.0) if (len(rets) > 1 and np.max(rets) > 0) else (float(rets.mean() * 100.0) if len(rets) else 0.0)

    if target_sid and not tw.empty:
        inj = tw[(tw["sid"] == target_sid) | (tw.get("strategy", pd.Series("", index=tw.index)) == target_sid)]
    elif not tw.empty and "is_tier2" in tw.columns:
        inj = tw[tw["is_tier2"].fillna(False)]
    else:
        inj = pd.DataFrame()
    irets = inj["net_ret"].to_numpy(float) if not inj.empty else np.array([], float)
    si_rets = np.sort(irets)[::-1]
    ex1_inj = nav / float(1.0 + si_rets[0]) if len(si_rets) >= 1 and si_rets[0] > 0 else nav
    top3_inj = [r for r in si_rets[:3] if r > 0]
    ex3_inj = nav / float(np.prod([1.0 + r for r in top3_inj])) if top3_inj else nav
    i_ex1_avg = float(np.delete(irets, int(np.argmax(irets))).mean() * 100.0) if (len(irets) > 1 and np.max(irets) > 0) else (float(irets.mean() * 100.0) if len(irets) else 0.0)
    yn = int(inj["was_yielded"].fillna(False).sum()) if (not inj.empty and "was_yielded" in inj.columns) else 0
    return {
        "nav": round(nav, 4), "mdd%": round(mdd, 2), "c300_x": round(c3x, 4),
        "ex300_x": round(nav / max(c3x, 1e-9), 4), "arith_ex300_pp": round((nav - c3x) * 100.0, 2),
        "n_tot": int(len(tw)), "wr%": round(float((rets > 0).mean() * 100.0), 1) if len(rets) else 0.0,
        "avg%": round(float(rets.mean() * 100.0), 2) if len(rets) else 0.0, "exTop1_avg%": round(ex1_avg, 2),
        "nav_exTop1_all": round(ex1_all, 4), "nav_exTop3_all": round(ex3_all, 4),
        "inj_n": int(len(inj)), "inj_wr%": round(float((irets > 0).mean() * 100.0), 1) if len(irets) else 0.0,
        "inj_avg%": round(float(irets.mean() * 100.0), 2) if len(irets) else 0.0, "inj_exTop1_avg%": round(i_ex1_avg, 2),
        "inj_nav_exTop1": round(ex1_inj, 4), "inj_nav_exTop3": round(ex3_inj, 4), "yield_n": yn,
    }


def strip_luck_t2_forward(
    ctx: dict[str, Any], stk_map: dict[str, dict[str, Any]],
    base_tdf: pd.DataFrame, var_s5_df: pd.DataFrame, var_t2_df: pd.DataFrame | None,
    var_tdf: pd.DataFrame, rk_fn: Callable, cal: list[str], fee_bps: float,
    yield_mode: str, apply_zdjk: bool, inj_sid: str | None, hi_l: str, is_m3: bool,
) -> dict[str, Any]:
    """Strip cascaded non-injected S5 trades and re-run strict forward mirror."""
    base, rp, prev_all = ctx["base"], ctx["base"]["raw_pit"], ctx["base"]["prev_all"]
    b_keys = {(str(r.buy_date)[:10], str(r.sid), str(r.code6).zfill(6)) for r in base_tdf.itertuples(index=False)} if not base_tdf.empty else set()
    v_keys = {(str(r.buy_date)[:10], str(r.sid), str(r.code6).zfill(6)) for r in var_tdf.itertuples(index=False)} if not var_tdf.empty else set()
    dr = b_keys - v_keys
    ad = v_keys - b_keys
    dr_dts = {k[0] for k in dr}
    cascs = [k for k in ad if (k[0] not in dr_dts) and (k[1] not in ("tier2_fill", inj_sid))]
    lo_dt = "2025-02-13" if is_m3 else "2021-11-16"
    hi_dt = hi_l if is_m3 else "2024-12-31"
    raw_nav = window_stats_ext({"cal": cal, "dr": np.zeros(len(cal)), "c300": np.zeros(len(cal)), "tdf": var_tdf}, lo_dt, hi_dt)["nav"]
    if not cascs:
        return {"drop_n": len(dr), "add_n": len(ad), "casc_n": 0, "stripCasc_nav": None, "stripCasc_26nav": None}

    cset = set(cascs)
    keys_s5 = list(zip(var_s5_df["buy_date"].astype(str).str[:10], var_s5_df["sid"].astype(str), var_s5_df["code6"].astype(str).str.zfill(6)))
    mask = pd.Series(keys_s5).isin(cset).to_numpy(bool)
    rs = run_s5_tier2_forward_mirror(
        base["assets"], var_s5_df[~mask], var_t2_df, stk_map, rk_fn, cal, prev_all, rp["hs300_map"],
        fee_bps=fee_bps, preempt_bps=30.0, yield_mode=yield_mode,
        zdjk_fn=base["zdjk_fn"], apply_u1_zdjk=apply_zdjk, apply_u6_5ban_amt=False,
        mkt_amt_map=rp["mkt_amt_t"], ice_3d_map=rp["ice_3d_max"],
    )
    sc_full = window_stats_ext(rs, lo_dt, hi_dt)["nav"]
    sc_26 = window_stats_ext(rs, "2026-01-01", hi_l)["nav"] if is_m3 else None
    return {"drop_n": len(dr), "add_n": len(ad), "casc_n": len(cascs), "stripCasc_nav": sc_full, "stripCasc_26nav": sc_26}


def eval_scenario(
    ctx: dict[str, Any], stk_map: dict[str, dict[str, Any]],
    base_res: dict[float, dict[str, dict[str, Any]]],
    v2_s5: pd.DataFrame, v3_s5: pd.DataFrame, t2_df: pd.DataFrame | None,
    rk2: Callable, rk3: Callable, tag: str, yield_mode: str = "plan_A",
    target_sid: str | None = None, fees: tuple[float, ...] = FEES,
) -> list[dict[str, Any]]:
    """Run M2+M3 across all 4 friction levels + 7 windows + de-cascading luck strip."""
    cache, base = ctx["cache"], ctx["base"]
    rp, prev_all = base["raw_pit"], base["prev_all"]
    hi_l = cache["cal_l"][-1]
    win_defs = [
        ("M2", False, "2021-11-16", "2024-12-31"),
        ("P1a", False, "2021-11-16", "2024-09-23"),
        ("P1b", False, "2024-09-24", "2024-12-31"),
        ("P2_2025", True, "2025-02-13", "2025-12-31"),
        ("P3_2026_OOS", True, "2026-01-01", hi_l),
        ("P4_26H2", True, "2026-07-01", hi_l),
        ("M3", True, "2025-02-13", hi_l),
    ]
    rows: list[dict[str, Any]] = []
    for fb in fees:
        r2 = run_s5_tier2_forward_mirror(base["assets"], v2_s5, t2_df, stk_map, rk2, cache["cal_h"], prev_all, rp["hs300_map"], fee_bps=fb, preempt_bps=30.0, yield_mode=yield_mode, ice_3d_map=rp["ice_3d_max"])
        r3 = run_s5_tier2_forward_mirror(base["assets"], v3_s5, t2_df, stk_map, rk3, cache["cal_l"], prev_all, rp["hs300_map"], fee_bps=fb, preempt_bps=30.0, yield_mode=yield_mode, zdjk_fn=base["zdjk_fn"], apply_u1_zdjk=True, apply_u6_5ban_amt=False, mkt_amt_map=rp["mkt_amt_t"], ice_3d_map=rp["ice_3d_max"])
        lk2 = strip_luck_t2_forward(ctx, stk_map, base_res[fb]["r2"]["tdf"], v2_s5, t2_df, r2["tdf"], rk2, cache["cal_h"], fb, yield_mode, False, target_sid, hi_l, False)
        lk3 = strip_luck_t2_forward(ctx, stk_map, base_res[fb]["r3"]["tdf"], v3_s5, t2_df, r3["tdf"], rk3, cache["cal_l"], fb, yield_mode, True, target_sid, hi_l, True)
        for wnm, is_m3, lo, hi in win_defs:
            rr, lk = (r3, lk3) if is_m3 else (r2, lk2)
            m = window_stats_ext(rr, lo, hi, target_sid=target_sid)
            sc_nav = m["nav"]
            if lk["casc_n"] > 0:
                sc_nav = lk["stripCasc_26nav"] if wnm == "P3_2026_OOS" else (lk["stripCasc_nav"] if wnm in ("M2", "M3") else np.nan)
            rows.append({
                "tag": tag, "yield_mode": yield_mode, "fee_bps": int(fb), "period": wnm,
                **m, "drop_n": lk["drop_n"], "casc_n": lk["casc_n"], "stripCasc_nav": sc_nav,
                "blk_n": len(rr["blocked_events"]), "untrig_y_n": rr["pit_checks"]["t2_yield_untrig"],
            })
    return rows
