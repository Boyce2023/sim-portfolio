#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step1_build_unified_ledger_and_features.py — Build unified S6.1 14-strategy ledger & causal prior-surge features."""
from __future__ import annotations

import json
import os
import pickle
import sys
import time
from pathlib import Path
from typing import Any

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd

CUR = Path(__file__).resolve().parent
SIM = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio")
W4D_PKL = SIM / "backtests_astock/rd_grand_marathon_s6_20261214/w4d_capital_and_ablation/w4d_s5_plus_cache.pkl"
S5_PKL = SIM / "backtests_astock/rd_lingering_dragon_repeat_20261214/w3_integration/s5_p13_baseline_cache.pkl"
S6_PKL = SIM / "backtests_astock/rd_duli_kayidong_transient_20261215/_cache/s6_ext_2026_1214.pkl"
ABN_NOSW_PQ = SIM / "backtests_astock/rd_grand_marathon_s6_20261214/w4c_switches_and_regimes/_cache/abn_combo_v3_nosw.parquet"
D4B_OPT_PQ = SIM / "backtests_astock/rd_subacct_v3_opt_20261214/track3_20cm_4b/duli4b/opt_trades.parquet"
D20_OPT_PQ = SIM / "backtests_astock/rd_subacct_v3_opt_20261214/track3_20cm_4b/duli20cm/opt_trades.parquet"
KD_DIR = SIM / "backtests_astock/rd_duli_kayidong_transient_20261215"

for _p in (CUR, KD_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import _prior_surge_lib as psl  # noqa: E402
import _prior_surge_features as psf  # noqa: E402


def _build_kayidong_abn95(s6: dict[str, Any]) -> pd.DataFrame:
    import _lib_transient as lt
    import _lib_prewave as lp
    import _lib_sim as ls
    from step1_2026_sensitivity_and_trades import _build_trades_2026

    bms, _, _, _ = lp.load_indices()
    cal_full = s6["cal_full"]
    imaps = {k: np.array([float(bms[k].get(d, 0.0)) for d in cal_full], dtype=np.float64) for k in ("60", "00")}
    pool = pd.read_parquet(lt.PREV_PW / "_cache/prewave_mother_pool.parquet")
    pool_26 = pool[pool["t1_date"] >= "2026-01-01"].copy().reset_index(drop=True)
    oh = pd.read_parquet(lt.PREV_PW / "_cache/prewave_cand_ohlc.parquet")
    stk_pw = ls.build_stk_dict(oh[oh["date"] >= "2025-12-01"].copy().reset_index(drop=True), cal_full)
    mask = (
        pool_26["a14_t_ok"]
        & (pool_26["sp10_t"] > 0.0)
        & (pool_26["wave_class"] == "PreWave_1_8d")
        & (pool_26["mkt_t"] >= 1.3)
        & pool_26["streak"].between(3, 5)
        & (pool_26["sp10_t"] <= 12.0)
    )
    return _build_trades_2026(
        pool_26, stk_pw, imaps, False,
        {"hold_cap": 2, "zt_ride": False, "abn_dev": 0.95, "weak_open_cut": -0.05},
        mask,
    )


def _ret_from_net80(nr80: float) -> tuple[float, float, float]:
    gr = (1.0 + float(nr80)) / 0.992 - 1.0
    nr120 = (1.0 + gr) * 0.988 - 1.0
    return float(gr), float(nr80), float(nr120)


def collect_all_ledgers() -> tuple[pd.DataFrame, dict[str, Any]]:
    w4d = pickle.load(open(W4D_PKL, "rb"))
    s5 = pickle.load(open(S5_PKL, "rb"))
    s6 = pickle.load(open(S6_PKL, "rb"))
    prev_all = {**s5["prev_all"], **s6["prev_all"]}
    mkt_amt_t = {**s5["mkt_amt_t"], **s6["mkt_amt_t"]}

    # Main S6.1 pools: M2 (2021..2024) + M3 (2025..2026-12-03) + Dec extension (2026-12-04..2026-12-10)
    v2 = w4d["v2_plus_a"].copy()
    v3 = w4d["v3_plus_a"].copy()
    v3_dec = s6["v3_ext"][s6["v3_ext"]["buy_date"] > "2026-12-03"].copy()
    main_all = pd.concat([v2, v3, v3_dec], ignore_index=True)

    rows: list[dict[str, Any]] = []

    # 1) 9 Permanent Main Strategies (triggered only)
    perm_main = {"s_3to4", "s_high", "s_2to3", "s_4to5", "s_1to2", "s_fangong", "s_20cm_l4_v11", "s_20cm_l2_inst", "s_20cm_l1_lowopen"}
    trig = main_all[(~main_all["is_untrig"].astype(bool)) & main_all["sid"].isin(perm_main)].copy()
    for r in trig.itertuples(index=False):
        sid = str(r.sid)
        bd = str(r.buy_date)[:10]
        sd = str(r.sig_date)[:10] if pd.notna(r.sig_date) else prev_all.get(bd, "")
        ed = str(r.exit_date)[:10]
        gr, n80, n120 = _ret_from_net80(float(r.net_ret))
        mt = float(mkt_amt_t.get(prev_all.get(bd, sd), np.nan))
        if sid == "s_fangong" and pd.notna(getattr(r, "legs_json", None)):
            legs = json.loads(r.legs_json)
            rows.append({
                "strategy_id": "s_fangong", "is_transient": False, "in_active_window": True,
                "sig_date": sd, "buy_date": bd, "exit_date": ed,
                "code6": str(r.code6), "name": str(r.name), "mkt": "20cm",
                "gross_ret": gr, "net_ret_080": n80, "net_ret_120": n120,
                "mkt_t1_T": mt, "legs_codes": "|".join(str(x["code6"]).zfill(6) for x in legs),
                "orig_sp10": np.nan, "orig_sp30": np.nan,
            })
            for lg in legs:
                l_gr, l_n80, l_n120 = _ret_from_net80(float(lg["net_ret"]))
                rows.append({
                    "strategy_id": "s_fangong_legs", "is_transient": False, "in_active_window": True,
                    "sig_date": sd, "buy_date": bd, "exit_date": str(lg["exit_date"])[:10],
                    "code6": str(lg["code6"]).zfill(6), "name": str(lg["name"]), "mkt": "20cm",
                    "gross_ret": l_gr, "net_ret_080": l_n80, "net_ret_120": l_n120,
                    "mkt_t1_T": mt, "legs_codes": "",
                    "orig_sp10": np.nan, "orig_sp30": np.nan,
                })
        else:
            rows.append({
                "strategy_id": sid, "is_transient": False, "in_active_window": True,
                "sig_date": sd, "buy_date": bd, "exit_date": ed,
                "code6": str(r.code6).zfill(6), "name": str(r.name), "mkt": str(getattr(r, "plate", "")),
                "gross_ret": gr, "net_ret_080": n80, "net_ret_120": n120,
                "mkt_t1_T": mt, "legs_codes": "",
                "orig_sp10": float(getattr(r, "space_10d100_t1", np.nan)),
                "orig_sp30": float(getattr(r, "space_30d200_t1", np.nan)),
            })

    # 2) Permanent Tier-2 Strategy: s_abn12 (all 5Y nosw + >=1.3T live gated)
    abn_nosw = pd.read_parquet(ABN_NOSW_PQ)
    for r in abn_nosw.itertuples(index=False):
        bd = str(r.buy_date)[:10]
        sd = str(r.sig_date)[:10]
        mt = float(r.t1_mkt_t)
        base_d = {
            "is_transient": False, "sig_date": sd, "buy_date": bd, "exit_date": str(r.exit_date)[:10],
            "code6": str(r.code6).zfill(6), "name": str(r.name), "mkt": str(r.mkt),
            "gross_ret": float(r.gross_ret), "net_ret_080": float(r.net_ret_080), "net_ret_120": float(r.net_ret_120),
            "mkt_t1_T": mt, "legs_codes": "", "orig_sp10": np.nan, "orig_sp30": np.nan,
        }
        rows.append({**base_d, "strategy_id": "s_abn12", "in_active_window": True})
        if mt >= 1.3:
            rows.append({**base_d, "strategy_id": "s_abn12_ge13T", "in_active_window": (bd >= "2025-01-01")})

    # 3) Transient 1: s_5ban (active 2026-07+, [1.3T, 2.2T))
    for r in main_all[(main_all["sid"] == "s_5ban") & (main_all["buy_date"] >= "2026-07-01")].itertuples(index=False):
        bd = str(r.buy_date)[:10]
        sd = str(r.sig_date)[:10]
        gr, n80, n120 = _ret_from_net80(float(r.net_ret))
        mt = float(mkt_amt_t.get(prev_all.get(bd, sd), np.nan))
        rows.append({
            "strategy_id": "s_5ban", "is_transient": True, "in_active_window": True,
            "sig_date": sd, "buy_date": bd, "exit_date": str(r.exit_date)[:10],
            "code6": str(r.code6).zfill(6), "name": str(r.name), "mkt": "10cm",
            "gross_ret": gr, "net_ret_080": n80, "net_ret_120": n120,
            "mkt_t1_T": mt, "legs_codes": "",
            "orig_sp10": float(getattr(r, "space_10d100_t1", np.nan)),
            "orig_sp30": float(getattr(r, "space_30d200_t1", np.nan)),
        })

    # 4) Transient 2: s_duli_kayidong (active 2026-10+ [1.3T, 2.2T); 2026 >=1.3T ref)
    kd = _build_kayidong_abn95(s6)
    for r in kd.itertuples(index=False):
        bd = str(r.buy_date)[:10]
        mt = float(r.mkt_t)
        in_act = (bd >= "2026-10-01") and (1.3 <= mt < 2.2)
        rows.append({
            "strategy_id": "s_duli_kayidong", "is_transient": True, "in_active_window": in_act,
            "sig_date": str(r.orig_sig_date)[:10], "buy_date": bd, "exit_date": str(r.exit_date)[:10],
            "code6": str(r.code6).zfill(6), "name": str(r.name), "mkt": "10cm",
            "gross_ret": float(r.gross_ret), "net_ret_080": float(r.net_ret_080), "net_ret_120": float(r.net_ret_120),
            "mkt_t1_T": mt, "legs_codes": "", "orig_sp10": float(r.sp10_t), "orig_sp30": float(r.sp30_t),
        })

    # 5) Transient 3: s_duli_4b (active 2026-10+, d4b_opt + 601579 会稽山)
    d4b_opt = pd.read_parquet(D4B_OPT_PQ)
    d4b_dec = s6["t2_d4b"][s6["t2_d4b"]["buy_date"] > "2026-12-10"].copy()
    for r in d4b_opt[d4b_opt["buy_date"] >= "2026-01-01"].itertuples(index=False):
        bd = str(r.buy_date)[:10]
        rows.append({
            "strategy_id": "s_duli_4b", "is_transient": True, "in_active_window": (bd >= "2026-10-01"),
            "sig_date": str(r.sig_date)[:10], "buy_date": bd, "exit_date": str(r.exit_date)[:10],
            "code6": str(r.code6).zfill(6), "name": str(r.name), "mkt": "10cm",
            "gross_ret": float(r.gross_ret), "net_ret_080": float(r.net_ret_080), "net_ret_120": float(r.net_ret_120),
            "mkt_t1_T": float(r.t1_mkt_t), "legs_codes": "", "orig_sp10": float(r.sp10), "orig_sp30": float(r.sp30),
        })
    for r in d4b_dec.itertuples(index=False):
        bd = str(r.buy_date)[:10]
        gr, n80, n120 = float(r.gross_ret), float(r.net_ret), (1.0 + float(r.gross_ret)) * 0.988 - 1.0
        mt = float(mkt_amt_t.get(prev_all.get(bd, bd), np.nan))
        rows.append({
            "strategy_id": "s_duli_4b", "is_transient": True, "in_active_window": (bd >= "2026-10-01"),
            "sig_date": str(r.sig_date)[:10], "buy_date": bd, "exit_date": str(r.exit_date)[:10],
            "code6": str(r.code6).zfill(6), "name": str(r.name), "mkt": "10cm",
            "gross_ret": gr, "net_ret_080": n80, "net_ret_120": n120,
            "mkt_t1_T": mt, "legs_codes": "", "orig_sp10": np.nan, "orig_sp30": np.nan,
        })

    # 6) Transient 4: s_duli_20cm (active 2026-07+, >=1.7T + L6b ON; also unswitched 2026 ref)
    d20_opt = pd.read_parquet(D20_OPT_PQ)
    for r in d20_opt[d20_opt["buy_date"] >= "2026-01-01"].itertuples(index=False):
        bd = str(r.buy_date)[:10]
        mt = float(r.t1_mkt_t)
        l6 = bool(r.l6b_on)
        base_d = {
            "is_transient": True, "sig_date": str(r.sig_date)[:10], "buy_date": bd, "exit_date": str(r.exit_date)[:10],
            "code6": str(r.code6).zfill(6), "name": str(r.name), "mkt": "20cm",
            "gross_ret": float(r.gross_ret), "net_ret_080": float(r.net_ret_080), "net_ret_120": float(r.net_ret_120),
            "mkt_t1_T": mt, "legs_codes": "", "orig_sp10": np.nan, "orig_sp30": np.nan,
        }
        rows.append({**base_d, "strategy_id": "s_duli_20cm_nosw", "in_active_window": (bd >= "2026-07-01")})
        if l6 and mt >= 1.7:
            rows.append({**base_d, "strategy_id": "s_duli_20cm", "in_active_window": (bd >= "2026-07-01")})

    df = pd.DataFrame(rows).sort_values(["strategy_id", "buy_date", "code6"]).reset_index(drop=True)
    return df, {"w4d": w4d, "s5": s5, "s6": s6, "prev_all": prev_all, "mkt_amt_t": mkt_amt_t}


def main() -> None:
    t0 = time.time()
    df, caches = collect_all_ledgers()
    print(f"Collected unified ledger: {len(df)} rows across {df['strategy_id'].nunique()} series in {time.time()-t0:.1f}s")

    # Collect all unique stock codes (including s_fangong legs & t2_abn)
    all_codes: set[str] = set()
    for r in df.itertuples(index=False):
        if r.legs_codes:
            all_codes.update(r.legs_codes.split("|"))
        else:
            all_codes.add(str(r.code6).zfill(6))
    for k in ("v2_plus_a", "v3_plus_a"):
        for r in caches["w4d"][k].itertuples(index=False):
            c = str(r.code6)
            if "|" in c:
                all_codes.update(x.zfill(6) for x in c.split("|"))
            elif c.isdigit():
                all_codes.add(c.zfill(6))
    for r in caches["s6"]["v3_ext"].itertuples(index=False):
        c = str(r.code6)
        if "|" in c:
            all_codes.update(x.zfill(6) for x in c.split("|"))
        elif c.isdigit():
            all_codes.add(c.zfill(6))
    all_codes.update(caches["s6"]["t2_abn"]["code6"].astype(str).str.zfill(6))
    all_codes.update(caches["s6"]["t2_d4b"]["code6"].astype(str).str.zfill(6))

    stk_map = psl.load_unified_stock_series(all_codes)
    _, idx_d2i, imaps = psl.load_index_context()
    abn_cache: dict[str, tuple[dict[str, float], dict[str, float]]] = {}
    for c6, stk in stk_map.items():
        p2 = c6[:2]
        imap = imaps.get(p2, imaps["60"])
        abn_cache[c6] = psf.compute_abn_for_stock(stk["dates"], stk["ac"], stk["ld"], idx_d2i, imap)
    print(f"Loaded stock series & causal abnormal space for {len(stk_map)} codes in {time.time()-t0:.1f}s")

    # Compute causal prior-surge features for every row
    feat_rows: list[dict[str, Any]] = []
    leg_feat_map: dict[tuple[str, str], dict[str, Any]] = {}

    for r in df.itertuples(index=False):
        sd = str(r.sig_date)[:10]
        sid = str(r.strategy_id)
        if sid == "s_fangong" and r.legs_codes:
            sub_feats = []
            for lc6 in r.legs_codes.split("|"):
                stk = stk_map[lc6]
                i_sig = stk["d2i"][sd]
                sp10_m, sp30_m = abn_cache[lc6]
                sub_feats.append(psf.extract_prior_surge_features(stk, i_sig, "s_fangong_legs", sp10_m, sp30_m))
            agg: dict[str, Any] = {
                "sig_streak_actual": int(max(f["sig_streak_actual"] for f in sub_feats)),
                "ws_date": sub_feats[0]["ws_date"],
                "curr_wave_len": int(np.mean([f["curr_wave_len"] for f in sub_feats])),
                "prior_trough_date_20d": "",
                "prior_peak_date_20d": "",
            }
            for k in sub_feats[0].keys():
                if k in agg or isinstance(sub_feats[0][k], str):
                    continue
                vals = [float(f[k]) for f in sub_feats if pd.notna(f[k])]
                agg[k] = float(np.mean(vals)) if vals else np.nan
            for w in (10, 15, 20):
                agg[f"prior_max_runup_{w}d_maxleg"] = float(max(f[f"prior_max_runup_{w}d"] for f in sub_feats))
                agg[f"prior_max_streak_{w}d"] = int(max(f[f"prior_max_streak_{w}d"] for f in sub_feats))
            feat_rows.append(agg)
        else:
            c6 = str(r.code6).zfill(6)
            stk = stk_map[c6]
            i_sig = stk["d2i"][sd]
            sp10_m, sp30_m = abn_cache[c6]
            f = psf.extract_prior_surge_features(stk, i_sig, sid, sp10_m, sp30_m)
            feat_rows.append(f)
            leg_feat_map[(sd, c6)] = f

    fdf = pd.DataFrame(feat_rows)
    out = pd.concat([df.reset_index(drop=True), fdf.reset_index(drop=True)], axis=1)

    # Parity check against cache orig_sp10 where non-null
    chk = out[out["orig_sp10"].notna() & out["sp10_sig"].notna()]
    diff_sp10 = np.abs(chk["orig_sp10"] - chk["sp10_sig"])
    print(f"sp10 parity vs cache (n={len(chk)}): median_abs_diff={diff_sp10.median():.4f}, p95={diff_sp10.quantile(0.95):.4f}")

    out_pq = CUR / "unified_trades_with_prior_surge.parquet"
    out.to_parquet(out_pq, index=False)

    # Enrich portfolio simulation pools with causal prior_surge features for Step 3
    def _attach_pool(df_p: pd.DataFrame, is_t2: bool = False) -> pd.DataFrame:
        d = df_p.copy()
        run20, run15, run10, stk20, zt20, dd20 = [], [], [], [], [], []
        prev_all = caches["prev_all"]
        for r in d.itertuples(index=False):
            bd = str(r.buy_date)[:10]
            sd_raw = getattr(r, "sig_date", None)
            sd = str(sd_raw)[:10] if (sd_raw is not None and pd.notna(sd_raw) and str(sd_raw)[:4].isdigit()) else prev_all.get(bd, "")
            sid_r = str(getattr(r, "sid", getattr(r, "strategy", "")))
            c6_r = str(r.code6)
            if "|" in c6_r:
                # s_fangong basket: mean runup across legs
                fs = []
                for lc6 in c6_r.split("|"):
                    lc6 = lc6.zfill(6)
                    if lc6 in stk_map and sd in stk_map[lc6]["d2i"]:
                        fs.append(psf.extract_prior_surge_features(stk_map[lc6], stk_map[lc6]["d2i"][sd], "s_fangong_legs", *abn_cache[lc6]))
                run20.append(float(np.mean([x["prior_max_runup_20d"] for x in fs])) if fs else 0.0)
                run15.append(float(np.mean([x["prior_max_runup_15d"] for x in fs])) if fs else 0.0)
                run10.append(float(np.mean([x["prior_max_runup_10d"] for x in fs])) if fs else 0.0)
                stk20.append(int(max(x["prior_max_streak_20d"] for x in fs)) if fs else 0)
                zt20.append(float(np.mean([x["prior_zt_cnt_20d"] for x in fs])) if fs else 0.0)
                dd20.append(float(np.mean([x["prior_peak_dd_20d"] for x in fs])) if fs else 0.0)
            else:
                c6 = c6_r.zfill(6)
                eff_sid = "s_abn12" if is_t2 and "abn" in sid_r.lower() else ("s_duli_4b" if is_t2 and "d4b" in sid_r.lower() else sid_r)
                if c6 in stk_map and sd in stk_map[c6]["d2i"]:
                    f = psf.extract_prior_surge_features(stk_map[c6], stk_map[c6]["d2i"][sd], eff_sid, *abn_cache[c6])
                    run20.append(f["prior_max_runup_20d"])
                    run15.append(f["prior_max_runup_15d"])
                    run10.append(f["prior_max_runup_10d"])
                    stk20.append(f["prior_max_streak_20d"])
                    zt20.append(f["prior_zt_cnt_20d"])
                    dd20.append(f["prior_peak_dd_20d"])
                else:
                    run20.append(0.0); run15.append(0.0); run10.append(0.0); stk20.append(0); zt20.append(0.0); dd20.append(0.0)
        d["prior_max_runup_20d"] = run20
        d["prior_max_runup_15d"] = run15
        d["prior_max_runup_10d"] = run10
        d["prior_max_streak_20d"] = stk20
        d["prior_zt_cnt_20d"] = zt20
        d["prior_peak_dd_20d"] = dd20
        return d

    abn_all = pd.read_parquet(ABN_NOSW_PQ)
    abn_13 = abn_all[abn_all["t1_mkt_t"] >= 1.3].copy()
    pools = {
        "v2_plus_a": _attach_pool(caches["w4d"]["v2_plus_a"]),
        "v3_plus_a": _attach_pool(caches["w4d"]["v3_plus_a"]),
        "v3_ext": _attach_pool(caches["s6"]["v3_ext"]),
        "t2_abn_all": _attach_pool(abn_13, is_t2=True),
        "t2_d4b_26": _attach_pool(caches["s6"]["t2_d4b"], is_t2=True),
    }
    pickle.dump(pools, open(CUR / "portfolio_pools_enriched.pkl", "wb"))

    print(f"Saved {out_pq} ({len(out)} rows) in {time.time()-t0:.1f}s")
    print(out.groupby(["strategy_id", "is_transient", "in_active_window"]).size().to_string())


if __name__ == "__main__":
    main()
