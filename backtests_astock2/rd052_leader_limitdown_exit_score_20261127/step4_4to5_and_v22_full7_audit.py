#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
RD052 Step 4: 7th Strategy (`4to5` 四进五) Standalone & Full 7-Strategy V22 Integration Audit
  - Covers `4to5` across: SJ114_7f_DtDefer (37 raw / 33 slot), SJ114_E4_DtDefer (37/33),
    StrictJianchi_37 (`_cache_g1_strict_jianchi_raw.parquet`), G1_FixPIT_120 (32/15), G1_Base_V20_114 (109/52)
  - Fetches any missing 5m bars via Baostock (proxy unset) into rd052_5m_bars_cache.parquet
  - Evaluates Scenarios 1, 2, 3 and Exit Risk Scorecard on `4to5` and 7-Strategy Combined Pool (1,195 trades)
  - Evaluates full portfolio rotation (Table A Locked-Buy, Table B Dynamic 1-Slot & 2-Slot, 0/50/100bps)
    on BOTH `Pure_V21_P2_SJ114` (P5 SSOT) and `V22_Champion_7Strat` (V21+P2+DirA+SJ114_7f_DtDefer@Pos5)
  - Verifies 2024-12-31 physical truncation zero-leakage (`max_abs_diff == 0.0`)
"""
import os
for _k in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy", "ALL_PROXY", "all_proxy",
           "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    if "PROXY" in _k.upper():
        os.environ.pop(_k, None)
    else:
        os.environ[_k] = "1"

import gc
import json
import math
import pickle
import resource
import sys
import time
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

ROOT = "/Users/huaichuaibeimeng/claude-projects"
SIM = f"{ROOT}/sim-portfolio"
OUT_DIR = f"{SIM}/backtests_astock2/rd052_leader_limitdown_exit_score_20261127"
RD038 = f"{SIM}/backtests_astock2/rd038_grand_bundle_assembly_20261126"
RD048 = f"{SIM}/backtests_astock2/rd048_4small_gems_polish_integration_20261126"
RD049 = f"{SIM}/backtests_astock2/rd049_traffic_light_granular_20261126"
P1A = f"{SIM}/backtests_astock/v22_grand_convergence_20261126/p1a_3to4_4to5_mutual"
P2 = f"{SIM}/backtests_astock/v22_grand_convergence_20261126/p2_rd049_falsekill_audit"
P3 = f"{SIM}/backtests_astock/v22_grand_convergence_20261126/p3_v22_grand_assembly"

for p in (OUT_DIR, RD038, RD048, RD049, P1A, P2, P3):
    if p not in sys.path:
        sys.path.insert(0, p)

import _rd038_engine as eng
import _rd049_common as cm49
import _rd048_w2_lib as w2
import _v22_engine as v22
import step1_build_pit_leaders_and_holdings as s1
import step2_fetch_5m_and_scenarios as s2
import step3_exit_scorecard_and_portfolio_sim as s3

CACHE_5M_PQ = f"{OUT_DIR}/rd052_5m_bars_cache.parquet"


def rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0), 1)


def load_4to5_variants() -> dict[str, pd.DataFrame]:
    """Load all 4to5 ledgers and standardize columns for PIT holding-day expansion."""
    g1_jc = pd.read_parquet(f"{RD048}/_cache_g1_strict_jianchi_raw.parquet")
    gem1 = pd.read_parquet(f"{RD048}/wave1a_gem1_gem3/rd048_gem1_trades.parquet")
    with open(f"{P3}/_cache/v22_dirb_ledgers_full.pkl", "rb") as f:
        dirb = pickle.load(f)["ledgers"]

    raw_variants = {
        "SJ114_7f_DtDefer_raw": dirb["SJ114_7f_DtDefer"]["raw"].copy(),
        "SJ114_7f_DtDefer_slot": dirb["SJ114_7f_DtDefer"]["slot"].copy(),
        "SJ114_E4_DtDefer_raw": dirb["SJ114_E4_DtDefer"]["raw"].copy(),
        "SJ114_E4_DtDefer_slot": dirb["SJ114_E4_DtDefer"]["slot"].copy(),
        "StrictJianchi_37": g1_jc.copy(),
        "G1_FixPIT_120_raw": gem1[(gem1["variant"] == "G1_FixPIT_120") & (gem1["is_single_slot"] == False)].copy(),
        "G1_FixPIT_120_slot": gem1[(gem1["variant"] == "G1_FixPIT_120") & (gem1["is_single_slot"] == True)].copy(),
        "G1_Base_V20_114_raw": gem1[(gem1["variant"] == "G1_Base_V20_114") & (gem1["is_single_slot"] == False)].copy(),
        "G1_Base_V20_114_slot": gem1[(gem1["variant"] == "G1_Base_V20_114") & (gem1["is_single_slot"] == True)].copy(),
    }

    std_variants = {}
    for vname, df in raw_variants.items():
        d = df.copy()
        d["code"] = d["code"].astype(str).str.zfill(6)
        d["buy_date"] = d["buy_date"].astype(str).str[:10]
        d["exit_date"] = d["exit_date"].astype(str).str[:10]
        d["buy_hhmm"] = pd.to_numeric(d.get("buy_hhmm", 925), errors="coerce").fillna(925).astype(int)
        d["exit_hhmm"] = pd.to_numeric(d.get("exit_hhmm", 1500), errors="coerce").fillna(1500).astype(int)
        d["strategy"] = "4to5"
        d["pool_layer"] = vname
        d["is_pass_official"] = 1
        d["is_v20_slot1"] = 0
        d["plate"] = ""
        d["exit_reason"] = d.get("exit_reason", pd.Series([""] * len(d))).fillna("").astype(str)
        if "v20_score" not in d.columns:
            d["v20_score"] = pd.to_numeric(d.get("score", 114.0), errors="coerce").fillna(114.0)
        if "buy_price" not in d.columns:
            d["buy_price"] = pd.to_numeric(d.get("buy_price_val", np.nan), errors="coerce")
        if "exit_price" not in d.columns:
            d["exit_price"] = np.nan
        if "net_ret_030" not in d.columns:
            d["net_ret_030"] = pd.to_numeric(d["net_ret"], errors="coerce")
        for col_f in ("net_ret_050", "net_ret_080"):
            if col_f not in d.columns:
                fv = float(col_f[-3:]) / 10000.0
                d[col_f] = (1.0 + d["net_ret_030"].to_numpy(float)) / (1.0 - 0.0030) * (1.0 - fv) - 1.0
        d["net_ret_native"] = pd.to_numeric(d.get("net_ret", d["net_ret_030"]), errors="coerce")
        d["trade_uid"] = [f"4to5|{vname}|{r.buy_date}|{r.code}" for r in d.itertuples(index=False)]
        std_variants[vname] = d
    return std_variants, raw_variants


def build_4to5_holding_days(std_variants: dict[str, pd.DataFrame], end_cutoff: str | None = None) -> pd.DataFrame:
    """Build strictly PIT holding-day rows for all 4to5 variants using Step 1 market state."""
    ms = s1.build_pit_market_state(end_cutoff=end_cutoff)
    # Deduplicate (buy_date, exit_date, code) for leader computation, then expand back per variant
    frames = []
    for vname, df_v in std_variants.items():
        # Fill missing buy_price from stock_day open(buy_date) if needed
        d_use = df_v.copy()
        bps = []
        eps = []
        for r in d_use.itertuples(index=False):
            bi = ms["lookup_idx"](r.buy_date, r.code)
            ei = ms["lookup_idx"](r.exit_date, r.code)
            bp = float(r.buy_price) if pd.notna(r.buy_price) and float(r.buy_price) > 0 else (float(ms["open"][bi]) if bi is not None else np.nan)
            # Reconstruct exact adjusted exit price from net_ret_030 & buy_price if exit_price missing
            if pd.notna(r.exit_price) and float(r.exit_price) > 0:
                ep = float(r.exit_price)
            elif bi is not None and ei is not None and np.isfinite(bp):
                gr = (1.0 + float(r.net_ret_030)) / 0.997 - 1.0
                ep = bp * float(ms["adj"][bi]) * (1.0 + gr) / float(ms["adj"][ei])
            else:
                ep = np.nan
            bps.append(bp)
            eps.append(ep)
        d_use["buy_price"] = bps
        d_use["exit_price"] = eps
        hd, _ = s1.build_holding_days_dataset(d_use, ms, end_cutoff=end_cutoff)
        hd["variant"] = vname
        frames.append(hd)
    out = pd.concat(frames, ignore_index=True)
    return out


def fetch_missing_5m_for_4to5(hold_45: pd.DataFrame) -> dict[tuple[str, str], np.ndarray]:
    """Load existing 5m cache + fetch any missing Scenario 3 pairs for 4to5 via Baostock."""
    s3 = hold_45[(hold_45["hold_offset"] >= 1) & ~((hold_45["is_exit_day"]) & (hold_45["exit_hhmm"] == 925))].copy()
    pairs = set()
    raw_px_map = {}
    for r in s3.itertuples(index=False):
        raw_px_map[(r.c6, r.hold_d)] = (float(r.my_open), float(r.my_close))
    for pfx in ("cbl1", "cbl2", "cal", "ind", "mkt"):
        m = s3[s3[f"{pfx}_hit_ld_d"] & (~s3[f"{pfx}_is_ld_opn_d"])]
        for r in m.itertuples(index=False):
            pairs.add((r.c6, r.hold_d))
            lc6 = getattr(r, f"{pfx}_c6")
            if lc6:
                pairs.add((lc6, r.hold_d))

    # Load all existing rd052_5m_bars_cache
    cdf = pd.read_parquet(CACHE_5M_PQ)
    cdf["c6"] = cdf["c6"].astype(str).str.zfill(6)
    cdf["dt"] = cdf["dt"].astype(str).str[:10]
    bars = {}
    for (c6, dt), g in cdf.sort_values(["c6", "dt", "hhmm_int"]).groupby(["c6", "dt"], sort=False):
        bars[(c6, dt)] = g[["hhmm_int", "open", "high", "low", "close", "volume", "amount"]].to_numpy(np.float64)

    rem = sorted(pairs - set(bars.keys()))
    print(f"[Step4] 4to5 S3 5m pairs needed={len(pairs)} | already cached={len(pairs)-len(rem)} | Baostock to fetch={len(rem)}", flush=True)
    if rem:
        import baostock as bs
        lg = bs.login()
        assert lg.error_code == "0", f"Baostock login failed: {lg.error_msg}"
        added_rows = []
        for idx_i, (c6, dt) in enumerate(rem, 1):
            bs_code = s2.to_bs_code(c6)
            rs = bs.query_history_k_data_plus(
                bs_code, "date,time,code,open,high,low,close,volume,amount",
                start_date=dt, end_date=dt, frequency="5", adjustflag="3",
            )
            if rs.error_code == "0" and rs.data:
                arr_rows = []
                for row in rs.data:
                    hh = int(str(row[1])[8:12])
                    arr_rows.append([hh, float(row[3]), float(row[4]), float(row[5]), float(row[6]), float(row[7] or 0.0), float(row[8] or 0.0)])
                arr = np.array(arr_rows, dtype=np.float64)
                arr = arr[np.argsort(arr[:, 0])]
                bars[(c6, dt)] = arr
                for r in arr:
                    added_rows.append((c6, dt, int(r[0]), float(r[1]), float(r[2]), float(r[3]), float(r[4]), float(r[5]), float(r[6])))
        bs.logout()
        if added_rows:
            cdf_new = pd.concat([cdf, pd.DataFrame(added_rows, columns=cdf.columns)], ignore_index=True)
            cdf_new = cdf_new.drop_duplicates(["c6", "dt", "hhmm_int"]).sort_values(["c6", "dt", "hhmm_int"]).reset_index(drop=True)
            cdf_new.to_parquet(CACHE_5M_PQ, index=False)
            print(f"[Step4] Updated {CACHE_5M_PQ} (+{len(added_rows)} rows, {len(bars)} pairs total)", flush=True)
    return bars


def eval_4to5_scenarios(hold_45: pd.DataFrame, bars: dict) -> tuple[dict, pd.DataFrame]:
    """Run S1, S2, S3, and Exit Risk Scorecard across all 4to5 variants."""
    summary = {}
    sc_rows = []

    for vname, sub_v in hold_45.groupby("variant", sort=False):
        # 1. Q8 coverage
        t0 = sub_v[sub_v["hold_offset"] == 0].copy()
        t1_lu = sub_v[sub_v["hold_offset"] == 1].set_index("trade_uid")
        for col in ("my_ret_open_030", "my_is_ld_yizi", "my_open_pct", "is_exit_day", "exit_hhmm"):
            t0[f"tp1_{col}"] = t0["trade_uid"].map(t1_lu[col])
        t0["orig_already_tp1_925"] = (t0["tp1_is_exit_day"] == True) & (t0["tp1_exit_hhmm"] == 925)
        t0["can_sell_tp1_925"] = (~t0["tp1_my_is_ld_yizi"].fillna(True)) & t0["tp1_my_ret_open_030"].notna()
        t0["s1_ret_0bps"] = np.where(t0["can_sell_tp1_925"] & (~t0["orig_already_tp1_925"]), t0["tp1_my_ret_open_030"].fillna(t0["net_ret_030"]), t0["net_ret_030"])

        # S1 summary
        s1_dict = {}
        for pfx in ("cbl1", "cal", "ind", "mkt"):
            for sig_k, msk in [(f"{pfx}_cls_ld", t0[f"{pfx}_cls_ld_d"]), (f"{pfx}_cls_or_damian", t0[f"{pfx}_cls_ld_d"] | t0[f"{pfx}_is_broken_damian_d"])]:
                sm = t0[msk & (~t0["orig_already_tp1_925"])]
                s1_dict[sig_k] = s2.eval_early_exit_metrics(sm, "s1_ret_0bps")

        # S2 summary
        t1 = sub_v[(sub_v["hold_offset"] == 1) & ~((sub_v["is_exit_day"]) & (sub_v["exit_hhmm"] == 925))].copy()
        t1["can_sell_925"] = (~t1["my_is_ld_yizi"]) & t1["my_ret_open_030"].notna()
        t1["s2_ret_0bps"] = np.where(t1["can_sell_925"], t1["my_ret_open_030"], t1["net_ret_030"])
        s2_dict = {}
        for pfx in ("cbl1", "cal", "ind", "mkt"):
            for sig_k, msk in [(f"{pfx}_ld_open", t1[f"{pfx}_is_ld_opn_d"]), (f"{pfx}_nuke_le5", t1[f"{pfx}_opn_pct_d"] <= -5.0), (f"{pfx}_nuke_le7", t1[f"{pfx}_opn_pct_d"] <= -7.0)]:
                s2_dict[sig_k] = s2.eval_early_exit_metrics(t1[msk], "s2_ret_0bps")

        # S3 5m summary
        cand3 = sub_v[(sub_v["hold_offset"] >= 1) & ~((sub_v["is_exit_day"]) & (sub_v["exit_hhmm"] == 925))].copy()
        s3_dict = {}
        for pfx in ("cbl1", "cal", "ind", "mkt"):
            ev_list = []
            for r in cand3[cand3[f"{pfx}_hit_ld_d"] & (~cand3[f"{pfx}_is_ld_opn_d"])].itertuples(index=False):
                lc6 = getattr(r, f"{pfx}_c6")
                l_ld = float(getattr(r, f"{pfx}_ld_px_d"))
                lb, mb = bars.get((lc6, r.hold_d)), bars.get((r.c6, r.hold_d))
                if lb is None or mb is None or not np.isfinite(l_ld):
                    continue
                hm = lb[:, 3] <= l_ld + 0.005
                hi_i = int(np.argmax(hm)) if hm.any() else (int(np.argmin(lb[:, 3])) if lb[int(np.argmin(lb[:, 3])), 3] <= l_ld + 0.015 else -1)
                if hi_i < 0:
                    continue
                t_ld = int(lb[hi_i, 0])
                if t_ld >= 1500:
                    continue
                m_hh = mb[:, 0].astype(int)
                pn = np.searchsorted(m_hh, t_ld + 1)
                if pn >= len(mb):
                    continue
                t_sell = int(m_hh[pn])
                if r.is_exit_day and int(r.exit_hhmm) <= t_sell:
                    continue
                bn = mb[pn]
                sellable = not (np.isfinite(r.my_ld_px) and bn[2] <= float(r.my_ld_px) + 0.005)
                px_mid = 0.5 * (float(bn[1]) + float(bn[4]))
                r5m = ((px_mid * float(r.my_adj) / float(r.buy_px_adj)) * 0.997 - 1.0)
                ev_list.append({"trade_uid": r.trade_uid, "buy_date": r.buy_date, "net_ret_030": float(r.net_ret_030), "s3_ret_0bps": float(r.net_ret_030) if not sellable else r5m})
            ev_p = pd.DataFrame(ev_list).drop_duplicates("trade_uid") if ev_list else pd.DataFrame()
            s3_dict[pfx] = s2.eval_early_exit_metrics(ev_p, "s3_ret_0bps", "net_ret_030")

        # Scorecard events on this 4to5 variant
        ev_v = s3.compute_exit_scorecard_events(sub_v, bars)
        tr_base = t0[["trade_uid", "buy_date", "net_ret_030"]].copy()
        for rn, bps in [("SC_Full_60", 0.0), ("SC_Full_70", 0.0), ("SC_NoShield_60", 0.0), ("CBL1_Nuke7_T1", 0.0), ("SC_Full_60", 50.0)]:
            em = s3.resolve_rule_exit_for_trades(ev_v, rn, extra_slip_bps=bps)
            orig = tr_base["net_ret_030"].to_numpy(float)
            newr = np.array([em[r.trade_uid][2] if r.trade_uid in em else float(r.net_ret_030) for r in tr_base.itertuples(index=False)], dtype=float)
            diff = newr - orig
            n_mod = sum(1 for r in tr_base.itertuples(index=False) if r.trade_uid in em)
            sc_rows.append({
                "variant": vname, "rule": rn, "slip_bps": int(bps), "n_trades": len(tr_base), "n_modified": n_mod,
                "orig_mean_pct": round(float(orig.mean() * 100.0), 2),
                "new_mean_pct": round(float(newr.mean() * 100.0), 2),
                "delta_all_pp": round(float(diff.mean() * 100.0), 2),
                "delta_mod_pp": round(float(diff[diff != 0].mean() * 100.0), 2) if n_mod and np.any(diff != 0) else 0.0,
                "orig_nav": round(float(np.prod(1.0 + orig)), 4),
                "new_nav": round(float(np.prod(1.0 + newr)), 4),
            })

        summary[vname] = {
            "n_trades": int(len(t0)),
            "orig_mean_pct": round(float(t0["net_ret_030"].mean() * 100.0), 2),
            "orig_wr_pct": round(float((t0["net_ret_030"] > 0).mean() * 100.0), 1),
            "orig_nav": round(float(np.prod(1.0 + t0["net_ret_030"])), 4),
            "q8_cov_pct": {
                "cbl1": round(float(t0["cbl1_exists"].mean() * 100.0), 1),
                "cal": round(float(t0["cal_exists"].mean() * 100.0), 1),
                "ind": round(float(t0["ind_exists"].mean() * 100.0), 1),
                "mkt": round(float(t0["mkt_exists"].mean() * 100.0), 1),
            },
            "s1": s1_dict, "s2": s2_dict, "s3": s3_dict,
        }
    return summary, pd.DataFrame(sc_rows)


def patch_raw_4to5_with_exits(raw_4to5_df: pd.DataFrame, exit_map_45: dict[str, tuple[str, int, float]]) -> pd.DataFrame:
    """Patch 4to5 raw dataframe (keyed by (buy_date, code)) with causal early exits and exact MTM JSON."""
    out = raw_4to5_df.copy()
    if not exit_map_45:
        return out
    for idx in out.index:
        bd = str(out.at[idx, "buy_date"])[:10]
        c6 = str(out.at[idx, "code"]).zfill(6)
        key = f"{bd}|{c6}"
        if key not in exit_map_45:
            continue
        ned, neh, nnr030 = exit_map_45[key]
        ed = str(out.at[idx, "exit_date"])[:10]
        eh = int(out.at[idx, "exit_hhmm"])
        if (ned < ed) or (ned == ed and neh < eh):
            out.at[idx, "exit_date"] = ned
            out.at[idx, "exit_hhmm"] = neh
            nnr020 = w2.convert_ret_fee(nnr030, 0.0030, 0.0020)
            nnr050 = w2.convert_ret_fee(nnr030, 0.0030, 0.0050)
            nnr080 = w2.convert_ret_fee(nnr030, 0.0030, 0.0080)
            out.at[idx, "net_ret_030"] = nnr030
            if "net_ret_020" in out.columns:
                out.at[idx, "net_ret_020"] = nnr020
            if "net_ret_050" in out.columns:
                out.at[idx, "net_ret_050"] = nnr050
            if "net_ret_080" in out.columns:
                out.at[idx, "net_ret_080"] = nnr080
            out.at[idx, "net_ret"] = nnr030
            raw_m = json.loads(out.at[idx, "mtm_pairs_json"]) if out.at[idx, "mtm_pairs_json"] else []
            kept = [[dt_s, float(m)] for dt_s, m in raw_m if str(dt_s)[:10] < ned]
            vp = 1.0
            for _, m in kept:
                vp *= m
            kept.append([ned, float((1.0 + nnr030) / vp if vp > 1e-9 else (1.0 + nnr030))])
            out.at[idx, "mtm_pairs_json"] = json.dumps(kept)
    return out


def run_v22_7strat_dual_slot(c_mod: dict, raw_4to5_mod: pd.DataFrame, pos_mode: str = "Pos5") -> dict:
    """2-Slot (50%/50% equal-weight) simulation across all 7 strategies."""
    cal_5y = c_mod["cal_5y"]
    idx_5y = {d: i for i, d in enumerate(cal_5y)}
    pool6, ut_df = eng.build_bundle_pools(c_mod, v22.CFG_V21, fee_mode="030")
    base_df = pd.concat([pool6, ut_df], ignore_index=True) if not ut_df.empty else pool6.copy()
    base_df["prio"] = base_df["tier"].map(eng.m1.S2C_MAP).fillna(999).astype(float)
    base_df = base_df[base_df["prio"] < 999].copy()
    is_s_cond = base_df["tier"].isin(["3to4_S(>=102)", "high_S(>=96)"])
    base_df["phase"] = np.where((base_df["buy_hhmm"] == 925) | is_s_cond, 0, 1)

    ep45 = v22.prepare_4to5_pool(raw_4to5_mod, pos_mode, "030", cal_5y, "4to5")
    if not ep45.empty:
        ep45["prio"] = 99.0 if pos_mode == "Pos5" else 2.5
        ep45["phase"] = 0
        df = pd.concat([base_df, ep45[base_df.columns]], ignore_index=True)
    else:
        df = base_df

    srt = df.sort_values(["buy_date", "phase", "prio", "score", "buy_hhmm", "code"], ascending=[True, True, True, False, True, True], kind="mergesort").reset_index(drop=True)
    by_dt = {dt: grp for dt, grp in srt.groupby("buy_date", sort=False)}
    slots_taken = [[], []]
    cur_ed, cur_eh, cur_code = ["", ""], [0, 0], ["", ""]

    for dt in cal_5y:
        grp = by_dt.get(dt)
        if grp is None:
            continue
        used_today = set()
        for s in (0, 1):
            for r in grp.itertuples(index=False):
                if (r.strategy, r.code) in used_today:
                    continue
                if r.code == cur_code[1 - s] and cur_ed[1 - s] >= dt:
                    continue
                if (not cur_ed[s]) or (r.buy_date > cur_ed[s]) or (r.buy_date == cur_ed[s] and int(r.buy_hhmm) > cur_eh[s]):
                    used_today.add((r.strategy, r.code))
                    if not r.is_untrig:
                        slots_taken[s].append(r._asdict())
                        cur_code[s] = str(r.code)
                    else:
                        cur_code[s] = ""
                    cur_ed[s], cur_eh[s] = str(r.exit_date), int(r.exit_hhmm)
                    break

    T = len(cal_5y)
    dr_slots, dfs = [], []
    for s in (0, 1):
        ts = pd.DataFrame(slots_taken[s])
        dfs.append(ts)
        dm = np.ones(T, dtype=float)
        if not ts.empty:
            for r in ts.itertuples(index=False):
                if r.mtm_use:
                    for ti, m in r.mtm_use:
                        if 0 <= int(ti) < T:
                            dm[int(ti)] *= float(m)
        dr_slots.append(dm - 1.0)
    dr_5y = 0.5 * dr_slots[0] + 0.5 * dr_slots[1]
    tr_all = pd.concat(dfs, ignore_index=True).sort_values(["buy_date", "code"]).reset_index(drop=True)
    wf_off = idx_5y[eng.WF_START]
    return {"trades_df": tr_all, "dr_5y": dr_5y, "dr_wf": dr_5y[wf_off:]}


def main():
    t0 = time.time()
    print("[Step4] Loading 4to5 ledgers and building PIT holding-days ...", flush=True)
    std_v, raw_v = load_4to5_variants()
    hold_45 = build_4to5_holding_days(std_v)
    hold_45.to_parquet(f"{OUT_DIR}/rd052_4to5_holding_days_pit.parquet", index=False)

    bars = fetch_missing_5m_for_4to5(hold_45)
    s45_summary, s45_sc_df = eval_4to5_scenarios(hold_45, bars)
    s45_sc_df.to_csv(f"{OUT_DIR}/rd052_4to5_standalone_scorecard.csv", index=False, encoding="utf-8-sig")

    # Combined 7-Strategy Official Pool (1,158 + 37 SJ114_7f_DtDefer = 1,195 trades)
    print("[Step4] Building 7-strategy official combined pool (1,158 + 37 = 1,195 trades) ...", flush=True)
    hold_6 = pd.read_parquet(f"{OUT_DIR}/rd052_holding_days_pit.parquet")
    ev_6 = pd.read_parquet(f"{OUT_DIR}/rd052_exit_scorecard_events.parquet")
    hold_45_sj7f = hold_45[hold_45["variant"] == "SJ114_7f_DtDefer_raw"].copy()
    hold_45_sje4 = hold_45[hold_45["variant"] == "SJ114_E4_DtDefer_raw"].copy()

    ev_45_sj7f = s3.compute_exit_scorecard_events(hold_45_sj7f, bars)
    ev_45_sje4 = s3.compute_exit_scorecard_events(hold_45_sje4, bars)

    # Combine 6-strat + 4to5_SJ114_7f_DtDefer for 7-strat standalone WF/Scorecard
    ev_7_all = pd.concat([ev_6, ev_45_sj7f], ignore_index=True)
    hold_7_all = pd.concat([hold_6, hold_45_sj7f.drop(columns=["variant"])], ignore_index=True)
    st7_rows = s3.eval_standalone_scorecard(ev_7_all, hold_7_all)
    pd.DataFrame(st7_rows).to_csv(f"{OUT_DIR}/rd052_7strat_standalone_scorecard.csv", index=False, encoding="utf-8-sig")

    # Full 7-Strategy V22 Portfolio Integration:
    # 1) Pure_V21_P2_SJ114_E4 (V21 + P2_R_OPT + 4to5 SJ114_E4_DtDefer@Pos5)
    # 2) V22_Champion_7Strat (V21 + P2_R_OPT + DirA + 4to5 SJ114_7f_DtDefer@Pos5)
    print("[Step4] Running 7-Strategy V22 Portfolio Simulations (Pure_V21_P2_SJ114 & V22_Champion_7Strat) ...", flush=True)
    with open(f"{RD038}/_cache/rd038_master_cache.pkl", "rb") as f:
        cache_base = pickle.load(f)
    reg = pd.read_parquet(f"{RD049}/_cache/rd049_daily_regime_pit.parquet")
    reg_idx = cm49.build_2d_states(reg, y_cut=42.0, x_sh=20.0, x_dp=42.0).set_index("trade_date")
    dirA_raw = pd.read_parquet(f"{P1A}/dirA_pass_Risk7D2_Tight80_raw.parquet")

    c_pure = v22.apply_v22_modifications(cache_base, reg_idx, use_p2=True, use_dirA=False)
    c_champ = v22.apply_v22_modifications(cache_base, reg_idx, use_p2=True, use_dirA=True, dirA_raw_df=dirA_raw)

    # Note: for V22_Champion, check if DirA already modified any 3to4 exit dates; cap exit_map cleanly via ned < orig_ed
    rule_specs = [
        ("BASELINE", 0.0),
        ("SC_Full_60", 0.0),
        ("SC_Full_70", 0.0),
        ("SC_NoShield_60", 0.0),
        ("CBL1_Nuke7_T1", 0.0),
        ("WF_Adaptive_WithPass", 0.0),
        ("WF_ForcedActive", 0.0),
        ("SC_Full_60", 50.0),
        ("WF_ForcedActive", 50.0),
        ("CBL1_Nuke7_T1", 50.0),
        ("SC_Full_60", 100.0),
    ]

    v22_systems = [
        ("Pure_V21_P2_SJ114", c_pure, raw_v["SJ114_E4_DtDefer_raw"], ev_45_sje4, "SJ114_E4_DtDefer"),
        ("V22_Champion_7Strat", c_champ, raw_v["SJ114_7f_DtDefer_raw"], ev_45_sj7f, "SJ114_7f_DtDefer"),
    ]

    port7_rows = []
    port7_detail = {}
    for sys_name, base_c, raw45, ev45, tlbl in v22_systems:
        ev_sys = pd.concat([ev_6, ev45], ignore_index=True)
        base_1s = v22.run_v22_sim(base_c, v22.CFG_V21, raw_4to5_df=raw45, pos_mode="Pos5", fee_mode="030", tier_lbl=tlbl)
        base_2s = run_v22_7strat_dual_slot(base_c, raw45, pos_mode="Pos5")
        ref_1s, ref_2s = base_1s["dr_5y"], base_2s["dr_5y"]

        print(f"  {sys_name} BASELINE 1-Slot: n={len(base_1s['trades_df'])}, 5Y NAV={np.prod(1+ref_1s):,.2f}x, 4to5 count={(base_1s['trades_df']['strategy']=='4to5').sum()}", flush=True)
        port7_detail[sys_name] = {}

        for rn, bps in rule_specs:
            label = f"{rn}_{int(bps)}bps" if rn != "BASELINE" else "BASELINE"
            em_all = s3.resolve_rule_exit_for_trades(ev_sys, rn, extra_slip_bps=bps)
            em_6 = {k: v for k, v in em_all.items() if not k.startswith("4to5|")}
            em_45 = {f"{k.split('|')[2]}|{k.split('|')[3]}": v for k, v in em_all.items() if k.startswith("4to5|")}

            # Table A: Locked-Buy 1-Slot
            sim_a = s3.run_locked_buy_sim(base_1s["trades_df"], {**em_6, **{f"4to5|{k}": v for k, v in em_45.items()}}, base_c)
            m_a = s3.compute_d15_metrics(sim_a, base_c, ref_dr_5y=ref_1s)

            # Table B1: Dynamic Slot-Freed 1-Slot
            c_mod = s3.patch_cache_with_exits(base_c, em_6) if em_6 else base_c
            r45_mod = patch_raw_4to5_with_exits(raw45, em_45) if em_45 else raw45
            sim_b1 = v22.run_v22_sim(c_mod, v22.CFG_V21, raw_4to5_df=r45_mod, pos_mode="Pos5", fee_mode="030", tier_lbl=tlbl)
            assert sim_b1["mtm_diff_wf"] < 1e-6, f"MTM drift {sys_name} {label}: {sim_b1['mtm_diff_wf']}"
            m_b1 = s3.compute_d15_metrics(sim_b1, base_c, ref_dr_5y=ref_1s)

            # Table B2: Dynamic Slot-Freed 2-Slot
            sim_b2 = run_v22_7strat_dual_slot(c_mod, r45_mod, pos_mode="Pos5")
            m_b2 = s3.compute_d15_metrics(sim_b2, base_c, ref_dr_5y=ref_2s, slot_weight=0.5)

            port7_detail[sys_name][label] = {
                "n_modified_locked": sim_a["n_modified"],
                "TableA_Locked_1Slot": m_a, "TableB_Dynamic_1Slot": m_b1, "TableB_Dynamic_2Slot": m_b2,
            }
            for tbl_tag, m_obj in [("TableA_Locked_1Slot", m_a), ("TableB_Dynamic_1Slot", m_b1), ("TableB_Dynamic_2Slot", m_b2)]:
                for wn, _, _ in s3.D15_WINS:
                    w = m_obj[wn]
                    port7_rows.append({
                        "system": sys_name, "table": tbl_tag, "rule": rn, "slip_bps": int(bps),
                        "window": wn, "n": w["n"], "wr_pct": w["wr_pct"], "plr": w["plr"],
                        "mean_pct": w["mean_pct"], "nav": w["nav"], "ex_top5_nav": w["ex_top5_nav"],
                        "mdd_pct": w["mdd_pct"], "sharpe": w["sharpe"], "calmar": w["calmar"],
                        "excess_csi300_pp": w["excess_csi300_pp"],
                        "paired_t_5y": m_obj["vs_base_5y"]["paired_t"],
                        "paired_p_5y": m_obj["vs_base_5y"]["paired_p"],
                        "n_mod_locked": sim_a["n_modified"] if tbl_tag == "TableA_Locked_1Slot" else None,
                    })

    port7_df = pd.DataFrame(port7_rows)
    port7_df.to_csv(f"{OUT_DIR}/rd052_v22_7strat_portfolio_results.csv", index=False, encoding="utf-8-sig")

    # 2024-12-31 Physical Truncation Proof on 4to5 + V22_Champion_7Strat
    print("[Step4] Running 2024-12-31 physical truncation proof on 4to5 + 7-Strat V22 ...", flush=True)
    cutoff = "2024-12-31"
    hold_45_trunc = build_4to5_holding_days(
        {"SJ114_7f_DtDefer_raw": std_v["SJ114_7f_DtDefer_raw"][std_v["SJ114_7f_DtDefer_raw"]["buy_date"] <= cutoff].copy()},
        end_cutoff=cutoff,
    )
    f45_sub = hold_45_sj7f[(hold_45_sj7f["buy_date"] <= cutoff) & (hold_45_sj7f["hold_d"] <= cutoff)].sort_values(["trade_uid", "hold_d"]).reset_index(drop=True)
    t45_sub = hold_45_trunc.sort_values(["trade_uid", "hold_d"]).reset_index(drop=True)
    assert len(f45_sub) == len(t45_sub)
    num_cols = [c for c in f45_sub.columns if pd.api.types.is_numeric_dtype(f45_sub[c])]
    max_45_diff = max(float(np.max(np.abs(f45_sub[c].fillna(-999999.0).to_numpy(float) - t45_sub[c].fillna(-999999.0).to_numpy(float)))) for c in num_cols)

    trunc_6 = pd.read_parquet(f"{OUT_DIR}/_trunc_holding_days_20241231.parquet")
    ev_6_tr = s3.compute_exit_scorecard_events(trunc_6, bars)
    ev_45_tr = s3.compute_exit_scorecard_events(hold_45_trunc, bars)
    em_7_full = s3.resolve_rule_exit_for_trades(ev_7_all, "WF_ForcedActive", 0.0)
    em_7_trunc = s3.resolve_rule_exit_for_trades(pd.concat([ev_6_tr, ev_45_tr], ignore_index=True), "WF_ForcedActive", 0.0, wf_end_cutoff=cutoff)
    check_uids = set(ev_7_all[ev_7_all["exit_date"] <= cutoff]["trade_uid"])
    wf_diff_cnt = 0
    wf_max_ret = 0.0
    for uid in check_uids:
        a, b = em_7_full.get(uid), em_7_trunc.get(uid)
        if (a is None) != (b is None):
            wf_diff_cnt += 1
        elif a is not None:
            if a[0] != b[0] or a[1] != b[1]:
                wf_diff_cnt += 1
            wf_max_ret = max(wf_max_ret, abs(a[2] - b[2]))

    audit_45 = s3.sanitize_json({
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "elapsed_sec": round(time.time() - t0, 2),
        "peak_rss_mb": rss_mb(),
        "truncation_proof_4to5_7strat": {
            "cutoff": cutoff,
            "n_4to5_rows_checked": len(f45_sub),
            "max_4to5_feature_diff": max_45_diff,
            "n_7strat_trades_checked": len(check_uids),
            "wf_exit_mismatches": wf_diff_cnt,
            "wf_max_ret_diff": wf_max_ret,
            "zero_leakage_pass": (max_45_diff == 0.0) and (wf_diff_cnt == 0) and (wf_max_ret == 0.0),
        },
        "standalone_4to5_summary": s45_summary,
        "v22_7strat_portfolio": port7_detail,
    })
    with open(f"{OUT_DIR}/rd052_4to5_and_v22_audit.json", "w", encoding="utf-8") as f:
        json.dump(audit_45, f, ensure_ascii=False, indent=2)

    print(f"\n[DONE Step 4 in {time.time()-t0:.1f}s | RSS={rss_mb()} MB]", flush=True)
    print("4to5 Truncation Proof:", audit_45["truncation_proof_4to5_7strat"])
    print("\n=== 4to5 STANDALONE SCORECARD ===")
    print(s45_sc_df.to_string(index=False))
    print("\n=== V22 7-STRAT FULL_5Y & OOS_2526 SUMMARY ===")
    p_sub = port7_df[port7_df["window"].isin(["FULL_5Y", "OOS_2526"]) & port7_df["rule"].isin(["BASELINE", "SC_Full_60", "SC_Full_70", "SC_NoShield_60", "CBL1_Nuke7_T1", "WF_Adaptive_WithPass", "WF_ForcedActive"])]
    print(p_sub.pivot_table(index=["system", "table", "rule", "slip_bps"], columns="window", values=["nav", "mdd_pct", "sharpe"]).to_string())


if __name__ == "__main__":
    main()
