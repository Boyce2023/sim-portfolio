#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
part2_true_future_replay.py — Zero-memory, strictly causal V25.0 replay over 2026-11-12 .. 2026-12-03.
Supports --start-idx / --end-idx sharding and --merge for fast parallel replay.
Zero yfinance (D12). Read-only on ALL production files/DBs. Writes ONLY inside audit dir.
"""
from __future__ import annotations
import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["NO_PROXY"] = "*"
os.environ["no_proxy"] = "*"

import argparse, json, sys, time, types, warnings
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.dataset as ds

warnings.filterwarnings("ignore")
assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

AUDIT_DIR = Path(__file__).resolve().parent
TMP_DIR = AUDIT_DIR / "_tmp_caches"
TMP_DIR.mkdir(parents=True, exist_ok=True)
if str(AUDIT_DIR) not in sys.path:
    sys.path.insert(0, str(AUDIT_DIR))

SIM = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio")
SCRIPTS = SIM / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import replay_helpers as rh
import fast_1to2_today as f12
import fast_2to3_today as f23
import live_3to4_v40_engine as f34
import fast_4to5_today as f45
import fast_20cm_deepopen_today as f20
import fast_fangong_today as ffg
import fast_rd049_regime_today as rd49
import fast_shadow_4piece_today as sh21
import fast_v22_shadow_today as v22

assert "yfinance" not in sys.modules, "D12 VIOLATION"

CACHE_FILES = [
    "1to2_premarket_cache.json",
    "3to4_premarket_cache.json",
    "high_dragon_premarket_cache.json",
    "pry_premarket_cache.json",
    "2to3_premarket_cache.json",
    "20cm_deepopen_premarket_cache.json",
    "4to5_premarket_cache.json",
]


def load_kpl_all() -> dict:
    kpl_all = {}
    for kp in [f12.KPL_MERGED_PATH, f12.KPL_5Y_PATH, f12.KPL_V2_PATH]:
        if os.path.exists(kp):
            with open(kp, encoding="utf-8") as f:
                for ln in f:
                    if ln.strip():
                        try:
                            d = json.loads(ln)
                            dt = d.get("date", "")
                            if dt:
                                if (kp != f12.KPL_5Y_PATH or dt >= "2021-01-01"):
                                    if kp != f12.KPL_V2_PATH or dt not in kpl_all or len(d.get("plates", [])) >= len(kpl_all[dt].get("plates", [])):
                                        kpl_all[dt] = d
                        except Exception:
                            pass
    return kpl_all


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start-idx", type=int, default=0)
    ap.add_argument("--end-idx", type=int, default=999)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--merge", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    pq_cols = ["date", "code6", "name", "mkt", "is_st", "open", "high", "low", "close", "pre_close", "ret", "open_ret", "is_zt", "is_yizi", "is_dt", "streak", "amt_yi", "turn_pct"]
    pq = pd.read_parquet(SIM / "data/feature_store/stock_flow_chip_pit.parquet", columns=pq_cols)
    all_cal = sorted(pq["date"].unique())
    target_buy_dts = [d for d in all_cal if "2026-11-12" <= d <= "2026-12-03"]

    if args.merge:
        merged = []
        for dt in target_buy_dts:
            p = TMP_DIR / f"day_res_{dt}.json"
            if not p.exists():
                raise FileNotFoundError(f"Missing day result: {p}")
            merged.append(json.loads(p.read_text(encoding="utf-8")))
        out_p = AUDIT_DIR / "true_future_signals.json"
        out_p.write_text(json.dumps(merged, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[MERGED] {len(merged)} days -> {out_p}", flush=True)
        return

    slice_dts = target_buy_dts[args.start_idx:args.end_idx]
    print(f"[Part 2 Shard {args.start_idx}:{args.end_idx}] Running {len(slice_dts)} dates: {slice_dts}", flush=True)

    # Check if every day in this shard already has valid day_res_{dt}.json
    if not args.force and all((TMP_DIR / f"day_res_{dt}.json").exists() for dt in slice_dts):
        print("[Shard] All day_res already exist; done.", flush=True)
        return

    # Build/load causal 4-piece models strictly BEFORE 2026-11-11
    sh21.CAUSAL_CACHE_PKL = str(TMP_DIR / "causal_20261111.pkl")
    causal = sh21.build_or_load_causal_cache(force_refresh=(not os.path.exists(sh21.CAUSAL_CACHE_PKL)), cutoff_dt="2026-11-11")
    print(f"  Causal 4-piece ready: cutoff={causal['cutoff_dt']}", flush=True)

    # Defer heavy loads until needed
    df_12_full = None
    kpl_all = None
    df_ad_raw = None

    for buy_dt in slice_dts:
        day_res_p = TMP_DIR / f"day_res_{buy_dt}.json"
        if day_res_p.exists() and not args.force:
            print(f"  [{buy_dt}] Using existing {day_res_p.name}", flush=True)
            continue

        b_idx = all_cal.index(buy_dt)
        sig_dt = all_cal[b_idx - 1]
        t_day = time.time()
        print(f"\n--- Replaying buy_date={buy_dt} (sig_date={sig_dt}) ---", flush=True)
        day_dd = TMP_DIR / f"day_{sig_dt}"
        day_dd.mkdir(parents=True, exist_ok=True)

        caches_ready = (not args.force) and all((day_dd / fn).exists() for fn in CACHE_FILES)
        if not caches_ready:
            if df_12_full is None:
                df_12_full, _, _, _, _, _ = f12.load_full_prices()
                kpl_all = load_kpl_all()
                df_ad_raw = ds.dataset(SIM / "data/cn_hk_price_db/a_daily.parquet", format="parquet").scanner(
                    columns=["date", "ticker", "open", "high", "low", "close", "adj_close", "volume", "amount", "oshare", "turn"],
                    filter=(ds.field("date") >= pd.Timestamp("2026-08-01")),
                ).to_table().to_pandas()
                df_ad_raw["c6"] = df_ad_raw["ticker"].astype(str).str[:6]
                df_ad_raw = df_ad_raw[df_ad_raw["c6"].str.startswith(("00", "60")) & (~df_ad_raw["ticker"].astype(str).str.endswith(".BJ"))].copy()
                df_ad_raw["dt_str"] = df_ad_raw["date"].dt.strftime("%Y-%m-%d")

            # Redirect CACHE_FILE attributes strictly inside day_dd so prod DATA_DIR is NEVER touched
            orig_cfs = (f34.CACHE_FILE, f23.CACHE_FILE, f20.CACHE_FILE, f45.CACHE_FILE)
            try:
                f34.CACHE_FILE = str(day_dd / "3to4_premarket_cache.json")
                f23.CACHE_FILE = str(day_dd / "2to3_premarket_cache.json")
                f20.CACHE_FILE = str(day_dd / "20cm_deepopen_premarket_cache.json")
                f45.CACHE_FILE = str(day_dd / "4to5_premarket_cache.json")

                c1 = rh.build_1to2_as_of(df_12_full, sig_dt, buy_dt, kpl_all)
                c1["next_dt"] = buy_dt
                c1_p = str(TMP_DIR / f"1to2_cache_{sig_dt}.json")

                c3 = f34.build_premarket_cache(verbose=False, as_of_date=sig_dt)
                c3["buy_date"] = buy_dt
                c23 = f23.build_premarket_cache(verbose=False, as_of_date=sig_dt)
                c23["buy_date"] = buy_dt
                c20 = f20.build_premarket_cache(verbose=False, as_of_date=sig_dt)
                c20["buy_date"] = buy_dt
                c45_raw = f45.build_premarket_cache(verbose=False, as_of=sig_dt, allow_online=False)
                c45_raw["buy_date"] = buy_dt
                cpry = rh.build_pry_as_of(sig_dt, buy_dt, df_ad_raw)
                ch = rh.build_high_as_of(sig_dt, buy_dt, df_ad_raw, c1_p)
            finally:
                f34.CACHE_FILE, f23.CACHE_FILE, f20.CACHE_FILE, f45.CACHE_FILE = orig_cfs

            for fname, obj in [
                ("1to2_premarket_cache.json", c1), ("3to4_premarket_cache.json", c3),
                ("high_dragon_premarket_cache.json", ch), ("pry_premarket_cache.json", cpry),
                ("2to3_premarket_cache.json", c23), ("20cm_deepopen_premarket_cache.json", c20),
                ("4to5_premarket_cache.json", c45_raw),
            ]:
                (day_dd / fname).write_text(json.dumps(obj, ensure_ascii=False), encoding="utf-8")
        else:
            print(f"  [Cache Hit] Reusing 7 premarket caches in {day_dd.name}", flush=True)

        pq_day = pq[pq["date"] == buy_dt]
        q_full = rh.build_q_map_for_date(pq_day, buy_dt)

        v22._load_csrc_ind_map()
        v22._load_ths_recent_concepts()
        orig_v22_dd = v22.DATA_DIR
        orig_sh21_fetch_qq = sh21.fetch_qq
        orig_sh21_causal = sh21.build_or_load_causal_cache
        orig_rd49 = rd49.compute_rd049_regime
        orig_p750 = v22.compute_pos750_t1
        orig_qzt = v22._query_zt_tape_latest_concept

        def _p750_wrap(codes, sd, allow_tencent_splice=True, include_delisted=False):
            cur_dd = v22.DATA_DIR
            v22.DATA_DIR = orig_v22_dd
            try:
                return orig_p750(codes, sig_dt, allow_tencent_splice=False, include_delisted=True)
            finally:
                v22.DATA_DIR = cur_dd

        def _qzt_wrap(c6_arg, sd_arg):
            cur_dd = v22.DATA_DIR
            v22.DATA_DIR = orig_v22_dd
            try:
                return orig_qzt(c6_arg, sd_arg)
            finally:
                v22.DATA_DIR = cur_dd

        try:
            v22.DATA_DIR = str(day_dd)
            sh21.T1_CACHE_JSON = str(day_dd / "t1_cache.json")
            sh21.fetch_qq = lambda codes, **kw: {str(c)[-6:].zfill(6): q_full[str(c)[-6:].zfill(6)] for c in codes if str(c)[-6:].zfill(6) in q_full}
            sh21.build_or_load_causal_cache = lambda force_refresh=False, cutoff_dt=None: causal
            rd49.compute_rd049_regime = lambda sig_date=None, buy_date=None, premarket=False, allow_net=True: orig_rd49(sig_date=sig_dt, buy_date=buy_dt, premarket=False, allow_net=False)
            v22.compute_pos750_t1 = _p750_wrap
            v22._query_zt_tape_latest_concept = _qzt_wrap

            vargs = types.SimpleNamespace(premarket=False, strict=False, dry_run=True, json_only=True, refresh_cache=False, threshold=f45.DEFAULT_4TO5_THRESHOLD, mock_open="")
            res = v22.run_v22_shadow(vargs, return_details=True)
        finally:
            v22.DATA_DIR = orig_v22_dd
            sh21.fetch_qq = orig_sh21_fetch_qq
            sh21.build_or_load_causal_cache = orig_sh21_causal
            rd49.compute_rd049_regime = orig_rd49
            v22.compute_pos750_t1 = orig_p750
            v22._query_zt_tape_latest_concept = orig_qzt

        fg_res = ffg.evaluate_fangong_today(asof=buy_dt, premarket=False)

        det = res["_details"]
        passed_by_strat = {
            "3to4": [{"code": x["code"], "name": x["name"], "score": x["sc_base"], "open_pct": round(x["open_pct"]*100, 2), "trig_px": x["trig_px"]} for x in det["t34_eval"] if x["passed_v22"]],
            "high": [{"code": x["code"], "name": x["name"], "score": x["sc_base"], "open_pct": round(x["open_pct"]*100, 2)} for x in det["hd_eval"] if x["passed_base"]],
            "pry": [{"code": x["code"], "name": x["name"], "score": x["score"], "open_pct": round(x["open_pct"]*100, 2)} for x in det["p_pry_v22"]],
            "2to3": [{"code": x["code"], "name": x["name"], "score": x["score"], "open_pct": round(x["open_pct"]*100, 2)} for x in det["p23_v21"]],
            "1to2": [{"code": x["c6"], "name": x["name"], "score": round(float(x["tot_v18"]), 1), "open_pct": round(float(x["o_pct"])*100, 2), "trig_p": float(x["trig_p"]), "is_direct": bool(x.get("is_direct_open"))} for x in det["p_12"]],
            "20cm": [{"code": x["code"], "name": x["name"], "score": x["score"], "score_thm": x["score_thm_gate"], "open_pct": round(x["open_pct"]*100, 2)} for x in det["p20_v21"]],
            "4to5": [{"code": x["code"], "name": x["name"], "score": x["score"], "open_pct": round(x["open_pct"]*100, 2)} for x in det["p_45"]],
            "fangong": [{"code": x["code"], "name": x["name"], "score": round(float(x["score"]), 4), "int_score": int(x["int_score"]), "open_pct": round(float(x["gap_t1"])*100, 2)} for x in fg_res.get("top3", [])] if fg_res.get("triggered") else [],
        }

        day_rec = {
            "buy_date": buy_dt,
            "sig_date": sig_dt,
            "rd049_light": res["rd049"]["light_5"],
            "mkt10_zt": res["rd049"]["mkt10_zt_cnt_t1"],
            "dt_cnt": res["rd049"]["dt_cnt_t1"],
            "v22_pick": res["v22_pick"],
            "v22_pick_obj": res["v22_pick_obj"],
            "fangong_triggered": bool(fg_res.get("triggered")),
            "fangong_reason": fg_res.get("trigger_reason", ""),
            "passed_by_strat": passed_by_strat,
            "obs_20cm_76_79": res.get("obs_20cm_76_79", []),
            "pry_cands_raw": [{"code": x["code"], "name": x["name"], "score": x["score"], "open_pct": round(x["open_pct"]*100, 2), "passed_v21": x["passed_v21"], "passed_v22": x["passed_v22"], "vetos": x["veto_reasons"]} for x in det["pry_eval"]],
        }
        day_res_p.write_text(json.dumps(day_rec, ensure_ascii=False, indent=2), encoding="utf-8")
        n_tot_pass = sum(len(v) for v in passed_by_strat.values())
        print(f"  [{buy_dt}] ({time.time()-t_day:.1f}s) {day_rec['rd049_light']} | 10zt={day_rec['mkt10_zt']} dt={day_rec['dt_cnt']} | V22={day_rec['v22_pick']} | FG={day_rec['fangong_triggered']} | total_passed={n_tot_pass}", flush=True)
        for st_k, lst in passed_by_strat.items():
            if lst:
                print(f"    {st_k}: {lst}", flush=True)

    print(f"[Shard {args.start_idx}:{args.end_idx} DONE] {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
