#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step1_gate0_build_cache.py — Verify S4.5 parity, reconstruct orig entry px, run Gate 0 & cache 5m store."""
from __future__ import annotations

import json
import pickle
import sys
import time
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

from _l3_common import (  # noqa: E402
    CACHE_DIR, JW_DIR, LIST1_FLAGS, OUT_DIR, SPLITS_A,
    is_20cm_code, load_sfc_maps,
)
from _l3_5m_loader import load_all_verified_5m  # noqa: E402

if str(JW_DIR) not in sys.path:
    sys.path.insert(0, str(JW_DIR))
import _jw_common as jwc  # noqa: E402
import _jw_assembler as jwa  # noqa: E402
import _fm_daybyday_engine as fe  # noqa: E402


def _reconstruct_orig_entry_px(df: pd.DataFrame, daily_map: dict, close_map: dict) -> pd.DataFrame:
    orig_px, pre_cl, open_px, zt_flags, is20_arr = [], [], [], [], []
    prod_errs, open925_errs = [], []
    for r in df.itertuples(index=False):
        bd, ed, sid = str(r.buy_date)[:10], str(r.exit_date)[:10], str(r.sid)
        c6 = str(r.code6).split("|")[0].strip().zfill(6)
        dm = daily_map.get((c6, bd))
        if sid == "s_fangong":
            legs = json.loads(r.legs_json) if isinstance(r.legs_json, str) else r.legs_json
            l0_dm = daily_map.get((str(legs[0]["code6"]).zfill(6), bd))
            pc = float(l0_dm[4]) if l0_dm else np.nan
            op = float(l0_dm[0]) if l0_dm else np.nan
            orig_px.append(op); pre_cl.append(pc); open_px.append(op)
            zt_flags.append(False); is20_arr.append(True)
            continue
        op = float(dm[0]) if dm else np.nan
        pc = float(dm[4]) if dm else np.nan
        cl = float(dm[3]) if dm else np.nan
        iz = bool(dm[6]) if dm else False
        is20 = is_20cm_code(c6)
        pre_cl.append(pc); open_px.append(op); zt_flags.append(iz); is20_arr.append(is20)
        if bool(r.is_untrig):
            orig_px.append(np.nan)
            continue
        pairs = json.loads(r.mtm_pairs_json) if isinstance(r.mtm_pairs_json, str) else r.mtm_pairs_json
        prod_r = float(np.prod([m for _, m in pairs])) - 1.0 if pairs else 0.0
        prod_errs.append(abs(prod_r - float(r.net_ret)))
        if bd == ed:
            epx = op
        else:
            epx = cl / float(pairs[0][1])
            if int(r.buy_hhmm) == 925 and op > 0:
                open925_errs.append(abs(epx - op) / op)
        orig_px.append(float(epx))
    out = df.copy()
    out["orig_entry_px"] = orig_px
    out["pre_close"] = pre_cl
    out["open_px"] = open_px
    out["t0_is_zt"] = zt_flags
    out["is_20cm"] = is20_arr
    print(f"  [Recon] max_prod_err={max(prod_errs):.2e}, max_925_open_err={max(open925_errs):.2e}", flush=True)
    return out


def _calc_120_nav(r_res: dict[str, Any], lo: str, hi: str) -> float:
    cal = r_res["cal"]
    d2i = {d: i for i, d in enumerate(cal)}
    dm = 1.0 + np.array(r_res["dr"], dtype=np.float64)
    scale = (1.0 - 0.0120) / (1.0 - 0.0080)
    if not r_res["tdf"].empty:
        for ed in r_res["tdf"]["exit_date"].astype(str).str[:10]:
            idx = d2i.get(ed)
            if idx is not None:
                dm[idx] *= scale
    idx_s = [i for i, d in enumerate(cal) if lo <= d <= hi]
    return round(float(np.prod(dm[idx_s])), 2) if idx_s else 1.0


def main() -> None:
    t0 = time.time()
    print("[Step 1] Loading S4.5 joint base & SFC maps...", flush=True)
    base = jwa.load_joint_base()
    rp, prev_map, zdjk_fn = base["raw_pit"], base["prev_all"], base["zdjk_fn"]
    sfc = load_sfc_maps()

    b2_raw, b3_raw = jwa.assemble_joint_dfs(base, LIST1_FLAGS, set(), sh_cb_mode="CB_thresh5_preW1")
    b2 = b2_raw.drop_duplicates(["buy_date", "code6", "sid"]).reset_index(drop=True)
    b3 = b3_raw.drop_duplicates(["buy_date", "code6", "sid"]).reset_index(drop=True)

    rk2 = jwc.make_joint_rank_key(base["pm_h"], base["sp_h"], "arch_a")
    rk3 = jwc.make_joint_rank_key(base["pm_l"], base["sp_l"], "arch_a")
    r2_raw = fe.run_daybyday_forward_mirror(base["assets"], b2_raw, rk2, base["cal_h"], prev_map, rp["hs300_map"], "080", ice_3d_map=rp["ice_3d_max"])
    r2_ded = fe.run_daybyday_forward_mirror(base["assets"], b2, rk2, base["cal_h"], prev_map, rp["hs300_map"], "080", ice_3d_map=rp["ice_3d_max"])
    r3_ded = fe.run_daybyday_forward_mirror(base["assets"], b3, rk3, base["cal_l"], prev_map, rp["hs300_map"], "080", zdjk_fn=zdjk_fn, apply_u1_zdjk=True, apply_u6_5ban_amt=True, mkt_amt_map=rp["mkt_amt_t"], ice_3d_map=rp["ice_3d_max"])

    m2 = fe.calc_full_d15_metrics(r2_ded["dr"], r2_ded["dr"], r2_ded["c300"], r2_ded["tdf"], r2_ded["cal"], "2021-11-16", "2024-12-31")
    m3 = fe.calc_full_d15_metrics(r3_ded["dr"], r3_ded["dr"], r3_ded["c300"], r3_ded["tdf"], r3_ded["cal"], "2025-02-13", "2026-12-03")
    m26 = fe.calc_full_d15_metrics(r3_ded["dr"], r3_ded["dr"], r3_ded["c300"], r3_ded["tdf"], r3_ded["cal"], "2026-01-01", "2026-12-03")
    m2_raw = fe.calc_full_d15_metrics(r2_raw["dr"], r2_raw["dr"], r2_raw["c300"], r2_raw["tdf"], r2_raw["cal"], "2021-11-16", "2024-12-31")
    assert m2["nav_80x"] == m2_raw["nav_80x"] == 25294.93, f"M2 parity fail: {m2} vs {m2_raw}"
    assert m3["nav_80x"] == 121352.46 and m26["nav_80x"] == 474.67, f"M3/26 parity fail: {m3} / {m26}"
    parity = {
        "m2_80x": m2["nav_80x"], "m2_120x": _calc_120_nav(r2_ded, "2021-11-16", "2024-12-31"), "m2_n": m2["n"], "m2_mdd": m2["mdd%"],
        "m3_80x": m3["nav_80x"], "m3_120x": _calc_120_nav(r3_ded, "2025-02-13", "2026-12-03"), "m3_n": m3["n"], "m3_mdd": m3["mdd%"],
        "oos26_80x": m26["nav_80x"], "oos26_120x": _calc_120_nav(r3_ded, "2026-01-01", "2026-12-03"), "oos26_n": m26["n"], "oos26_mdd": m26["mdd%"],
    }
    print(f"  [Parity PASS] M2={parity['m2_80x']}x (120={parity['m2_120x']}x), M3={parity['m3_80x']}x (120={parity['m3_120x']}x), 26OOS={parity['oos26_80x']}x (120={parity['oos26_120x']}x)", flush=True)

    cal_h_s, cal_l_s = set(base["cal_h"]), set(base["cal_l"])
    b2["epoch"], b3["epoch"] = "M2", "M3"
    b2["in_active_cal"] = b2["buy_date"].astype(str).str[:10].isin(cal_h_s)
    b3_cal = b3["buy_date"].astype(str).str[:10].isin(cal_l_s)
    b3_pit = []
    for r in b3.to_dict("records"):
        bd = str(r["buy_date"])[:10]
        sd_raw = r.get("sig_date")
        sd = str(sd_raw)[:10] if (sd_raw is not None and pd.notna(sd_raw) and str(sd_raw)[:4].isdigit()) else prev_map.get(bd, "")
        ok = (not zdjk_fn(sd, bd, str(r["code6"]))) and (not (str(r["sid"]) == "s_5ban" and rp["mkt_amt_t"].get(sd, 0.0) >= 2.2))
        b3_pit.append(ok)
    b3["in_active_cal"] = b3_cal & pd.Series(b3_pit, dtype=bool)
    b2 = _reconstruct_orig_entry_px(b2, sfc["daily_map"], sfc["close_map"])
    b3 = _reconstruct_orig_entry_px(b3, sfc["daily_map"], sfc["close_map"])

    both = pd.concat([b2, b3], ignore_index=True)
    need_pairs = {(c.strip().zfill(6), str(r.buy_date)[:10]) for r in both.itertuples(index=False) for c in str(r.code6).split("|") if c.strip()}
    store = load_all_verified_5m(need_pairs, base["assets"], sfc["open_map"], sfc["close_map"], fetch_missing=True)
    bars, main_keys = store["bars"], store["main_keys"]
    print(f"  [5m Store] hits={len(bars)}/{len(need_pairs)} | stats={store['stats']} | srcs={store['src_counts']}", flush=True)

    raw_cnts = pd.concat([b2_raw, b3_raw], ignore_index=True).groupby("sid").size().to_dict()
    cov_rows = []
    for sid, grp in list(both.groupby("sid")) + [("ALL_11_LEGS", both)]:
        n_tot = len(grp)
        n_trig = int((~grp["is_untrig"]).sum())
        n_act = int(grp["in_active_cal"].sum())
        hm, hf, odiffs = [], [], []
        for r in grp.itertuples(index=False):
            bd = str(r.buy_date)[:10]
            cs = [c.strip().zfill(6) for c in str(r.code6).split("|") if c.strip()]
            hm.append(all((c, bd) in main_keys for c in cs))
            hf.append(all((c, bd) in bars for c in cs))
            for c in cs:
                arr = bars.get((c, bd))
                so = sfc["open_map"].get((c, bd), 0.0)
                if arr is not None and so > 0:
                    odiffs.append(abs(float(arr[0, 1]) - so) / so * 100.0)
        row = {
            "sid": sid, "raw_rows": raw_cnts.get(sid, sum(raw_cnts.values())),
            "dedup_rows": n_tot, "trig_rows": n_trig, "untrig_rows": n_tot - n_trig, "active_cal_pit": n_act,
            "main_5m_hit": sum(hm), "main_5m%": round(sum(hm) / max(1, n_tot) * 100.0, 1),
            "full_5m_hit": sum(hf), "full_5m%": round(sum(hf) / max(1, n_tot) * 100.0, 1),
            "max_open_diff%": round(max(odiffs), 3) if odiffs else np.nan,
            "open_diff_gt2": sum(1 for x in odiffs if x > 2.0),
        }
        dts = grp["buy_date"].astype(str).str[:10].tolist()
        for lbl, lo, hi in SPLITS_A:
            idx = [i for i, d in enumerate(dts) if lo <= d <= hi]
            row[f"{lbl}_n"] = len(idx)
            row[f"{lbl}_main%"] = round(sum(hm[i] for i in idx) / max(1, len(idx)) * 100.0, 1) if idx else np.nan
            row[f"{lbl}_full%"] = round(sum(hf[i] for i in idx) / max(1, len(idx)) * 100.0, 1) if idx else np.nan
        cov_rows.append(row)

    cov_df = pd.DataFrame(cov_rows)
    cov_df.to_csv(OUT_DIR / "gate0_coverage_audit.csv", index=False)
    print("\n=== GATE 0 5m COVERAGE (S4.5 11 LEGS) ===")
    print(cov_df[["sid", "raw_rows", "dedup_rows", "trig_rows", "active_cal_pit", "main_5m_hit", "main_5m%", "full_5m_hit", "full_5m%", "21_23_IS_full%", "24_25_VAL_full%", "26_OOS_full%", "max_open_diff%"]].to_string(index=False))

    pkg = {
        "b2": b2, "b3": b3, "bars": bars, "main_keys": main_keys, "sfc": sfc,
        "parity": parity, "gate0_df": cov_df, "store_audit": {"stats": store["stats"], "src_counts": store["src_counts"]},
    }
    with open(CACHE_DIR / "s45_line3_cache.pkl", "wb") as f:
        pickle.dump(pkg, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"[Step 1 DONE in {time.time()-t0:.1f}s] Saved cache & gate0_coverage_audit.csv", flush=True)


if __name__ == "__main__":
    main()
