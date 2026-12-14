#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""run_relay_gate5_audit.py — Full S4.5+F061 Gate 5 Audit for Cross-Ladder Relay Variants."""
from __future__ import annotations

import datetime, json, pickle, sys, time
from pathlib import Path
from typing import Any

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd

CUR = Path(__file__).resolve().parent
RELAY = CUR.parent
for _p in (CUR, RELAY):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import _relay_exit_builder as reb  # noqa: E402
import _relay_gate5_lib as g5  # noqa: E402
import _relay_mtm_lib as rmtm  # noqa: E402


def _make_1to2_buy_hook(mode: str, tox_lu: dict[str, list[str]]):
    """Build exact S4.5 1to2 entry hook for buy-side lookahead negative controls."""
    def _s12(df_h: pd.DataFrame, _p12h, df_tf: pd.DataFrame, _p12t):
        if mode == "psz15_m10":
            dh = np.where(df_h["p_sz"].fillna(0).to_numpy(float) >= 15.0, -10.0, 0.0)
            dt = np.where(df_tf["p_sz"].fillna(0).to_numpy(float) >= 15.0, -10.0, 0.0)
            return {"sc_h_delta": dh, "sc_t_delta": dt}
        if mode == "tox90_veto":
            def _f(df, dtc):
                out = np.zeros(len(df), dtype=float)
                for i, (bd, c6) in enumerate(zip(df[dtc].astype(str).str[:10], df["c6"].astype(str).str.zfill(6))):
                    lo = f"{(datetime.date.fromisoformat(bd) - datetime.timedelta(days=90)).isoformat()} 00:00:00"
                    if any(lo <= p < f"{bd} 09:25:00" for p in tox_lu.get(c6, [])):
                        out[i] = -999.0
                return out
            return {"sc_h_delta": _f(df_h, "d2_dt"), "sc_t_delta": _f(df_tf, "dt")}
        return {}
    return {"s12": _s12}


def main() -> None:
    t0 = time.time()
    pkg = pickle.load(open(RELAY / "_cache/relay_master.pkl", "rb"))
    tox_lu = reb.load_strict_tox_lookup()
    st = g5.init_relay_gate5()
    all_codes = set(st["b2"]["code6"].astype(str).str.zfill(6)) | set(st["b3"]["code6"].astype(str).str.zfill(6))
    sfc_map = rmtm.load_sfc_daily_map(all_codes)

    b_zt = lambda r: bool(r.get("t0_is_zt", False))
    true_df = lambda r: b_zt(r) and bool(r.get("nxt_tox_90d") or r.get("nxt_reg_10d") or r.get("nxt_a1_a4") or float(r.get("nxt_sv_org_60d") or 0) >= 20 or float(r.get("nxt_xq_cnt_next") or 0) >= 4)
    strict_df = reb.make_strict_truedef_fn(tox_lu)
    v_oh_12 = lambda r: b_zt(r) and bool(r.get("nxt_veto_open_hi", False)) and (not bool(r.get("nxt_veto_fund", False)))
    v_fd_34 = lambda r: b_zt(r) and bool(r.get("nxt_veto_fund", False))

    ov_s1 = reb.build_exit_override_map(pkg, "1to2", {"mode": "cut_0935_weak", "cond_fn": true_df})
    ov_s1c = reb.build_exit_override_map(pkg, "1to2", {"mode": "cut_0935_weak", "cond_fn": strict_df})
    ov_s2 = reb.build_exit_override_map(pkg, "1to2", {"mode": "tight_1030_vwap", "cond_fn": true_df})
    ov_s2c = reb.build_exit_override_map(pkg, "1to2", {"mode": "tight_1030_vwap", "cond_fn": strict_df})
    ov_s3 = reb.build_exit_override_map(pkg, "1to2", {"mode": "drop_m1", "cond_fn": b_zt})
    ov_s4 = reb.build_exit_override_map(pkg, "3to4", {"mode": "tight_1030_vwap", "cond_fn": v_fd_34})
    ov_s5 = {**ov_s1, **ov_s4}
    ov_s6 = reb.build_exit_override_map(pkg, "1to2", {"mode": "cut_0935_weak", "cond_fn": b_zt})
    ov_s7 = reb.build_exit_override_map(pkg, "1to2", {"mode": "open_0925", "cond_fn": v_oh_12})

    print(f"[Override counts] S1={len(ov_s1)} S1c_clean={len(ov_s1c)} S2={len(ov_s2)} S2c_clean={len(ov_s2c)} S3_dropM1={len(ov_s3)} S4_3to4={len(ov_s4)} S6_all={len(ov_s6)} S7_openhi={len(ov_s7)}", flush=True)

    cases: list[tuple[str, str, dict[str, Any]]] = [
        ("00_BASE_S45_F061", "BASE", {}),
        ("S1_1to2_L2b_TRUEDEF_0935", "SELL_CAND", {"post_pool": rmtm.make_exit_override_post_pool(sfc_map, ov_s1)}),
        ("S1c_1to2_CLEAN_TOX_0935", "SELL_CLEAN", {"post_pool": rmtm.make_exit_override_post_pool(sfc_map, ov_s1c)}),
        ("S2_1to2_L2c_TRUEDEF_1030", "SELL_ALT", {"post_pool": rmtm.make_exit_override_post_pool(sfc_map, ov_s2)}),
        ("S2c_1to2_CLEAN_TOX_1030", "SELL_ALT_CLN", {"post_pool": rmtm.make_exit_override_post_pool(sfc_map, ov_s2c)}),
        ("S3_1to2_01_DROP_M1", "SELL_ABL", {"post_pool": rmtm.make_exit_override_post_pool(sfc_map, ov_s3)}),
        ("S4_3to4_L3_DEFECT_1030", "SELL_WATCH", {"post_pool": rmtm.make_exit_override_post_pool(sfc_map, ov_s4)}),
        ("S5_JOINT_1to2L2b_3to4L3", "SELL_JOINT", {"post_pool": rmtm.make_exit_override_post_pool(sfc_map, ov_s5)}),
        ("S6_1to2_CTRL_ALL_0935", "CTRL_PLACEBO", {"post_pool": rmtm.make_exit_override_post_pool(sfc_map, ov_s6)}),
        ("S7_1to2_L8_OPENHI_0925", "CTRL_ANTI", {"post_pool": rmtm.make_exit_override_post_pool(sfc_map, ov_s7)}),
        ("B1_BUY_1to2_psz15_m10", "BUY_CTRL", _make_1to2_buy_hook("psz15_m10", tox_lu)),
        ("B2_BUY_1to2_tox90_veto", "BUY_CTRL", _make_1to2_buy_hook("tox90_veto", tox_lu)),
    ]

    rows, all_diffs = [], []
    for tag, grp, hooks in cases:
        r, dfs, _ = g5.eval_relay_variant(st, tag, grp, hooks)
        rows.append(r)
        all_diffs.extend(dfs)
        print(
            f"[{tag:26s}] M2={r['m2_80x']:8.1f}(stC {r['m2_stCasc']:8.1f}|fix {r['m2_fix80x']:8.1f}|fSt1 {r['m2_fixSt1']:8.1f}|mdd {r['m2_mdd%']:6.2f}) "
            f"M3={r['m3_80x']:9.1f}(stC {r['m3_stCasc']:9.1f}|fix {r['m3_fix80x']:9.1f}|fSt1 {r['m3_fixSt1']:9.1f}|mdd {r['m3_mdd%']:6.2f}) "
            f"26={r['oos26_80x']:6.2f}(stC {r['oos26_stCasc']:6.2f}|fix {r['oos26_fix80x']:6.2f}) chg=({r['m2_exChg']}/{r['m3_exChg']}) casc=({r['m2_casc']}/{r['m3_casc']})",
            flush=True,
        )

    pd.DataFrame(rows).to_csv(CUR / "relay_gate5_metrics.csv", index=False)
    pd.DataFrame(all_diffs).to_csv(CUR / "relay_gate5_trade_diffs.csv", index=False)
    print(f"[GATE 5 AUDIT DONE in {time.time()-t0:.1f}s] cases={len(rows)} diffs={len(all_diffs)}", flush=True)


if __name__ == "__main__":
    main()
