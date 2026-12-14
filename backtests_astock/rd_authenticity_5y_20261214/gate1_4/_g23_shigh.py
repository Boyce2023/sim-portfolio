#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_g23_shigh.py — Gate 2+3 true score-table injection on S4.5 s_high (shigh_119_sim.pkl)."""
from __future__ import annotations

import pickle
from typing import Any

import numpy as np
import pandas as pd

from _g_common import W2C_DIR
from _g23_10cm_a import _attach_mat
from _g23_helpers import calc_marginal_trade_stats, extract_marginal_rows, judge_ladder_gate23, make_variant_specs
import _hd_common as hdc  # noqa: E402
import _w2c_lib as w2c  # noqa: E402


def _eval_shigh(hv_ok: pd.DataFrame, sc: np.ndarray, veto: np.ndarray, cal_5y: list[str], hs_map: dict[str, float],
                factor: str, variant: str, base_pk: pd.DataFrame | None) -> tuple[dict[str, Any], pd.DataFrame]:
    sc_f = np.where((sc >= 88.0) & hv_ok["in_pion_sweet"].fillna(False).to_numpy(bool), sc + 6.0, sc)
    sel = hv_ok[(~veto) & (sc >= 88.0)].copy()
    sel["score"] = sc_f[(~veto) & (sc >= 88.0)]
    sel["sid"] = "s_high"
    r30, r80 = w2c.run_single_slot_5y(sel, cal_5y, hs_map, use_cb=True)
    evs = {e["window"]: e for e in w2c.eval_5y_periods(r30, r80, variant)}
    row: dict[str, Any] = {"strategy": "s_high_S45", "factor": factor, "variant": variant}
    for w, sh in [("P1_22_24", "21_24"), ("P2_2025", "25"), ("OOS_2026", "26"), ("ALL_5Y", "5Y")]:
        e = evs[w]
        row[f"{sh}_n"], row[f"{sh}_wr80"], row[f"{sh}_avg80"] = e["n"], e["wr80%"], e["avg80%"]
        row[f"{sh}_nav80"], row[f"{sh}_nav30"], row[f"{sh}_ex300_x"] = e["nav80_x"], e["nav30_x"], e["ex300_x"]
        row[f"{sh}_ex3_80x"], row[f"{sh}_mdd80"] = e["ex3_80x"], e["mdd80%"]
    pk = r80["tdf"]
    row.update(calc_marginal_trade_stats(base_pk, pk, "buy_date", "code6", "net_ret"))
    return row, pk


def run_shigh(lu: dict, f_cols: list[str], f_meta: dict[str, tuple[bool, bool]], strong_lu: dict, key_on: str = "buy_date") -> tuple[list[dict], list[dict], list[dict], pd.DataFrame]:
    hv = pickle.load(open(W2C_DIR / "_cache/shigh_119_sim.pkl", "rb")).copy()
    hv["sig_date"] = hv["sig_date" if "sig_date" in hv.columns else "d1"].astype(str).str[:10]
    hv["buy_date"] = hv["buy_date"].astype(str).str[:10]
    hv["code6"] = hv["code6" if "code6" in hv.columns else "code"].astype(str).str.zfill(6)
    hv_ok = hv[hv["sim_ok"].astype(bool)].copy().reset_index(drop=True)
    px_b = pickle.load(open(w2c.HD_DIR / "_cache/hd_px_dict.pkl", "rb"))
    cal_5y = sorted([d for d in px_b["sh_map"].keys() if "2022-01-04" <= d <= "2026-12-03"])
    hs_map, _, _ = hdc.load_hs300_nav()

    veto0 = (
        (hv_ok["op2"] > 0.045) | (hv_ok["op2"] < -0.065) | hv_ok["s_reg"].fillna(False).astype(bool) | hv_ok["tox"].fillna(False).astype(bool)
        | (hv_ok["ex_reg5"].fillna(0) >= 2) | (hv_ok["lh1"].fillna(0) >= 3) | hv_ok["us_drop_veto"].fillna(False).astype(bool)
        | hv_ok["early_launch_veto"].fillna(False).astype(bool) | (hv_ok["d1_to"].fillna(0.0) > 35.0)
        | hv_ok["zdjk_active"].fillna(False).astype(bool) | (hv_ok["reg_letter_10d"].fillna(0) > 0)
        | (hv_ok["space_10d100_t1"].fillna(100.0) <= 0.0) | (hv_ok["space_30d200_t1"].fillna(200.0) <= 18.0)
    ).to_numpy(bool)
    sc0 = hv_ok["base_v51"].to_numpy(float)
    dt_col = "buy_date" if key_on == "buy_date" else "sig_date"
    mat, sm = _attach_mat(hv_ok, dt_col, "code6", lu, len(f_cols), strong_lu, "sig_date")

    b_row, b_pk = _eval_shigh(hv_ok, sc0, veto0, cal_5y, hs_map, "BASE", "00_BASE", None)
    rows, verdicts, mtrades = [b_row], [], []
    for fi, fn in enumerate(f_cols):
        ib, ineg, irk = f_meta[fn]
        f_rows = [b_row]
        for nm, dlt, mk in make_variant_specs(mat[:, fi], ib, ineg, sm, False, irk):
            vt = veto0 if mk is None else (veto0 | (~mk))
            r, pk = _eval_shigh(hv_ok, sc0 + dlt, vt, cal_5y, hs_map, fn, nm, b_pk)
            f_rows.append(r)
            if r["drop_n"] + r["add_n"] > 0 and nm in ("POS_+15", "REV_-15", "ALT_PEN_FAKE_-10", "ALT_VETO_FAKE", "ALT_STRONG_VETO"):
                mtrades.extend(extract_marginal_rows("s_high_S45", fn, nm, b_pk, pk, "buy_date", "code6", "name", "net_ret"))
        rows.extend(f_rows[1:])
        verdicts.append({"strategy": "s_high_S45", "factor": fn, **judge_ladder_gate23(pd.DataFrame(f_rows), "21_24_nav80", "25_nav80", "26_nav80", "5Y_nav80", "5Y_mdd80")})
    return rows, verdicts, mtrades, hv_ok
