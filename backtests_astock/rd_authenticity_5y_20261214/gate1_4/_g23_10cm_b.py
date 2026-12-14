#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_g23_10cm_b.py — Gate 2+3 true score-table injection on S4.5 3to4_S45 and 4to5_S45."""
from __future__ import annotations

import pickle
from typing import Any

import numpy as np
import pandas as pd

from _g_common import W2A_DIR
from _g23_10cm_a import _attach_mat, _pack
from _g23_helpers import extract_marginal_rows, judge_ladder_gate23, make_variant_specs
import step1_lo_factor_ablation as s1  # noqa: E402


def run_3to4_4to5(
    lu: dict, f_cols: list[str], f_meta: dict[str, tuple[bool, bool]], strong_lu: dict,
    s42: dict, prev_map: dict[str, str], key_on: str = "buy_date",
) -> tuple[list[dict], list[dict], list[dict]]:
    cal = s42["cal"]
    rows, verdicts, mtrades = [], [], []
    dt_34 = "dt" if key_on == "buy_date" else "sig_date"

    # 3. 3to4_S45
    d34 = pickle.load(open(W2A_DIR / "_cache/w2a_3to4_data.pkl", "rb"))
    df34 = d34["df_all"]
    m34, sm34 = _attach_mat(df34, dt_34, "c6", lu, len(f_cols), strong_lu, "sig_date")
    sc34 = (df34["base_sc"] - df34["f_T17_to_out"] - df34["f_U01_pos20"] + np.where(df34["pos20_d0"] <= 0.50, 5.0, 0.0)).to_numpy(float)
    ev34_b = s1.eval_3to4_variant(d34, s42, sc34)
    b34_pk = ev34_b["_picked"]
    b34_row = _pack("3to4_S45", "BASE", "00_BASE", ev34_b, None, cal)
    rows.append(b34_row)
    for fi, fn in enumerate(f_cols):
        ib, ineg, irk = f_meta[fn]
        f_rows = [b34_row]
        for nm, dlt, mk in make_variant_specs(m34[:, fi], ib, ineg, sm34, False, irk):
            v = dlt - (0.0 if mk is None else np.where(mk, 0.0, 9999.0))
            ev = s1.eval_3to4_variant(d34, s42, sc34 + v)
            r = _pack("3to4_S45", fn, nm, ev, b34_pk, cal)
            f_rows.append(r)
            if r["drop_n"] + r["add_n"] > 0 and nm in ("POS_+15", "REV_-15", "ALT_PEN_FAKE_-10", "ALT_VETO_FAKE", "ALT_STRONG_VETO"):
                mtrades.extend(extract_marginal_rows("3to4_S45", fn, nm, b34_pk, ev["_picked"]))
        rows.extend(f_rows[1:])
        verdicts.append({"strategy": "3to4_S45", "factor": fn, **judge_ladder_gate23(pd.DataFrame(f_rows), "21_24_nav80", "25_nav80", "26_nav80", "5Y_nav80", "5Y_mdd80")})
    del d34

    # 4. 4to5_S45
    d45 = pickle.load(open(W2A_DIR / "_cache/w2a_4to5_data.pkl", "rb"))
    df45 = d45["df_all"]
    m45, sm45 = _attach_mat(df45, "dt", "c6", lu, len(f_cols), strong_lu, None, prev_map if key_on == "sig_date" else None)
    if key_on == "buy_date":
        _, sm45 = _attach_mat(df45, "dt", "c6", lu, len(f_cols), strong_lu, None, prev_map)
    sc45 = (df45["base_sc"] - (df45["f45_lhb_lh3"] + df45["f45_left_obc_turn"] + 0.5 * df45["f45_lhb_quant_sell"])).to_numpy(float)
    ev45_b = s1.eval_4to5_variant(d45, s42, sc45)
    b45_pk = ev45_b["_picked"]
    b45_row = _pack("4to5_S45", "BASE", "00_BASE", ev45_b, None, cal)
    rows.append(b45_row)
    for fi, fn in enumerate(f_cols):
        ib, ineg, irk = f_meta[fn]
        f_rows = [b45_row]
        for nm, dlt, mk in make_variant_specs(m45[:, fi], ib, ineg, sm45, False, irk):
            v = dlt - (0.0 if mk is None else np.where(mk, 0.0, 9999.0))
            ev = s1.eval_4to5_variant(d45, s42, sc45 + v)
            r = _pack("4to5_S45", fn, nm, ev, b45_pk, cal)
            f_rows.append(r)
            if r["drop_n"] + r["add_n"] > 0 and nm in ("POS_+15", "REV_-15", "ALT_PEN_FAKE_-10", "ALT_VETO_FAKE", "ALT_STRONG_VETO"):
                mtrades.extend(extract_marginal_rows("4to5_S45", fn, nm, b45_pk, ev["_picked"]))
        rows.extend(f_rows[1:])
        verdicts.append({"strategy": "4to5_S45", "factor": fn, **judge_ladder_gate23(pd.DataFrame(f_rows), "21_24_nav80", "25_nav80", "26_nav80", "5Y_nav80", "5Y_mdd80")})
    del d45
    return rows, verdicts, mtrades
