#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_panel_sources.py — Strictly PIT auxiliary loaders (margin, SW2+mainline, authenticity, 5m)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from _scanner_common import AUTH_PQ, M5_PQ, MARGIN_PQ, MR_PQ, SW2_PQ


def load_margin_extra(buy_keys: set[tuple[str, str]]) -> pd.DataFrame:
    mg = pd.read_parquet(MARGIN_PQ, columns=["pit_avail_date", "code", "rzyezb", "rqye"])
    mg["buy_date"] = mg["pit_avail_date"].astype(str).str[:10]
    mg["code6"] = mg["code"].astype(str).str[:6].str.zfill(6)
    idx = pd.MultiIndex.from_arrays([mg["buy_date"], mg["code6"]])
    mg = mg.loc[idx.isin(buy_keys), ["buy_date", "code6", "rzyezb", "rqye"]].copy()
    mg = mg.drop_duplicates(["buy_date", "code6"], keep="last")
    mg["rzyezb"] = pd.to_numeric(mg["rzyezb"], errors="coerce").astype(np.float32)
    mg["rqye_yi"] = (pd.to_numeric(mg["rqye"], errors="coerce") / 1e8).astype(np.float32)
    return mg[["buy_date", "code6", "rzyezb", "rqye_yi"]]


def build_sw2_map(sig_dates: list[str]) -> pd.DataFrame:
    """Return PIT (sig_date, code6) -> sw2 lookup using sw_2021_pit_clean.parquet."""
    sw = pd.read_parquet(SW2_PQ)
    sw["code6"] = sw["code"].astype(str).str.zfill(6)
    sw21 = sw[sw["is_sw2021"] == True].sort_values(["code6", "start_date"])
    sw14 = sw[sw["is_sw2021"] != True].sort_values(["code6", "start_date"])
    m = sw14.drop_duplicates("code6").merge(
        sw21.drop_duplicates("code6")[["code6", "sw2"]].rename(columns={"sw2": "sw2_21"}),
        on="code6", how="inner",
    )
    cw = m.groupby(["industry_code", "sw2_21"]).size().reset_index(name="cnt").sort_values(
        ["industry_code", "cnt"], ascending=[True, False]
    )
    xwalk = dict(zip(cw["industry_code"].astype(str), cw["sw2_21"].astype(str)))
    sw["sw2_res"] = sw["sw2"].fillna(sw["industry_code"].map(xwalk))
    sw = sw[sw["sw2_res"].notna()].sort_values(["code6", "start_date", "sw2_res"]).copy()
    sw["sd"] = sw["start_date"].astype(str).str[:10]
    sw["ed"] = sw["end_date"].fillna("2099-12-31").astype(str).str[:10]
    return sw[["code6", "sd", "ed", "sw2_res"]]


def attach_sw2_and_mainline(df: pd.DataFrame) -> pd.DataFrame:
    """Attach strictly PIT sig_date SW2 and mainline_reflexivity_pit features."""
    sw = build_sw2_map(df["sig_date"].unique().tolist())
    c2rows: dict[str, list[tuple[str, str, str]]] = {}
    for r in sw.itertuples(index=False):
        c2rows.setdefault(r.code6, []).append((r.sd, r.ed, r.sw2_res))
    sw2_out = []
    for sd, c6 in zip(df["sig_date"], df["code6"]):
        hit = None
        for s_d, e_d, nm in c2rows.get(c6, ()):
            if s_d <= sd <= e_d:
                hit = nm
        sw2_out.append(hit)
    df["sw2"] = sw2_out

    mr_cols = [
        "trade_date", "theme_layer", "theme_name", "mkt_amt_yi", "amt_share", "amt_surge_20d",
        "F_up_dn_spread_yi", "F_up_dn_spread_ratio", "F_zt_1d", "F_early_seal_ratio_2d",
        "F_consec_zt_2d", "F_lhb_inst_net_2d_yi", "F_margin_net_2d_chg", "F_rel_strength_2d",
        "F_rotation_velocity", "score_track1_info", "score_track2_money", "score_track4_reflex",
        "ext_zt_amt_share", "ext_yizi_amt_share",
    ]
    mr = pd.read_parquet(MR_PQ, columns=mr_cols)
    mr["trade_date"] = mr["trade_date"].astype(str).str[:10]
    sw2_mr = mr[mr["theme_layer"] == "SW2"].drop(columns=["theme_layer", "mkt_amt_yi"]).rename(
        columns={c: f"mr_{c}" for c in mr_cols if c not in ("trade_date", "theme_layer", "theme_name", "mkt_amt_yi")}
    )
    df = df.merge(sw2_mr, left_on=["sig_date", "sw2"], right_on=["trade_date", "theme_name"], how="left")
    df.drop(columns=["trade_date", "theme_name"], inplace=True, errors="ignore")

    sub_mr = mr[mr["theme_layer"] == "SUB_THEME"].sort_values(["trade_date", "amt_share"], ascending=[True, False])
    mkt_amt = mr.drop_duplicates("trade_date")[["trade_date", "mkt_amt_yi"]].rename(columns={"mkt_amt_yi": "mkt_amt_t1_yi"})
    top1 = sub_mr.groupby("trade_date")["amt_share"].first().rename("mkt_top1_sub_amt_share")
    top3 = sub_mr.groupby("trade_date")["amt_share"].apply(lambda s: float(s.head(3).sum())).rename("mkt_top3_sub_amt_share")
    mkt_df = mkt_amt.merge(top1, on="trade_date", how="left").merge(top3, on="trade_date", how="left")
    df = df.merge(mkt_df, left_on="sig_date", right_on="trade_date", how="left")
    df.drop(columns=["trade_date"], inplace=True, errors="ignore")
    return df


AUTH_COLS = [
    "date", "code6", "sw2_ex_corr_60d", "kpl_ex_corr_60d", "kpl_theme_cnt_180d",
    "kpl_theme_focus_180d", "kpl_on_t1", "mainop_match_kpl", "mainop_match_rev_pct",
    "target_kpl_corr_rank_20d", "target_kpl_corr_rank_60d", "target_kpl_corr_pct_20d",
    "target_kpl_corr_pct_60d", "revealed_regime_shift", "is_orthodox_union",
    "ir_neg_coldwater_90d", "tape_corr_60d", "hard_falsify_flag", "auth_tape_nonfin_score",
]


def attach_authenticity(df: pd.DataFrame, buy_keys: set[tuple[str, str]]) -> pd.DataFrame:
    au = pd.read_parquet(AUTH_PQ, columns=AUTH_COLS)
    au["buy_date"] = au["date"].astype(str).str[:10]
    au["code6"] = au["code6"].astype(str).str.zfill(6)
    idx = pd.MultiIndex.from_arrays([au["buy_date"], au["code6"]])
    au = au.loc[idx.isin(buy_keys)].drop(columns=["date"]).drop_duplicates(["buy_date", "code6"])
    for c in ("target_kpl_corr_rank_20d", "target_kpl_corr_rank_60d"):
        arr = au[c].to_numpy(np.float32, copy=True)
        arr[arr < 0] = np.nan
        au[c] = arr
    return df.merge(au, on=["buy_date", "code6"], how="left")


def attach_5m_sig(df: pd.DataFrame, sig_keys: set[tuple[str, str]]) -> pd.DataFrame:
    m5 = pd.read_parquet(M5_PQ, columns=["c6", "date", "hhmm_int", "open", "close", "amount"])
    m5["sig_date"] = m5["date"].astype(str).str[:10]
    m5["code6"] = m5["c6"].astype(str).str.zfill(6)
    idx = pd.MultiIndex.from_arrays([m5["sig_date"], m5["code6"]])
    m5 = m5.loc[idx.isin(sig_keys)].copy()
    if m5.empty:
        df["has_5m"] = False
        return df
    m5["amt_f30"] = np.where(m5["hhmm_int"] <= 1000, m5["amount"], 0.0)
    m5["amt_l30"] = np.where(m5["hhmm_int"] >= 1435, m5["amount"], 0.0)
    g = m5.groupby(["sig_date", "code6"], as_index=False).agg(
        tot=("amount", "sum"), f30=("amt_f30", "sum"), l30=("amt_l30", "sum"),
    )
    g["has_5m"] = True
    g["sig_5m_first30_share"] = np.where(g["tot"] > 0, g["f30"] / g["tot"], np.nan).astype(np.float32)
    g["sig_5m_last30_share"] = np.where(g["tot"] > 0, g["l30"] / g["tot"], np.nan).astype(np.float32)
    df = df.merge(g[["sig_date", "code6", "has_5m", "sig_5m_first30_share", "sig_5m_last30_share"]], on=["sig_date", "code6"], how="left")
    df["has_5m"] = df["has_5m"].fillna(False).astype(bool)
    return df
