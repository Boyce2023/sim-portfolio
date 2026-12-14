#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_factor_specs.py — Factor bucket definitions across all 6 non-financial physical dimensions."""
from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd

BucketSpec = tuple[str, str, str, Callable[[pd.DataFrame], pd.Series]]


def _q_buckets(df: pd.DataFrame, dim: str, col: str, qs_prob: tuple[float, ...] = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)) -> list[BucketSpec]:
    s = df[col].dropna()
    if len(s) < 200:
        return []
    qs = np.unique(np.quantile(s, qs_prob))
    if len(qs) < 3:
        return []
    out: list[BucketSpec] = []
    for j in range(len(qs) - 1):
        lo, hi = float(qs[j]), float(qs[j + 1])
        lbl = f"Q{j+1}({lo:.3g}..{hi:.3g})"
        if j == 0:
            out.append((dim, col, lbl, lambda d, c=col, h=hi: d[c] <= h))
        else:
            out.append((dim, col, lbl, lambda d, c=col, l=lo, h=hi: (d[c] > l) & (d[c] <= h)))
    return out


def build_all_bucket_specs(df: pd.DataFrame) -> list[BucketSpec]:
    b: list[BucketSpec] = []
    # D1: Quant & Chip Microstructure
    b += [
        ("D1_Quant_Chip", "lhb_quant_net_yi", "Quant_Sell(<0)", lambda d: d["lhb_quant_net_yi"] < 0),
        ("D1_Quant_Chip", "lhb_quant_net_yi", "Quant_Zero(==0)", lambda d: d["lhb_quant_net_yi"] == 0),
        ("D1_Quant_Chip", "lhb_quant_net_yi", "Quant_Buy(>0)", lambda d: d["lhb_quant_net_yi"] > 0),
        ("D1_Quant_Chip", "lhb_quant_net_yi", "Quant_BigBuy(>=0.3)", lambda d: d["lhb_quant_net_yi"] >= 0.3),
        ("D1_Quant_Chip", "lhb_quant_net_yi", "LHB_Absent", lambda d: d["lhb_listed"] != True),
        ("D1_Quant_Chip", "lhb_quant_share", "QuantShare_Neg(<-2%)", lambda d: d["lhb_quant_share"] < -0.02),
        ("D1_Quant_Chip", "lhb_quant_share", "QuantShare_High(>=2%)", lambda d: d["lhb_quant_share"] >= 0.02),
        ("D1_Quant_Chip", "lhb_quant_share", "QuantShare_Ext(>=5%)", lambda d: d["lhb_quant_share"] >= 0.05),
        ("D1_Quant_Chip", "lhb_lasa_buy_pct", "Lasa_Low(<5%)", lambda d: d["lhb_lasa_buy_pct"] < 5.0),
        ("D1_Quant_Chip", "lhb_lasa_buy_pct", "Lasa_Mid(5..15%)", lambda d: (d["lhb_lasa_buy_pct"] >= 5.0) & (d["lhb_lasa_buy_pct"] < 15.0)),
        ("D1_Quant_Chip", "lhb_lasa_buy_pct", "Lasa_High(>=15%)", lambda d: d["lhb_lasa_buy_pct"] >= 15.0),
        ("D1_Quant_Chip", "lhb_lasa_buy_pct", "Lasa_Ext(>=25%)", lambda d: d["lhb_lasa_buy_pct"] >= 25.0),
        ("D1_Quant_Chip", "lhb_youzi_net_yi", "Youzi_Sell(<0)", lambda d: d["lhb_youzi_net_yi"] < 0),
        ("D1_Quant_Chip", "lhb_youzi_net_yi", "Youzi_Buy(>0)", lambda d: d["lhb_youzi_net_yi"] > 0),
        ("D1_Quant_Chip", "lhb_youzi_net_yi", "Youzi_BigBuy(>=0.5)", lambda d: d["lhb_youzi_net_yi"] >= 0.5),
        ("D1_Quant_Chip", "youzi_minus_quant", "Youzi_Beat_Quant(>0.2)", lambda d: d["youzi_minus_quant"] > 0.2),
        ("D1_Quant_Chip", "youzi_minus_quant", "Quant_Beat_Youzi(<-0.2)", lambda d: d["youzi_minus_quant"] < -0.2),
        ("D1_Quant_Chip", "lhb_north_net_yi", "North_Sell(<0)", lambda d: d["lhb_north_net_yi"] < 0),
        ("D1_Quant_Chip", "lhb_north_net_yi", "North_Buy(>0)", lambda d: d["lhb_north_net_yi"] > 0),
        ("D1_Quant_Chip", "first_seal_hhmm", "Seal_Sec(<=935)", lambda d: d["first_seal_hhmm"] <= 935),
        ("D1_Quant_Chip", "first_seal_hhmm", "Seal_EarlyAM(<=1000)", lambda d: d["first_seal_hhmm"] <= 1000),
        ("D1_Quant_Chip", "first_seal_hhmm", "Seal_AM(936..1030)", lambda d: (d["first_seal_hhmm"] > 935) & (d["first_seal_hhmm"] <= 1030)),
        ("D1_Quant_Chip", "first_seal_hhmm", "Seal_Mid(1031..1330)", lambda d: (d["first_seal_hhmm"] > 1030) & (d["first_seal_hhmm"] <= 1330)),
        ("D1_Quant_Chip", "first_seal_hhmm", "Seal_PM(>1330)", lambda d: d["first_seal_hhmm"] > 1330),
        ("D1_Quant_Chip", "first_seal_hhmm", "Seal_Tail(>=1430)", lambda d: d["first_seal_hhmm"] >= 1430),
        ("D1_Quant_Chip", "reopen_cnt", "Reopen_0(==0)", lambda d: d["reopen_cnt"] == 0),
        ("D1_Quant_Chip", "reopen_cnt", "Reopen_1(==1)", lambda d: d["reopen_cnt"] == 1),
        ("D1_Quant_Chip", "reopen_cnt", "Reopen_2plus(>=2)", lambda d: d["reopen_cnt"] >= 2),
        ("D1_Quant_Chip", "seal_ratio", "SealRatio_Tiny(<0.015)", lambda d: d["seal_ratio"] < 0.015),
        ("D1_Quant_Chip", "seal_ratio", "SealRatio_Huge(>=0.15)", lambda d: d["seal_ratio"] >= 0.15),
        ("D1_Quant_Chip", "seal_x_turn", "HugeSeal_LowTurn(sr>=0.10&t<8)", lambda d: (d["seal_ratio"] >= 0.10) & (d["turn_pct"] < 8.0)),
        ("D1_Quant_Chip", "seal_x_turn", "ModSeal_HighTurn(sr<0.05&t>=15)", lambda d: (d["seal_ratio"] < 0.05) & (d["turn_pct"] >= 15.0)),
        ("D1_Quant_Chip", "sig_yizi", "Sig_Yizi(==1)", lambda d: d["sig_yizi"] == True),
        ("D1_Quant_Chip", "sig_yizi", "Sig_Turnover(==0)", lambda d: d["sig_yizi"] == False),
        ("D1_Quant_Chip", "open_ret", "Open_Low(<0%)", lambda d: d["open_ret"] < 0.0),
        ("D1_Quant_Chip", "open_ret", "Open_Flat(0..2%)", lambda d: (d["open_ret"] >= 0.0) & (d["open_ret"] < 0.02)),
        ("D1_Quant_Chip", "open_ret", "Open_Mod(2..5%)", lambda d: (d["open_ret"] >= 0.02) & (d["open_ret"] < 0.05)),
        ("D1_Quant_Chip", "open_ret", "Open_High(>=5%)", lambda d: d["open_ret"] >= 0.05),
        ("D1_Quant_Chip", "sig_amp", "Amp_Tight(<5%)", lambda d: d["sig_amp"] < 0.05),
        ("D1_Quant_Chip", "sig_amp", "Amp_Wide(>=12%)", lambda d: d["sig_amp"] >= 0.12),
    ]
    b += _q_buckets(df, "D1_Quant_Chip", "seal_ratio")
    return b


def append_d2_d3(df: pd.DataFrame, b: list[BucketSpec]) -> None:
    # D2: Capacity & Liquidity Shift
    b += [
        ("D2_Capacity_Liquidity", "real_free_mcap_yi", "Cap_Micro(<25yi)", lambda d: d["real_free_mcap_yi"] < 25.0),
        ("D2_Capacity_Liquidity", "real_free_mcap_yi", "Cap_Small(25..40yi)", lambda d: (d["real_free_mcap_yi"] >= 25.0) & (d["real_free_mcap_yi"] < 40.0)),
        ("D2_Capacity_Liquidity", "real_free_mcap_yi", "Cap_Mid(40..80yi)", lambda d: (d["real_free_mcap_yi"] >= 40.0) & (d["real_free_mcap_yi"] < 80.0)),
        ("D2_Capacity_Liquidity", "real_free_mcap_yi", "Cap_Large(>=80yi)", lambda d: d["real_free_mcap_yi"] >= 80.0),
        ("D2_Capacity_Liquidity", "amt_yi", "Amt_Tiny(<3yi)", lambda d: d["amt_yi"] < 3.0),
        ("D2_Capacity_Liquidity", "amt_yi", "Amt_Small(3..6yi)", lambda d: (d["amt_yi"] >= 3.0) & (d["amt_yi"] < 6.0)),
        ("D2_Capacity_Liquidity", "amt_yi", "Amt_Mid(6..15yi)", lambda d: (d["amt_yi"] >= 6.0) & (d["amt_yi"] < 15.0)),
        ("D2_Capacity_Liquidity", "amt_yi", "Amt_Large(>=15yi)", lambda d: d["amt_yi"] >= 15.0),
        ("D2_Capacity_Liquidity", "amt_yi", "Amt_Mega(>=30yi)", lambda d: d["amt_yi"] >= 30.0),
        ("D2_Capacity_Liquidity", "turn_pct", "Turn_Low(<5%)", lambda d: d["turn_pct"] < 5.0),
        ("D2_Capacity_Liquidity", "turn_pct", "Turn_Mid(5..12%)", lambda d: (d["turn_pct"] >= 5.0) & (d["turn_pct"] < 12.0)),
        ("D2_Capacity_Liquidity", "turn_pct", "Turn_High(12..25%)", lambda d: (d["turn_pct"] >= 12.0) & (d["turn_pct"] < 25.0)),
        ("D2_Capacity_Liquidity", "turn_pct", "Turn_Ext(>=25%)", lambda d: d["turn_pct"] >= 25.0),
        ("D2_Capacity_Liquidity", "amt_20d_mean", "Amt20_Tiny(<1.5yi)", lambda d: d["amt_20d_mean"] < 1.5),
        ("D2_Capacity_Liquidity", "amt_20d_mean", "Amt20_Mid(4..10yi)", lambda d: (d["amt_20d_mean"] >= 4.0) & (d["amt_20d_mean"] < 10.0)),
        ("D2_Capacity_Liquidity", "amt_20d_mean", "Amt20_Large(>=10yi)", lambda d: d["amt_20d_mean"] >= 10.0),
        ("D2_Capacity_Liquidity", "vol_surge_20d", "Surge_Low(<1.3x)", lambda d: d["vol_surge_20d"] < 1.3),
        ("D2_Capacity_Liquidity", "vol_surge_20d", "Surge_Mod(1.3..2.5x)", lambda d: (d["vol_surge_20d"] >= 1.3) & (d["vol_surge_20d"] < 2.5)),
        ("D2_Capacity_Liquidity", "vol_surge_20d", "Surge_Burst(>=4.5x)", lambda d: d["vol_surge_20d"] >= 4.5),
        ("D2_Capacity_Liquidity", "cap_x_amt", "MicroShrunk(cap<35&amt<3)", lambda d: (d["real_free_mcap_yi"] < 35.0) & (d["amt_yi"] < 3.0)),
        ("D2_Capacity_Liquidity", "cap_x_amt", "CapCore(cap>=50&amt>=10)", lambda d: (d["real_free_mcap_yi"] >= 50.0) & (d["amt_yi"] >= 10.0)),
    ]
    for c in ("real_free_mcap_yi", "amt_yi", "turn_pct", "amt_20d_mean"):
        b += _q_buckets(df, "D2_Capacity_Liquidity", c)

    # D3: Margin Leverage & Institutional Flow
    b += [
        ("D3_Margin_Inst", "margin_elig", "Margin_Elig(==1)", lambda d: d["margin_elig"] == True),
        ("D3_Margin_Inst", "margin_elig", "Margin_Non(==0)", lambda d: d["margin_elig"] != True),
        ("D3_Margin_Inst", "rz_amt_share", "RzShare_Low(<6%)", lambda d: d["rz_amt_share"] < 0.06),
        ("D3_Margin_Inst", "rz_amt_share", "RzShare_Mid(6..12%)", lambda d: (d["rz_amt_share"] >= 0.06) & (d["rz_amt_share"] < 0.12)),
        ("D3_Margin_Inst", "rz_amt_share", "RzShare_High(>=12%)", lambda d: d["rz_amt_share"] >= 0.12),
        ("D3_Margin_Inst", "rz_amt_share", "RzShare_Ext(>=18%)", lambda d: d["rz_amt_share"] >= 0.18),
        ("D3_Margin_Inst", "rzjme_yi", "RzNet_Sell(<0)", lambda d: d["rzjme_yi"] < 0.0),
        ("D3_Margin_Inst", "rzjme_yi", "RzNet_Buy(>0)", lambda d: d["rzjme_yi"] > 0.0),
        ("D3_Margin_Inst", "rzjme_yi", "RzNet_BigBuy(>=0.3)", lambda d: d["rzjme_yi"] >= 0.3),
        ("D3_Margin_Inst", "rzjme_to_amt", "RzNetShare_Neg(<-1%)", lambda d: d["rzjme_to_amt"] < -0.01),
        ("D3_Margin_Inst", "rzjme_to_amt", "RzNetShare_High(>=2%)", lambda d: d["rzjme_to_amt"] >= 0.02),
        ("D3_Margin_Inst", "rzyezb", "RzBal_Low(<2%)", lambda d: d["rzyezb"] < 2.0),
        ("D3_Margin_Inst", "rzyezb", "RzBal_High(>=5%)", lambda d: d["rzyezb"] >= 5.0),
        ("D3_Margin_Inst", "lhb_inst_net_1d_yi", "Inst1d_Sell(<0)", lambda d: d["lhb_inst_net_1d_yi"] < 0.0),
        ("D3_Margin_Inst", "lhb_inst_net_1d_yi", "Inst1d_Buy(>0)", lambda d: d["lhb_inst_net_1d_yi"] > 0.0),
        ("D3_Margin_Inst", "lhb_inst_net_1d_yi", "Inst1d_Big(>=0.3)", lambda d: d["lhb_inst_net_1d_yi"] >= 0.3),
        ("D3_Margin_Inst", "lhb_inst_net_yi", "Inst_Sell(<0)", lambda d: d["lhb_inst_net_yi"] < 0.0),
        ("D3_Margin_Inst", "lhb_inst_net_yi", "Inst_Buy(>0)", lambda d: d["lhb_inst_net_yi"] > 0.0),
        ("D3_Margin_Inst", "lhb_inst_net_yi", "Inst_Big(>=0.5)", lambda d: d["lhb_inst_net_yi"] >= 0.5),
        ("D3_Margin_Inst", "lhb_inst_share", "InstShare_High(>=2%)", lambda d: d["lhb_inst_share"] >= 0.02),
        ("D3_Margin_Inst", "fund_cnt_strict_pit", "Fund_0(==0)", lambda d: d["fund_cnt_strict_pit"].fillna(0) == 0),
        ("D3_Margin_Inst", "fund_cnt_strict_pit", "Fund_Ge10(>=10)", lambda d: d["fund_cnt_strict_pit"] >= 10),
        ("D3_Margin_Inst", "top50_pm_curr_yr_cnt", "Top50PM_Ge1(>=1)", lambda d: d["top50_pm_curr_yr_cnt"] >= 1),
        ("D3_Margin_Inst", "margin_x_inst", "Margin_x_InstPos", lambda d: (d["margin_elig"] == True) & (d["lhb_inst_net_yi"] > 0)),
        ("D3_Margin_Inst", "margin_x_inst", "Margin_x_RzHigh10", lambda d: (d["margin_elig"] == True) & (d["rz_amt_share"] >= 0.10)),
    ]


def append_d4_d5_d6(df: pd.DataFrame, b: list[BucketSpec]) -> None:
    # D4: Mainline Thickness & Sector Reflexivity
    b += [
        ("D4_Mainline_Reflexivity", "mr_amt_share", "SW2_Thin(<1%)", lambda d: d["mr_amt_share"] < 0.01),
        ("D4_Mainline_Reflexivity", "mr_amt_share", "SW2_Thick(>=3%)", lambda d: d["mr_amt_share"] >= 0.03),
        ("D4_Mainline_Reflexivity", "mr_amt_surge_20d", "SW2_Shrunk(<1.0)", lambda d: d["mr_amt_surge_20d"] < 1.0),
        ("D4_Mainline_Reflexivity", "mr_amt_surge_20d", "SW2_Surge(>=1.35)", lambda d: d["mr_amt_surge_20d"] >= 1.35),
        ("D4_Mainline_Reflexivity", "mr_amt_surge_20d", "SW2_Boom(>=1.8)", lambda d: d["mr_amt_surge_20d"] >= 1.8),
        ("D4_Mainline_Reflexivity", "mr_F_up_dn_spread_yi", "Spread_Neg(<0)", lambda d: d["mr_F_up_dn_spread_yi"] < 0.0),
        ("D4_Mainline_Reflexivity", "mr_F_up_dn_spread_yi", "Spread_Strong(>=50)", lambda d: d["mr_F_up_dn_spread_yi"] >= 50.0),
        ("D4_Mainline_Reflexivity", "mr_F_zt_1d", "SW2_Solo(<=1)", lambda d: d["mr_F_zt_1d"] <= 1),
        ("D4_Mainline_Reflexivity", "mr_F_zt_1d", "SW2_Pair(2..3)", lambda d: (d["mr_F_zt_1d"] >= 2) & (d["mr_F_zt_1d"] <= 3)),
        ("D4_Mainline_Reflexivity", "mr_F_zt_1d", "SW2_Wave(>=4)", lambda d: d["mr_F_zt_1d"] >= 4),
        ("D4_Mainline_Reflexivity", "mr_F_early_seal_ratio_2d", "SW2_Early_0(==0)", lambda d: d["mr_F_early_seal_ratio_2d"] == 0),
        ("D4_Mainline_Reflexivity", "mr_F_early_seal_ratio_2d", "SW2_Early_Hi(>=0.35)", lambda d: d["mr_F_early_seal_ratio_2d"] >= 0.35),
        ("D4_Mainline_Reflexivity", "mr_F_consec_zt_2d", "SW2_Consec_0(==0)", lambda d: d["mr_F_consec_zt_2d"] == 0),
        ("D4_Mainline_Reflexivity", "mr_F_consec_zt_2d", "SW2_Consec_Ge2(>=2)", lambda d: d["mr_F_consec_zt_2d"] >= 2),
        ("D4_Mainline_Reflexivity", "mr_F_lhb_inst_net_2d_yi", "SW2_Inst_Neg(<0)", lambda d: d["mr_F_lhb_inst_net_2d_yi"] < 0),
        ("D4_Mainline_Reflexivity", "mr_F_lhb_inst_net_2d_yi", "SW2_Inst_Pos(>0.5)", lambda d: d["mr_F_lhb_inst_net_2d_yi"] > 0.5),
        ("D4_Mainline_Reflexivity", "mr_F_margin_net_2d_chg", "SW2_Rz_Neg(<0)", lambda d: d["mr_F_margin_net_2d_chg"] < 0),
        ("D4_Mainline_Reflexivity", "mr_F_margin_net_2d_chg", "SW2_Rz_Pos(>1.0)", lambda d: d["mr_F_margin_net_2d_chg"] > 1.0),
        ("D4_Mainline_Reflexivity", "mkt_top1_sub_amt_share", "Conc_Low(<5%)", lambda d: d["mkt_top1_sub_amt_share"] < 0.05),
        ("D4_Mainline_Reflexivity", "mkt_top1_sub_amt_share", "Conc_High(>=8%)", lambda d: d["mkt_top1_sub_amt_share"] >= 0.08),
        ("D4_Mainline_Reflexivity", "mkt_amt_t1_yi", "Mkt_Shrunk(<1.0T)", lambda d: d["mkt_amt_t1_yi"] < 10000),
        ("D4_Mainline_Reflexivity", "mkt_amt_t1_yi", "Mkt_Vol13T(>=1.3T)", lambda d: d["mkt_amt_t1_yi"] >= 13000),
        ("D4_Mainline_Reflexivity", "mainline_x_seal", "Wave_EarlyCore(zt>=3&<=1030)", lambda d: (d["mr_F_zt_1d"] >= 3) & (d["first_seal_hhmm"] <= 1030)),
        ("D4_Mainline_Reflexivity", "mainline_x_seal", "Wave_LateFollow(zt>=4&>=1330)", lambda d: (d["mr_F_zt_1d"] >= 4) & (d["first_seal_hhmm"] >= 1330)),
    ]
    for c in ("mr_amt_share", "mr_F_up_dn_spread_ratio", "mr_F_rel_strength_2d", "mr_F_rotation_velocity",
              "mr_score_track1_info", "mr_score_track2_money", "mr_score_track4_reflex", "mr_ext_zt_amt_share"):
        b += _q_buckets(df, "D4_Mainline_Reflexivity", c)

    # D5: Non-Financial Authenticity x Tier x Volume Day Interaction
    b += [
        ("D5_Authenticity_Volume", "target_kpl_corr_rank_20d", "KPL20_Top3(<=3)", lambda d: d["target_kpl_corr_rank_20d"] <= 3),
        ("D5_Authenticity_Volume", "target_kpl_corr_rank_20d", "KPL20_Mid(4..15)", lambda d: (d["target_kpl_corr_rank_20d"] >= 4) & (d["target_kpl_corr_rank_20d"] <= 15)),
        ("D5_Authenticity_Volume", "target_kpl_corr_rank_20d", "KPL20_Tail(>15)", lambda d: d["target_kpl_corr_rank_20d"] > 15),
        ("D5_Authenticity_Volume", "target_kpl_corr_rank_20d", "KPL20_None(isna)", lambda d: d["target_kpl_corr_rank_20d"].isna()),
        ("D5_Authenticity_Volume", "target_kpl_corr_rank_60d", "KPL60_Top3(<=3)", lambda d: d["target_kpl_corr_rank_60d"] <= 3),
        ("D5_Authenticity_Volume", "target_kpl_corr_rank_60d", "KPL60_Tail(>15)", lambda d: d["target_kpl_corr_rank_60d"] > 15),
        ("D5_Authenticity_Volume", "kpl_theme_focus_180d", "Focus_0(==0)", lambda d: d["kpl_theme_focus_180d"] == 0),
        ("D5_Authenticity_Volume", "kpl_theme_focus_180d", "Focus_High(>=0.5)", lambda d: d["kpl_theme_focus_180d"] >= 0.5),
        ("D5_Authenticity_Volume", "mainop_match_kpl", "Mainop_Match(==1)", lambda d: d["mainop_match_kpl"] == 1),
        ("D5_Authenticity_Volume", "mainop_match_kpl", "Mainop_Miss(==0)", lambda d: d["mainop_match_kpl"] == 0),
        ("D5_Authenticity_Volume", "ir_neg_coldwater_90d", "IR_Coldwater(==1)", lambda d: d["ir_neg_coldwater_90d"] == 1),
        ("D5_Authenticity_Volume", "is_orthodox_union", "Ortho_Union(==1)", lambda d: d["is_orthodox_union"] == 1),
        ("D5_Authenticity_Volume", "hard_falsify_flag", "HardFalsify(==1)", lambda d: d["hard_falsify_flag"] == 1),
        ("D5_Authenticity_Volume", "auth_x_vol", "AuthHi(>=50)_x_Vol13T", lambda d: (d["auth_tape_nonfin_score"] >= 50) & (d["mkt_amt_t1_yi"] >= 13000)),
        ("D5_Authenticity_Volume", "auth_x_vol", "AuthLo(<35)_x_Vol13T", lambda d: (d["auth_tape_nonfin_score"] < 35) & (d["mkt_amt_t1_yi"] >= 13000)),
        ("D5_Authenticity_Volume", "auth_x_vol", "KPL20Top5_x_Vol13T", lambda d: (d["target_kpl_corr_rank_20d"] <= 5) & (d["mkt_amt_t1_yi"] >= 13000)),
        ("D5_Authenticity_Volume", "auth_x_vol", "KPL20Tail_x_Vol13T", lambda d: (d["target_kpl_corr_rank_20d"] > 15) & (d["mkt_amt_t1_yi"] >= 13000)),
        ("D5_Authenticity_Volume", "auth_x_vol", "Mainop1_x_Vol13T", lambda d: (d["mainop_match_kpl"] == 1) & (d["mkt_amt_t1_yi"] >= 13000)),
    ]
    for c in ("auth_tape_nonfin_score", "kpl_ex_corr_60d", "tape_corr_60d", "sw2_ex_corr_60d"):
        b += _q_buckets(df, "D5_Authenticity_Volume", c)

    # D6: Position & Return Memory Reversal
    b += [
        ("D6_Position_Memory", "ret_5d", "Ret5_Low(<10%)", lambda d: d["ret_5d"] < 0.10),
        ("D6_Position_Memory", "ret_5d", "Ret5_Mid(10..25%)", lambda d: (d["ret_5d"] >= 0.10) & (d["ret_5d"] < 0.25)),
        ("D6_Position_Memory", "ret_5d", "Ret5_High(>=25%)", lambda d: d["ret_5d"] >= 0.25),
        ("D6_Position_Memory", "ret_10d", "Ret10_Neg(<0%)", lambda d: d["ret_10d"] < 0.0),
        ("D6_Position_Memory", "ret_10d", "Ret10_High(>=25%)", lambda d: d["ret_10d"] >= 0.25),
        ("D6_Position_Memory", "ret_20d", "Ret20_Neg(<0%)", lambda d: d["ret_20d"] < 0.0),
        ("D6_Position_Memory", "ret_20d", "Ret20_Mod(0..20%)", lambda d: (d["ret_20d"] >= 0.0) & (d["ret_20d"] < 0.20)),
        ("D6_Position_Memory", "ret_20d", "Ret20_Strong(20..50%)", lambda d: (d["ret_20d"] >= 0.20) & (d["ret_20d"] < 0.50)),
        ("D6_Position_Memory", "ret_20d", "Ret20_Hot(>=50%)", lambda d: d["ret_20d"] >= 0.50),
        ("D6_Position_Memory", "ret_60d", "Ret60_Oversold(<-10%)", lambda d: d["ret_60d"] < -0.10),
        ("D6_Position_Memory", "ret_60d", "Ret60_Flat(-10..20%)", lambda d: (d["ret_60d"] >= -0.10) & (d["ret_60d"] < 0.20)),
        ("D6_Position_Memory", "ret_60d", "Ret60_Trend(>=30%)", lambda d: d["ret_60d"] >= 0.30),
        ("D6_Position_Memory", "dd_from_20d_high", "DD20_NewHigh(>=-0.5%)", lambda d: d["dd_from_20d_high"] >= -0.005),
        ("D6_Position_Memory", "dd_from_20d_high", "DD20_Near(-5..-0.5%)", lambda d: (d["dd_from_20d_high"] >= -0.05) & (d["dd_from_20d_high"] < -0.005)),
        ("D6_Position_Memory", "dd_from_20d_high", "DD20_Deep(<-12%)", lambda d: d["dd_from_20d_high"] < -0.12),
        ("D6_Position_Memory", "dist_ma5", "MA5_Below(<0)", lambda d: d["dist_ma5"] < 0.0),
        ("D6_Position_Memory", "dist_ma5", "MA5_Ext(>=12%)", lambda d: d["dist_ma5"] >= 0.12),
        ("D6_Position_Memory", "dist_ma20", "MA20_Below(<0)", lambda d: d["dist_ma20"] < 0.0),
        ("D6_Position_Memory", "dist_ma20", "MA20_Ext(>=20%)", lambda d: d["dist_ma20"] >= 0.20),
        ("D6_Position_Memory", "dist_ma60", "MA60_Below(<0)", lambda d: d["dist_ma60"] < 0.0),
        ("D6_Position_Memory", "dist_ma60", "MA60_Mod(0..20%)", lambda d: (d["dist_ma60"] >= 0.0) & (d["dist_ma60"] < 0.20)),
        ("D6_Position_Memory", "dist_ma60", "MA60_Ext(>=25%)", lambda d: d["dist_ma60"] >= 0.25),
        ("D6_Position_Memory", "zt_cnt_20d", "ZT20_Fresh(<=1)", lambda d: d["zt_cnt_20d"] <= 1),
        ("D6_Position_Memory", "zt_cnt_20d", "ZT20_Mid(2..3)", lambda d: (d["zt_cnt_20d"] >= 2) & (d["zt_cnt_20d"] <= 3)),
        ("D6_Position_Memory", "zt_cnt_20d", "ZT20_Yao(>=4)", lambda d: d["zt_cnt_20d"] >= 4),
        ("D6_Position_Memory", "zt_cnt_60d", "ZT60_Fresh(<=1)", lambda d: d["zt_cnt_60d"] <= 1),
        ("D6_Position_Memory", "zt_cnt_60d", "ZT60_Yao(>=5)", lambda d: d["zt_cnt_60d"] >= 5),
        ("D6_Position_Memory", "pos_combo", "Combo_NewHighTrend", lambda d: (d["dd_from_20d_high"] >= -0.01) & (d["dist_ma60"] > 0.15)),
        ("D6_Position_Memory", "pos_combo", "Combo_OversoldLow", lambda d: (d["ret_60d"] < -0.10) & (d["dist_ma60"] < 0.0)),
    ]
    for c in ("ret_20d", "ret_60d", "dd_from_20d_high", "dist_ma60"):
        b += _q_buckets(df, "D6_Position_Memory", c)


def get_all_buckets(df: pd.DataFrame) -> list[BucketSpec]:
    b = build_all_bucket_specs(df)
    append_d2_d3(df, b)
    append_d4_d5_d6(df, b)
    return b
