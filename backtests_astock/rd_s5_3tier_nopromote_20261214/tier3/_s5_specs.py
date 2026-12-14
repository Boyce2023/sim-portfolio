#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_s5_specs.py — Exact candidate definitions (Revival Group 1 + 2026/26H2 Emerging Group 2)."""
from __future__ import annotations

import datetime, json, sys
from typing import Any
import numpy as np
import pandas as pd

from _s5_common import ERA_INJ, RELAY_G5, ec

if str(RELAY_G5) not in sys.path:
    sys.path.insert(0, str(RELAY_G5))


def _load_injector_qstats() -> dict[str, dict[str, Any]]:
    raw = json.loads((ERA_INJ / "era_injector_results.json").read_text(encoding="utf-8"))
    out: dict[str, dict[str, Any]] = {}
    for r in raw["top_candidates"]:
        out[str(r["rank_id"])] = {
            "source": str(r["source"]), "col": str(r["col"]),
            "q_stats": dict(r["q_stats_21_24"]),
            "is_bin": str(r["col"]) in ("sw_match_kpl", "abn_neg_eco"),
        }
    return out


def compute_pit_qstats(
    hub: Any, st: dict[str, Any], pit_keys: tuple[str, ...], source: str, col: str,
) -> dict[str, float]:
    """Compute strictly <= 2024-12-31 PIT quantiles on strategy's raw candidate universe."""
    dfs = [st["ctx"]["pit"][k] for k in pit_keys]
    df = pd.concat(dfs, ignore_index=True)
    dts_b = df["buy_date"].astype(str).str[:10].to_numpy(dtype="<U10")
    dts_s = df["sig_date"].astype(str).str[:10].to_numpy(dtype="<U10")
    c6s = df["code6"].astype(str).str.zfill(6).to_numpy()
    v = hub.get_vector(source, col, dts_b, dts_s, c6s)
    _, _, qst = ec.normalize_pit_21_24(v, dts_b)
    return qst


def _eval_rule_vec(
    spec: dict[str, Any], hub: Any, dts_b: np.ndarray, dts_s: np.ndarray, c6s: np.ndarray,
    tox_lu: dict[str, list[str]] | None = None,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Evaluate raw (un-switched) delta and keep_mask for a candidate spec on (dts_b, dts_s, c6s)."""
    n = len(dts_b)
    mode = spec["mode"]
    w = float(spec.get("w", 0.0))

    if mode == "CUSTOM_TOX_1TO2":
        assert tox_lu is not None
        km = np.ones(n, dtype=bool)
        for i, (bd, c6) in enumerate(zip(dts_b, c6s)):
            lo = f"{(datetime.date.fromisoformat(str(bd)[:10]) - datetime.timedelta(days=90)).isoformat()} 00:00:00"
            if any(lo <= p < f"{str(bd)[:10]} 09:25:00" for p in tox_lu.get(str(c6).zfill(6), [])):
                km[i] = False
        return np.zeros(n, dtype=float), km

    if mode == "COMBO_SHRUNK_REOPEN0":
        ro = hub.get_vector("sfc", "reopen_cnt", dts_b, dts_s, c6s)
        av = hub.get_vector("sfc", "amt_vs_20d", dts_b, dts_s, c6s)
        tp = hub.get_vector("sfc", "turn_pct", dts_b, dts_s, c6s)
        hit = (ro == 0.0) & ((av < float(spec["av_thr"])) | (tp < float(spec["tp_thr"])))
        if spec.get("veto", False):
            return np.zeros(n, dtype=float), ~hit
        return np.where(hit, w, 0.0), None

    if mode == "COMBO_LOTURN_WKSEAL":
        tp = hub.get_vector("sfc", "turn_pct", dts_b, dts_s, c6s)
        if spec["submode"] == "tiny_seal":
            sr = hub.get_vector("sfc", "seal_ratio", dts_b, dts_s, c6s)
            hit = (tp < float(spec["tp_thr"])) & (sr < float(spec["sr_thr"]))
        elif spec["submode"] == "late_seal":
            fs = hub.get_vector("sfc", "first_seal_hhmm", dts_b, dts_s, c6s)
            hit = (tp < float(spec["tp_thr"])) & (fs >= float(spec["fs_thr"]))
        else:
            raise ValueError(spec["submode"])
        if spec.get("veto", False):
            return np.zeros(n, dtype=float), ~hit
        return np.where(hit, w, 0.0), None

    v = hub.get_vector(spec["source"], spec["col"], dts_b, dts_s, c6s)
    fin = np.isfinite(v)

    if mode == "THRESH_LT":
        hit = fin & (v < float(spec["thr"]))
        return (np.zeros(n, dtype=float), ~hit) if spec.get("veto", False) else (np.where(hit, w, 0.0), None)
    if mode == "THRESH_GE":
        hit = fin & (v >= float(spec["thr"]))
        return (np.zeros(n, dtype=float), ~hit) if spec.get("veto", False) else (np.where(hit, w, 0.0), None)
    if mode == "THRESH_EQ":
        hit = fin & (np.abs(v - float(spec["thr"])) < 1e-6)
        return (np.zeros(n, dtype=float), ~hit) if spec.get("veto", False) else (np.where(hit, w, 0.0), None)

    qs = spec["q_stats"]
    q10, q25, q90 = float(qs["q10"]), float(qs["q25"]), float(qs["q90"])
    is_bin = bool(spec.get("is_bin", False))
    if is_bin:
        s_pos = np.where(fin, v, 0.0)
        low_tail = fin & (v <= 0.5)
    elif q90 - q10 < 1e-9:
        s_pos = np.where(fin & (v > q10), 1.0, 0.0)
        low_tail = (~fin) | (v <= q25)
    else:
        s_pos = np.where(fin, np.clip((v - q10) / (q90 - q10), 0.0, 1.0), 0.0)
        low_tail = (~fin) | (v <= q25)
    high_tail = (s_pos >= 0.75) if not is_bin else (s_pos > 0.5)

    if mode == "PEN_LOW":
        return np.where(low_tail, w, 0.0), None
    if mode == "PEN_HIGH":
        return np.where(high_tail, w, 0.0), None
    if mode == "REV":
        return s_pos * w, None
    if mode == "REV_INV":
        return (1.0 - s_pos) * w, None
    if mode == "VETO_LOW":
        return np.zeros(n, dtype=float), ~low_tail
    if mode == "VETO_HIGH":
        return np.zeros(n, dtype=float), ~high_tail
    raise ValueError(f"Unknown mode: {mode}")


def build_all_candidate_specs(hub: Any, st: dict[str, Any]) -> list[dict[str, Any]]:
    inj = _load_injector_qstats()
    q_34_surge = compute_pit_qstats(hub, st, ("34",), "mlr", "amt_surge_20d")
    q_34_money = compute_pit_qstats(hub, st, ("34",), "mlr", "score_track2_money")
    q_45_ma60 = compute_pit_qstats(hub, st, ("45",), "sfc", "dist_ma60")
    q_23_turn = compute_pit_qstats(hub, st, ("23h", "23t"), "sfc", "turn_pct")
    q_23_av20 = compute_pit_qstats(hub, st, ("23h", "23t"), "sfc", "amt_vs_20d")
    q_23_sr = compute_pit_qstats(hub, st, ("23h", "23t"), "sfc", "seal_ratio")

    specs: list[dict[str, Any]] = [
        # --- Group 1: Revival of prior candidates + Anchor + Negative Control ---
        {"cid": "G1_ANC_2to3_auth_nf_p10", "group": "REVIVAL", "strategy": "2to3", "source": "auth", "col": "auth_tape_nonfin_score",
         "mode": "PEN_LOW", "w": -10.0, "q_stats": inj["ANC"]["q_stats"], "label": "ANC 2to3非财务正宗分<=40.72扣10"},
        {"cid": "G1_ANC_2to3_auth_nf_veto", "group": "REVIVAL", "strategy": "2to3", "source": "auth", "col": "auth_tape_nonfin_score",
         "mode": "VETO_LOW", "w": 0.0, "q_stats": inj["ANC"]["q_stats"], "label": "ANC 2to3非财务正宗分<=40.72否决"},
        {"cid": "G1_E01_2to3_kpl_foc_p10", "group": "REVIVAL", "strategy": "2to3", "source": "auth", "col": "kpl_theme_focus_180d",
         "mode": "PEN_LOW", "w": -10.0, "q_stats": inj["E01"]["q_stats"], "label": "E01 2to3题材专注度<=0.50扣10"},
        {"cid": "G1_E01_2to3_kpl_foc_veto", "group": "REVIVAL", "strategy": "2to3", "source": "auth", "col": "kpl_theme_focus_180d",
         "mode": "VETO_LOW", "w": 0.0, "q_stats": inj["E01"]["q_stats"], "label": "E01 2to3题材专注度<=0.50否决"},
        {"cid": "G1_E07_2to3_fund_cnt_p5", "group": "REVIVAL", "strategy": "2to3", "source": "auth", "col": "fund_cnt_pit",
         "mode": "PEN_LOW", "w": -5.0, "q_stats": inj["E07"]["q_stats"], "label": "E07 2to3低公募持仓<=2扣5"},
        {"cid": "G1_E07_2to3_fund_cnt_p10", "group": "REVIVAL", "strategy": "2to3", "source": "auth", "col": "fund_cnt_pit",
         "mode": "PEN_LOW", "w": -10.0, "q_stats": inj["E07"]["q_stats"], "label": "E07 2to3低公募持仓<=2扣10"},
        {"cid": "G1_REF3_2to3_kpl_c20_p10", "group": "REVIVAL", "strategy": "2to3", "source": "auth", "col": "rev_top1_kpl_corr_20d",
         "mode": "PEN_HIGH", "w": -10.0, "q_stats": inj["REF3"]["q_stats"], "label": "REF3 2to3近20日主线强相关拥挤扣10"},
        {"cid": "G1_REF3_2to3_kpl_c20_veto", "group": "REVIVAL", "strategy": "2to3", "source": "auth", "col": "rev_top1_kpl_corr_20d",
         "mode": "VETO_HIGH", "w": 0.0, "q_stats": inj["REF3"]["q_stats"], "label": "REF3 2to3近20日主线强相关拥挤否决"},
        {"cid": "G1_E02_L4_mainop_r8", "group": "REVIVAL", "strategy": "L4_F061_S45", "source": "auth", "col": "mainop_match_rev_pct",
         "mode": "REV", "w": -8.0, "q_stats": inj["E02"]["q_stats"], "label": "E02 L4老主营文本匹配占比反向扣8"},
        {"cid": "G1_E03_L4_sw_match_r5", "group": "REVIVAL", "strategy": "L4_F061_S45", "source": "auth", "col": "sw_match_kpl",
         "mode": "REV", "w": -5.0, "is_bin": True, "q_stats": inj["E03"]["q_stats"], "label": "E03 L4静态申万匹配反向扣5"},
        {"cid": "G1_E03_L4_sw_match_veto", "group": "REVIVAL", "strategy": "L4_F061_S45", "source": "auth", "col": "sw_match_kpl",
         "mode": "VETO_HIGH", "w": 0.0, "is_bin": True, "q_stats": inj["E03"]["q_stats"], "label": "E03 L4静态申万匹配否决"},
        {"cid": "G1_E10_L4_quant_p3", "group": "REVIVAL", "strategy": "L4_F061_S45", "source": "sfc", "col": "lhb_quant_net_ratio",
         "mode": "PEN_LOW", "w": -3.0, "q_stats": inj["E10"]["q_stats"], "label": "E10 L4量化净卖占比低分位扣3"},
        {"cid": "G1_E05_CTRL_3to4_inst_vh", "group": "CTRL", "strategy": "3to4_S45", "source": "sfc", "col": "lhb_inst_net_yi",
         "mode": "VETO_HIGH", "w": 0.0, "q_stats": inj["E05"]["q_stats"], "label": "对照 E05 3to4机构净买高位否决"},

        # --- Group 2: 2026 / 26H2 Emerging Micro Changes ---
        # 2a. 3to4 industry turnover surge (low volume / weak sector penalty)
        {"cid": "G2_3to4_mrsurge_q25_p10", "group": "EMERGING", "strategy": "3to4_S45", "source": "mlr", "col": "amt_surge_20d",
         "mode": "PEN_LOW", "w": -10.0, "q_stats": q_34_surge, "label": "3to4 行业成交放量低分位(<=1.05)扣10"},
        {"cid": "G2_3to4_mrsurge_q25_veto", "group": "EMERGING", "strategy": "3to4_S45", "source": "mlr", "col": "amt_surge_20d",
         "mode": "VETO_LOW", "w": 0.0, "q_stats": q_34_surge, "label": "3to4 行业成交放量低分位(<=1.05)否决"},
        {"cid": "G2_3to4_mrsurge_lt10_p10", "group": "EMERGING", "strategy": "3to4_S45", "source": "mlr", "col": "amt_surge_20d",
         "mode": "THRESH_LT", "thr": 1.0, "w": -10.0, "label": "3to4 行业缩量(<1.0x)扣10"},
        {"cid": "G2_3to4_mrsurge_lt10_veto", "group": "EMERGING", "strategy": "3to4_S45", "source": "mlr", "col": "amt_surge_20d",
         "mode": "THRESH_LT", "thr": 1.0, "w": 0.0, "veto": True, "label": "3to4 行业缩量(<1.0x)否决"},
        {"cid": "G2_3to4_mrmoney_q25_p10", "group": "EMERGING", "strategy": "3to4_S45", "source": "mlr", "col": "score_track2_money",
         "mode": "PEN_LOW", "w": -10.0, "q_stats": q_34_money, "label": "3to4 弱行业资金分低分位扣10"},

        # 2b. 4to5 high dist_ma60 / lhb_youzi_net_yi < 0 / lhb_lasa_buy_pct >= 5%
        {"cid": "G2_4to5_ma60_hi_p8", "group": "EMERGING", "strategy": "4to5_S45", "source": "sfc", "col": "dist_ma60",
         "mode": "PEN_HIGH", "w": -8.0, "q_stats": q_45_ma60, "label": "4to5 高偏离dist_ma60>=q75扣8"},
        {"cid": "G2_4to5_ma60_hi_veto", "group": "EMERGING", "strategy": "4to5_S45", "source": "sfc", "col": "dist_ma60",
         "mode": "VETO_HIGH", "w": 0.0, "q_stats": q_45_ma60, "label": "4to5 高偏离dist_ma60>=q75否决"},
        {"cid": "G2_4to5_ma60_ge50_p8", "group": "EMERGING", "strategy": "4to5_S45", "source": "sfc", "col": "dist_ma60",
         "mode": "THRESH_GE", "thr": 0.50, "w": -8.0, "label": "4to5 dist_ma60>=0.50扣8"},
        {"cid": "G2_4to5_youzi_neg_p8", "group": "EMERGING", "strategy": "4to5_S45", "source": "sfc", "col": "lhb_youzi_net_yi",
         "mode": "THRESH_LT", "thr": 0.0, "w": -8.0, "label": "4to5 昨日游资净卖出(<0)扣8"},
        {"cid": "G2_4to5_youzi_neg_veto", "group": "EMERGING", "strategy": "4to5_S45", "source": "sfc", "col": "lhb_youzi_net_yi",
         "mode": "THRESH_LT", "thr": 0.0, "w": 0.0, "veto": True, "label": "4to5 昨日游资净卖出(<0)否决"},
        {"cid": "G2_4to5_lasa_ge5_p8", "group": "EMERGING", "strategy": "4to5_S45", "source": "sfc", "col": "lhb_lasa_buy_pct",
         "mode": "THRESH_GE", "thr": 5.0, "w": -8.0, "label": "4to5 拉萨买占>=5%扣8"},
        {"cid": "G2_4to5_lasa_ge5_veto", "group": "EMERGING", "strategy": "4to5_S45", "source": "sfc", "col": "lhb_lasa_buy_pct",
         "mode": "THRESH_GE", "thr": 5.0, "w": 0.0, "veto": True, "label": "4to5 拉萨买占>=5%否决"},

        # 2c. 1to2 cleaned tox (S2c) & next-day 09:35 weak exit (S1c)
        {"cid": "G2_1to2_S1c_exit0935", "group": "EMERGING", "strategy": "1to2", "source": "relay", "col": "ov_s1c",
         "mode": "EXIT_OVERRIDE", "w": 0.0, "label": "1to2 S1c清洗硬伤次日09:35弱走"},
        {"cid": "G2_1to2_S2c_exitM1off", "group": "EMERGING", "strategy": "1to2", "source": "relay", "col": "ov_s2c",
         "mode": "EXIT_OVERRIDE", "w": 0.0, "label": "1to2 S2c清洗硬伤剔除M1豁免"},
        {"cid": "G2_1to2_S2c_buy_tox", "group": "EMERGING", "strategy": "1to2", "source": "tox", "col": "strict_tox90",
         "mode": "CUSTOM_TOX_1TO2", "w": 0.0, "label": "1to2 清洗后90日毒丸买点否决"},
        {"cid": "G2_1to2_lasa_ge15_p20", "group": "EMERGING", "strategy": "1to2", "source": "sfc", "col": "lhb_lasa_buy_pct",
         "mode": "THRESH_GE", "thr": 15.0, "w": -20.0, "label": "1to2 拉萨买占>=15%扣20"},

        # 2d. 2to3 shrunk zero-reopen & low-turnover weak-seal
        {"cid": "G2_2to3_reopen0_p10", "group": "EMERGING", "strategy": "2to3", "source": "sfc", "col": "reopen_cnt",
         "mode": "THRESH_EQ", "thr": 0.0, "w": -10.0, "label": "2to3 零炸板(reopen==0)扣10"},
        {"cid": "G2_2to3_reopen0_veto", "group": "EMERGING", "strategy": "2to3", "source": "sfc", "col": "reopen_cnt",
         "mode": "THRESH_EQ", "thr": 0.0, "w": 0.0, "veto": True, "label": "2to3 零炸板(reopen==0)否决"},
        {"cid": "G2_2to3_shrunk_ro0_p10", "group": "EMERGING", "strategy": "2to3", "source": "sfc", "col": "reopen_cnt",
         "mode": "COMBO_SHRUNK_REOPEN0", "av_thr": float(np.median([q_23_av20["q25"], q_23_av20["q75"]])),
         "tp_thr": 11.0, "w": -10.0, "label": "2to3 缩量零炸板扣10"},
        {"cid": "G2_2to3_shrunk_ro0_veto", "group": "EMERGING", "strategy": "2to3", "source": "sfc", "col": "reopen_cnt",
         "mode": "COMBO_SHRUNK_REOPEN0", "av_thr": float(np.median([q_23_av20["q25"], q_23_av20["q75"]])),
         "tp_thr": 11.0, "w": 0.0, "veto": True, "label": "2to3 缩量零炸板否决"},
        {"cid": "G2_2to3_turn_q25_p10", "group": "EMERGING", "strategy": "2to3", "source": "sfc", "col": "turn_pct",
         "mode": "PEN_LOW", "w": -10.0, "q_stats": q_23_turn, "label": "2to3 低换手<=q25(6.4%)扣10"},
        {"cid": "G2_2to3_turn_lt8_p10", "group": "EMERGING", "strategy": "2to3", "source": "sfc", "col": "turn_pct",
         "mode": "THRESH_LT", "thr": 8.0, "w": -10.0, "label": "2to3 低换手<8%扣10"},
        {"cid": "G2_2to3_turn_lt8_veto", "group": "EMERGING", "strategy": "2to3", "source": "sfc", "col": "turn_pct",
         "mode": "THRESH_LT", "thr": 8.0, "w": 0.0, "veto": True, "label": "2to3 低换手<8%否决"},
        {"cid": "G2_2to3_loturn_tinyseal_p10", "group": "EMERGING", "strategy": "2to3", "source": "sfc", "col": "turn_pct",
         "mode": "COMBO_LOTURN_WKSEAL", "submode": "tiny_seal", "tp_thr": 8.0, "sr_thr": float(q_23_sr["q25"]),
         "w": -10.0, "label": "2to3 低换手(<8%)且弱封单(<=q25)扣10"},
        {"cid": "G2_2to3_loturn_lateseal_p10", "group": "EMERGING", "strategy": "2to3", "source": "sfc", "col": "turn_pct",
         "mode": "COMBO_LOTURN_WKSEAL", "submode": "late_seal", "tp_thr": 8.0, "fs_thr": 1330.0,
         "w": -10.0, "label": "2to3 低换手(<8%)且午后弱封(>=1330)扣10"},
        {"cid": "G2_2to3_seal_huge15_p10", "group": "EMERGING", "strategy": "2to3", "source": "sfc", "col": "seal_ratio",
         "mode": "THRESH_GE", "thr": 0.15, "w": -10.0, "label": "2to3 巨额封单(>=0.15)扣10"},
    ]
    return specs
