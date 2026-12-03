#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Strictly PIT rich atomic feature lookup from mainline_reflexivity_pit.parquet."""
from __future__ import annotations

import bisect
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
ML_DIR = SIM / "backtests_astock/rd_money_info_mainline_resonance_20261203"
ML_CACHE = ML_DIR / "_cache"
ML_PARQ = SIM / "data/feature_store/mainline_reflexivity_pit.parquet"

if str(ML_DIR) not in sys.path:
    sys.path.insert(0, str(ML_DIR))
import step2_scorecard_and_ablation as s2  # noqa: E402


def _f(rec: dict[str, Any], key: str, default: float = 0.0) -> float:
    v = rec.get(key, default)
    if v is None:
        return default
    fv = float(v)
    return default if np.isnan(fv) else fv


class RichMainlineLookup:
    """Attach ~48 strictly PIT atomic & cross-layer features for (sig_date <= buy_date-1, code6)."""

    def __init__(self, cutoff: str = "2026-12-02") -> None:
        tag = cutoff.replace("-", "")
        npz = np.load(ML_CACHE / f"stock_theme_pit_{tag}.npz", allow_pickle=True)
        self.cal = list(npz["cal"])
        self.d2i = {d: i for i, d in enumerate(self.cal)}
        self.codes = list(npz["codes"])
        self.c2j = {c: j for j, c in enumerate(self.codes)}
        self.sw2_list = list(npz["sw2_list"])
        self.sub_ids = list(npz["sub_ids"])
        self.stock_sw2 = npz["stock_sw2"]
        self.sub_mask = npz["sub_mask"]

        if cutoff == "2024-12-31":
            p_tr = pd.read_parquet(ML_CACHE / "panel_pit_trunc2024.parquet")
            df_sc = s2.score_panel_all_tracks(p_tr)
        else:
            df_sc = pd.read_parquet(ML_PARQ)
            df_sc = df_sc[df_sc["trade_date"] <= cutoff].copy()

        # Precompute daily market-level SUB_THEME stats & ranks
        sub_df = df_sc[df_sc["theme_layer"] == "SUB_THEME"].copy()
        sub_df["_rk_t4"] = sub_df.groupby("trade_date")["score_track4_reflex"].rank(ascending=False, method="min")
        sub_df["_rk_nb"] = sub_df.groupby("trade_date")["score_t4_no_brk_pen"].rank(ascending=False, method="min")
        self.mkt_ctx: dict[str, dict[str, float]] = {}
        for dt, g in sub_df.groupby("trade_date", sort=False):
            rot_out = g[g["amt_share"] >= 0.015].nsmallest(3, "F_rotation_velocity")
            rot_in = g[g["score_track4_reflex"] >= 45.0].nlargest(3, "F_rotation_velocity")
            rot_int = float(rot_in["F_rotation_velocity"].mean() - rot_out["F_rotation_velocity"].mean()) if (len(rot_in) and len(rot_out)) else 0.0
            self.mkt_ctx[str(dt)] = {
                "mkt_rot_intensity": round(rot_int, 4),
                "mkt_top1_t4": float(g["score_track4_reflex"].max()),
                "mkt_top3_t4": float(g["score_track4_reflex"].nlargest(3).mean()),
                "mkt_n_brk": float(g["F_spiral_break_alert"].sum()),
                "mkt_n_q1": float((g["quadrant"] == "Q1_Resonance").sum()),
                "mkt_ext_yizi_cnt": float(g["ext_yizi_cnt"].max()),
            }

        self.sw2_lu: dict[tuple[str, str], dict[str, Any]] = {}
        self.sub_lu: dict[tuple[str, str], dict[str, Any]] = {}
        for r in df_sc[df_sc["theme_layer"] == "SW2"].to_dict("records"):
            self.sw2_lu[(str(r["trade_date"]), str(r["theme_id"]))] = r
        for r in sub_df.to_dict("records"):
            self.sub_lu[(str(r["trade_date"]), str(r["theme_id"]))] = r

    def attach(self, df: pd.DataFrame, code_col: str = "c6", sig_col: str | None = "sig_date", buy_col: str = "buy_date") -> pd.DataFrame:
        rows = []
        cal, d2i, c2j = self.cal, self.d2i, self.c2j
        for r in df.itertuples(index=False):
            c6 = str(getattr(r, code_col)).split("|")[0].zfill(6)
            bdt = str(getattr(r, buy_col))[:10]
            sdt = str(getattr(r, sig_col))[:10] if (sig_col and hasattr(r, sig_col) and getattr(r, sig_col)) else ""
            if (not sdt) or (sdt >= bdt) or (sdt not in d2i):
                bi = bisect.bisect_left(cal, bdt) - 1
                sdt = cal[bi] if bi >= 0 else ""
            ti = d2i.get(sdt)
            j = c2j.get(c6)
            mc = self.mkt_ctx.get(sdt, {})
            if ti is None or j is None:
                rows.append({"ml_ok": 0, "ml_sig_date": sdt, **mc})
                continue

            sw2_i = int(self.stock_sw2[ti, j])
            sw2_nm = self.sw2_list[sw2_i] if sw2_i >= 0 else ""
            sw = self.sw2_lu.get((sdt, sw2_nm), {})

            mval = int(self.sub_mask[ti, j])
            subs = [self.sub_lu[(sdt, tid)] for si, tid in enumerate(self.sub_ids) if ((mval >> si) & 1) and ((sdt, tid) in self.sub_lu)]

            if subs:
                bs = max(subs, key=lambda x: float(x["score_track4_reflex"]))
                bs_nb = max(subs, key=lambda x: float(x["score_t4_no_brk_pen"]))
                has_sub = 1
            else:
                bs = sw
                bs_nb = sw
                has_sub = 0

            sw_t4 = _f(sw, "score_track4_reflex", 50.0)
            sw_nb = _f(sw, "score_t4_no_brk_pen", sw_t4)
            sw_t2 = _f(sw, "score_track2_money", 50.0)
            bs_t4 = _f(bs, "score_track4_reflex", 50.0)
            bs_nb_s = _f(bs_nb, "score_t4_no_brk_pen", 50.0)
            bs_t2 = max((_f(x, "score_track2_money", 50.0) for x in subs), default=sw_t2)

            src_list = subs if subs else ([sw] if sw else [])
            any_q1 = int(any(x.get("quadrant") == "Q1_Resonance" for x in src_list))
            any_q2 = int(any(x.get("quadrant") == "Q2_StealthFlow" for x in src_list))
            any_q3 = int(any(x.get("quadrant") == "Q3_EmptyNoise" for x in src_list))
            any_q4 = int(any(x.get("quadrant") == "Q4_BleedSource" for x in src_list))
            all_q3 = int(bool(src_list) and all(x.get("quadrant") == "Q3_EmptyNoise" for x in src_list))
            any_brk = int(any(_f(x, "F_spiral_break_alert") > 0.5 for x in src_list) or (_f(sw, "F_spiral_break_alert") > 0.5))
            bs_brk = int(_f(bs, "F_spiral_break_alert") > 0.5)
            bs_nb_brk = int(_f(bs_nb, "F_spiral_break_alert") > 0.5)
            sw_brk = int(_f(sw, "F_spiral_break_alert") > 0.5)
            any_bcn08 = int(any(_f(x, "F_beacon_20cm_08_cnt_2d") >= 1 for x in src_list) or (_f(sw, "F_beacon_20cm_08_cnt_2d") >= 1))
            any_bcn05 = int(any(_f(x, "F_beacon_20cm_05_cnt_2d") >= 1 for x in src_list) or (_f(sw, "F_beacon_20cm_05_cnt_2d") >= 1))

            dual_t4 = 0.65 * bs_t4 + 0.35 * sw_t4 if has_sub else sw_t4
            dual_t4_nb = 0.65 * bs_nb_s + 0.35 * sw_nb if has_sub else sw_nb
            dual_t2 = 0.65 * bs_t2 + 0.35 * sw_t2 if has_sub else sw_t2

            rows.append({
                "ml_ok": 1, "ml_sig_date": sdt, "has_sub": has_sub, "n_subs": len(subs),
                "sw2_name": sw2_nm, "best_sub_name": str(bs.get("theme_name", "")),
                "best_sub_nb_name": str(bs_nb.get("theme_name", "")),
                "dual_t4": round(dual_t4, 2), "dual_t4_nb": round(dual_t4_nb, 2), "dual_t2": round(dual_t2, 2),
                "sw2_t4": round(sw_t4, 2), "sw2_t4_nb": round(sw_nb, 2), "sw2_t2": round(sw_t2, 2),
                "bs_t4": round(bs_t4, 2), "bs_t4_nb": round(bs_nb_s, 2), "bs_t2": round(bs_t2, 2),
                "bs_rk_t4": _f(bs, "_rk_t4", 60.0), "bs_rk_nb": _f(bs_nb, "_rk_nb", 60.0),
                "bs_q": str(bs.get("quadrant", "Q0_Neutral")), "bs_nb_q": str(bs_nb.get("quadrant", "Q0_Neutral")),
                "sw2_q": str(sw.get("quadrant", "Q0_Neutral")),
                "any_q1": any_q1, "any_q2": any_q2, "any_q12": int(any_q1 or any_q2),
                "any_q3": any_q3, "any_q4": any_q4, "all_q3": all_q3,
                "bs_is_q12": int(bs.get("quadrant") in ("Q1_Resonance", "Q2_StealthFlow")),
                "bs_is_q4": int(bs.get("quadrant") == "Q4_BleedSource"),
                "any_brk": any_brk, "bs_brk": bs_brk, "bs_nb_brk": bs_nb_brk, "sw2_brk": sw_brk,
                "any_bcn08": any_bcn08, "any_bcn05": any_bcn05,
                "bs_bcn08": int(_f(bs_nb, "F_beacon_20cm_08_cnt_2d") >= 1),
                "sw2_bcn08": int(_f(sw, "F_beacon_20cm_08_cnt_2d") >= 1),
                "bs_sp": _f(bs, "F_news_to_flow_spiral"), "bs_nb_sp": _f(bs_nb, "F_news_to_flow_spiral"),
                "max_sp": max((_f(x, "F_news_to_flow_spiral") for x in src_list), default=0.0),
                "bs_cw": _f(bs_nb, "F_catalyst_waves_10d"), "max_cw": max((_f(x, "F_catalyst_waves_10d") for x in src_list), default=0.0),
                "bs_diff": _f(bs_nb, "F_diffusion_relay_5d"),
                "bs_amt_sh1": _f(bs_nb, "F_amt_share_1d_chg"), "bs_amt_sh2": _f(bs_nb, "F_amt_share_2d_chg"),
                "bs_amt_surge": _f(bs_nb, "amt_surge_20d", 1.0), "bs_amt_sh": _f(bs_nb, "amt_share"),
                "bs_sp_1d": _f(bs_nb, "F_up_dn_spread_ratio"), "bs_sp_2d": _f(bs_nb, "F_up_dn_spread_ratio_2d"),
                "bs_rel_sp_2d": _f(bs_nb, "F_rel_spread_ratio_2d"),
                "bs_big_up": _f(bs_nb, "F_big_core_up"), "bs_big_net": _f(bs_nb, "F_big_core_net"),
                "bs_big_up2d": _f(bs_nb, "F_big_core_up_2d"),
                "max_big_up2d": max((_f(x, "F_big_core_up_2d") for x in src_list), default=0.0),
                "bs_zt1": _f(bs_nb, "F_zt_1d"), "bs_zt2": _f(bs_nb, "F_zt_breadth_2d"),
                "bs_el20_2d": _f(bs_nb, "F_20cm_elastic_cnt_2d"), "bs_early_r2": _f(bs_nb, "F_early_seal_ratio_2d"),
                "bs_consec2": _f(bs_nb, "F_consec_zt_2d"),
                "bs_lhb_cnt": _f(bs_nb, "F_lhb_inst_cnt_2d"), "bs_lhb_net": _f(bs_nb, "F_lhb_inst_net_2d_yi"),
                "bs_rel1": _f(bs_nb, "F_rel_strength_1d"), "bs_rel2": _f(bs_nb, "F_rel_strength_2d"),
                "bs_ex5": _f(bs_nb, "ex_5d_prior"), "bs_ex10": _f(bs_nb, "ex_10d_prior"),
                "bs_rot_vel": _f(bs_nb, "F_rotation_velocity"), "bs_rk_rot": _f(bs_nb, "rk_rot_vel", 0.5),
                "bs_rk_amt2": _f(bs_nb, "rk_amt_sh_2d_chg", 0.5),
                "bs_news7": _f(bs_nb, "F_news_delta_7d"), "bs_flash1": _f(bs_nb, "F_flash_1d_z60"),
                "bs_ir_z": _f(bs_nb, "F_ir_z60"), "bs_reg5": _f(bs_nb, "F_reg_suppression_5d"),
                "bs_us_dec": int(_f(bs_nb, "F_us_decouple_signal") > 0.5),
                "bs_oth_top1_r1": _f(bs_nb, "other_top1_r1"), "bs_oth_zt_sh": _f(bs_nb, "other_top1_zt_amt_share"),
                "bs_oth_yz_sh": _f(bs_nb, "other_top1_yizi_amt_share"), "bs_ext_yz_sh": _f(bs_nb, "ext_yizi_amt_share"),
                "bs_ext_yz_cnt": _f(bs_nb, "ext_yizi_cnt"),
                "sw2_sp": _f(sw, "F_news_to_flow_spiral"), "sw2_amt_sh2": _f(sw, "F_amt_share_2d_chg"),
                "sw2_big_up2d": _f(sw, "F_big_core_up_2d"), "sw2_oth_yz_sh": _f(sw, "other_top1_yizi_amt_share"),
                **mc,
            })
        return pd.concat([df.reset_index(drop=True), pd.DataFrame(rows)], axis=1)
