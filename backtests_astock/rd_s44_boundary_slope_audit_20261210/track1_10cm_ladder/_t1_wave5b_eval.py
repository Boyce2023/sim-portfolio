#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_t1_wave5b_eval.py — Wave 5B Forward-Mirror evaluator & pool patchers for all 4 10cm strategies."""
from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd

import _t1_common as tc  # noqa: E402
import _fm_daybyday_engine as fe  # noqa: E402
import _fm_pit_audit as pa  # noqa: E402
import _w2a_common as wc  # noqa: E402
import _w2a_s43_helper as sh2a  # noqa: E402
import _w4a_builder as wb  # noqa: E402
import _s9b_dual_lib as s9b  # noqa: E402
import _s42_pool_lib as spl  # noqa: E402
import run_wave5b_audit as w5  # noqa: E402
import step1_h7_s43_abn_filters as h7  # noqa: E402
import step2b_9strat_swap_sim as s2b  # noqa: E402


class Wave5BContext:
    """Holds loaded Wave 5B baseline assets & runs any single-strategy variant in seconds."""

    def __init__(self) -> None:
        self.raw_pit = pa.recompute_causal_sfc_tables()
        self.zdjk_fn = pa.make_strict_zdjk_checker(pa.load_zdjk_records())
        self.comp = wb.load_w4a_bundle()
        self.assets = self.comp["assets"]
        self.cal_all = self.raw_pit["cal_all"]
        self.prev_all = {self.cal_all[i]: self.cal_all[i - 1] for i in range(1, len(self.cal_all))}
        enr = pa.enrich_missing_pit_features([
            self.comp["pack"]["d30_9"], self.comp["pack"]["d80_9"],
            pd.DataFrame(self.comp["o34_d"][0]), pd.DataFrame(self.comp["o34_d"][1]),
            pd.DataFrame(self.comp["o45_h"][0]), pd.DataFrame(self.comp["o45_h"][1]),
        ], self.prev_all, self.raw_pit["ice_3d_max"])
        self.comp["pack"]["d30_9"], self.comp["pack"]["d80_9"] = enr[0], enr[1]
        self.comp["o34_d"] = (enr[2].to_dict("records"), enr[3].to_dict("records"))
        self.comp["o45_h"] = (enr[4].to_dict("records"), enr[5].to_dict("records"))

        self.cal_h = [d for d in self.cal_all if "2021-11-16" <= d <= "2024-12-31"]
        self.cal_l = [d for d in self.assets["cal_full"] if "2025-02-13" <= d <= "2026-12-03"]
        self.b_h30, self.pm_h, self.sp_h = w5._build_2124_df(self.comp, wb.cfg_full(s6_u5_abn12_p14=False, s7_u6_5ban_lt22t=False), "030", "2021-11-16")
        self.b_h80, _, _ = w5._build_2124_df(self.comp, wb.cfg_full(s6_u5_abn12_p14=False, s7_u6_5ban_lt22t=False), "080", "2021-11-16")
        self.b_l30, self.pm_l, self.sp_l = wb.build_step_dfs(self.comp, wb.cfg_full(s6_u5_abn12_p14=False), "TrackB_Tier0_SZ", "030")
        self.b_l80, _, _ = wb.build_step_dfs(self.comp, wb.cfg_full(s6_u5_abn12_p14=False), "TrackB_Tier0_SZ", "080")
        self.rk_h = s2b.make_custom_rank_key(self.pm_h, "s4_default", self.sp_h)
        self.rk_l = s2b.make_custom_rank_key(self.pm_l, "s4_default", self.sp_l)
        self.rb_h80 = fe.run_daybyday_forward_mirror(self.assets, self.b_h80, self.rk_h, self.cal_h, self.prev_all, self.raw_pit["hs300_map"], "080", ice_3d_map=self.raw_pit["ice_3d_max"])
        self.rb_l80 = fe.run_daybyday_forward_mirror(self.assets, self.b_l80, self.rk_l, self.cal_l, self.prev_all, self.raw_pit["hs300_map"], "080", zdjk_fn=self.zdjk_fn, apply_u1_zdjk=True, apply_u6_5ban_amt=True, mkt_amt_map=self.raw_pit["mkt_amt_t"], ice_3d_map=self.raw_pit["ice_3d_max"])
        self.ref30 = sh2a.build_ref_lookups(self.comp["pack"]["d30_9"])
        self.ref80 = sh2a.build_ref_lookups(self.comp["pack"]["d80_9"])
        self.abn_cache: dict = {}

    def eval_override(self, tag: str, sid: str, o30: pd.DataFrame, o80: pd.DataFrame) -> dict[str, Any]:
        """Swap sid in M2 & M3 pools and return compact M2/M3/26OOS/stripCasc comparison row."""
        if not o30.empty:
            o30 = o30[~h7.build_filter_mask(o30, wb.W1_RULES, True)].copy()
        if not o80.empty:
            o80 = o80[~h7.build_filter_mask(o80, wb.W1_RULES, True)].copy()
        o30_h = o30[o30["buy_date"] < "2025-01-01"] if not o30.empty else o30
        o80_h = o80[o80["buy_date"] < "2025-01-01"] if not o80.empty else o80
        vh30 = pd.concat([self.b_h30[self.b_h30["sid"] != sid], o30_h], ignore_index=True)
        vh80 = pd.concat([self.b_h80[self.b_h80["sid"] != sid], o80_h], ignore_index=True)
        vl30 = pd.concat([self.b_l30[self.b_l30["sid"] != sid], o30], ignore_index=True)
        vl80 = pd.concat([self.b_l80[self.b_l80["sid"] != sid], o80], ignore_index=True)

        r2 = self._eval_epoch(False, self.cal_h, "2021-11-16", "2024-12-31", self.b_h80, self.rb_h80, vh30, vh80, self.pm_h, self.sp_h, self.rk_h)
        r3 = self._eval_epoch(True, self.cal_l, "2025-02-13", "2026-12-03", self.b_l80, self.rb_l80, vl30, vl80, self.pm_l, self.sp_l, self.rk_l)
        return {
            "tag": tag, "sid": sid,
            "m2_n": r2["n"], "m2_wr%": r2["wr%"], "m2_80x": r2["nav80x"], "m2_mdd%": r2["mdd%"],
            "m2_stCasc_80x": r2["stripCasc_80x"], "m2_stTop1_80x": r2["stripTop1_80x"],
            "m2_drop": r2["drop_n"], "m2_add": r2["add_n"], "m2_dir_add": r2["direct_add_n"], "m2_casc": r2["casc_n"],
            "m2_dir_mult": r2["direct_net_mult"], "m2_diffs": r2["diff_str"],
            "m3_n": r3["n"], "m3_wr%": r3["wr%"], "m3_80x": r3["nav80x"], "m3_mdd%": r3["mdd%"],
            "y25_80x": r3["y25_80x"], "oos26_n": r3["oos26_n"], "oos26_80x": r3["oos26_80x"], "oos26_wr%": r3["oos26_wr%"],
            "oos26_mdd%": r3["oos26_mdd%"], "m3_stCasc_80x": r3["stripCasc_80x"], "m3_stCasc_26x": r3["stripCasc_26x"],
            "m3_stTop1_80x": r3["stripTop1_80x"],
            "m3_drop": r3["drop_n"], "m3_add": r3["add_n"], "m3_dir_add": r3["direct_add_n"], "m3_casc": r3["casc_n"],
            "m3_dir_mult": r3["direct_net_mult"], "m3_diffs": r3["diff_str"],
        }

    def _eval_epoch(self, is_live, cal_use, lo, hi, b80, rb80, v30, v80, pm, sp, rk) -> dict[str, Any]:
        kw = dict(zdjk_fn=self.zdjk_fn, apply_u1_zdjk=is_live, apply_u6_5ban_amt=is_live,
                  mkt_amt_map=self.raw_pit["mkt_amt_t"], ice_3d_map=self.raw_pit["ice_3d_max"])
        rv80 = fe.run_daybyday_forward_mirror(self.assets, v80, rk, cal_use, self.prev_all, self.raw_pit["hs300_map"], "080", **kw)
        met = fe.calc_full_d15_metrics(rv80["dr"], rv80["dr"], rv80["c300"], rv80["tdf"], rv80["cal"], lo, hi)
        met26 = fe.calc_full_d15_metrics(rv80["dr"], rv80["dr"], rv80["c300"], rv80["tdf"], rv80["cal"], "2026-01-01", "2026-12-03") if is_live else {}
        met25 = fe.calc_full_d15_metrics(rv80["dr"], rv80["dr"], rv80["c300"], rv80["tdf"], rv80["cal"], "2025-02-13", "2025-12-31") if is_live else {}
        b_keys = {(r.buy_date, r.sid, r.code6): (r.name, float(r.net_ret)) for r in rb80["tdf"].itertuples(index=False)}
        v_keys = {(r.buy_date, r.sid, r.code6): (r.name, float(r.net_ret)) for r in rv80["tdf"].itertuples(index=False)}
        b_pool = {(str(r.buy_date)[:10], str(r.sid), str(r.code6).zfill(6)) for r in b80[~b80["is_untrig"].fillna(False)].itertuples(index=False)}
        dr = sorted(set(b_keys) - set(v_keys))
        ad = sorted(set(v_keys) - set(b_keys))
        dr_dts = {k[0] for k in dr}
        swaps, unlocks, cascs = [], [], []
        for k in ad:
            if k[0] in dr_dts:
                swaps.append(k)
            elif k[1] == "s_abn12" or (k not in b_pool):
                unlocks.append(k)
            else:
                cascs.append(k)
        dir_ad = swaps + unlocks
        drop_x = float(np.prod([1.0 + b_keys[k][1] for k in dr])) if dr else 1.0
        dir_x = float(np.prod([1.0 + v_keys[k][1] for k in dir_ad])) if dir_ad else 1.0
        lk = w5._strip_luck_forward(self.assets, b80, rb80["tdf"], v30, v80, rv80["tdf"], pm, sp, cal_use, self.prev_all,
                                   self.raw_pit["hs300_map"], self.zdjk_fn, is_live, is_live, self.raw_pit["mkt_amt_t"])
        strip_26x = met26.get("nav_80x", np.nan)
        if cascs and is_live:
            bset = set(cascs)
            m8 = pd.Series(list(zip(v80["buy_date"].astype(str), v80["sid"].astype(str), v80["code6"].astype(str)))).isin(bset).to_numpy(bool)
            rs80 = fe.run_daybyday_forward_mirror(self.assets, v80[~m8], rk, cal_use, self.prev_all, self.raw_pit["hs300_map"], "080", **kw)
            strip_26x = fe.calc_full_d15_metrics(rs80["dr"], rs80["dr"], rs80["c300"], rs80["tdf"], rs80["cal"], "2026-01-01", "2026-12-03")["nav_80x"]
        d_parts = [f"-{k[0][2:]}:{b_keys[k][0]}({b_keys[k][1]*100:+.1f}%)" for k in dr[:5]]
        a_parts = [f"+{k[0][2:]}:{v_keys[k][0]}({v_keys[k][1]*100:+.1f}%)" for k in ad[:5]]
        return {
            "n": met["n"], "wr%": met["wr%"], "nav80x": met["nav_80x"], "mdd%": met["mdd%"],
            "y25_80x": met25.get("nav_80x", np.nan), "oos26_n": met26.get("n", np.nan),
            "oos26_80x": met26.get("nav_80x", np.nan), "oos26_wr%": met26.get("wr%", np.nan), "oos26_mdd%": met26.get("mdd%", np.nan),
            "drop_n": len(dr), "add_n": len(ad), "direct_add_n": len(dir_ad), "casc_n": len(cascs),
            "direct_net_mult": round(dir_x / max(drop_x, 1e-9), 3),
            "stripCasc_80x": lk["stripCascade_80x"], "stripCasc_26x": strip_26x, "stripTop1_80x": lk["stripTop1_80x"],
            "diff_str": " ".join(d_parts + a_parts) + ("..." if len(dr) > 5 or len(ad) > 5 else ""),
        }
