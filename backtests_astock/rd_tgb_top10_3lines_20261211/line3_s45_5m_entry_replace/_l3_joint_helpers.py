#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_l3_joint_helpers.py — Joint forward-mirror hooks, candidate rewriting & 120bps metrics."""
from __future__ import annotations

import json
import sys
from typing import Any, Callable

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

from _l3_common import SCALE_80_TO_120  # noqa: E402
from _l3_entry_rules import eval_all_rules_for_bar  # noqa: E402


def calc_120_d15(r_res: dict[str, Any], lo: str, hi: str) -> dict[str, float]:
    """Compute exact 120bps NAV, MDD% and geo excess vs HS300 from 80bps run result."""
    cal = [str(d)[:10] for d in r_res["cal"]]
    d2i = {d: i for i, d in enumerate(cal)}
    dm = 1.0 + np.array(r_res["dr"], dtype=np.float64)
    c3 = np.array(r_res["c300"], dtype=np.float64)
    tdf = r_res["tdf"]
    if not tdf.empty:
        for ed in tdf["exit_date"].astype(str).str[:10]:
            idx = d2i.get(ed)
            if idx is not None:
                dm[idx] *= SCALE_80_TO_120
    idx_s = [i for i, d in enumerate(cal) if lo <= d <= hi]
    if not idx_s:
        return {"nav_120x": 1.0, "mdd120%": 0.0, "ex300_120x": 1.0}
    sub_dm = dm[idx_s]
    nav = np.cumprod(sub_dm)
    peak = np.maximum.accumulate(np.concatenate(([1.0], nav)))[1:]
    mdd = float(np.min(nav / peak - 1.0) * 100.0)
    b300 = float(np.prod(1.0 + c3[idx_s]))
    return {
        "nav_120x": round(float(nav[-1]), 2),
        "mdd120%": round(mdd, 2),
        "ex300_120x": round(float(nav[-1]) / max(1e-9, b300), 2),
    }


def make_line3_rank_key(
    jwc: Any, pm: dict[str, float], sp: dict[str, float], keep_orig_phase: bool = False,
) -> Callable[[dict[str, Any], str, Any], tuple]:
    base_rk = jwc.make_joint_rank_key(pm, sp, "arch_a")
    if not keep_orig_phase:
        return base_rk

    def _rk(r: dict[str, Any], dt: str = "", m: Any = None) -> tuple:
        r_tmp = dict(r)
        if "_orig_bh" in r_tmp:
            r_tmp["buy_hhmm"] = int(r_tmp["_orig_bh"])
        k = base_rk(r_tmp, dt, m)
        return (k[0], k[1], k[2], k[3], k[4], int(r["buy_hhmm"]), k[6])

    return _rk


def _compute_fg_sub_map(
    row: Any, rule: str, bars: dict, dmap: dict,
) -> dict[str, tuple[float | None, float]]:
    if rule == "R0_BASE":
        return {}
    bd = str(row.buy_date)[:10]
    legs = json.loads(row.legs_json) if isinstance(row.legs_json, str) else row.legs_json
    out: dict[str, tuple[float | None, float]] = {}
    for lg in legs:
        c6 = str(lg["code6"]).zfill(6)
        arr, dm = bars.get((c6, bd)), dmap.get((c6, bd))
        if arr is None or dm is None:
            out[c6] = (None, 0.0)
            continue
        res_r = eval_all_rules_for_bar(arr, float(dm[4]), float(dm[0]), True).get(rule, {})
        out[c6] = (float(res_r["buy_px"]) if res_r.get("status") == "FILL" else None, float(dm[0]))
    return out


def install_line3_hooks(fe_mod: Any, px20: dict) -> Callable[[], None]:
    orig_yield = fe_mod.yse._recompute_20cm_yield_0925
    orig_jp = fe_mod.yse.sim._recompute_jiushi_preempt
    orig_tf = fe_mod.yse._recompute_jiushi_tf_preempt

    def _yield_hook(dc, cur_hold, yield_dt, fee_rt, preempt_bps, d2i_cal):
        n_ret, n_segs = orig_yield(dc, cur_hold, yield_dt, fee_rt, preempt_bps, d2i_cal)
        ratio = float(cur_hold.get("_entry_ratio", 1.0))
        if abs(ratio - 1.0) > 1e-12 and n_segs:
            n_ret = (1.0 + float(n_ret)) * ratio - 1.0
            n_segs = [(n_segs[0][0], float(n_segs[0][1] * ratio))] + list(n_segs[1:])
        return float(n_ret), n_segs

    def _jp_hook(px, rec, preempt_dt, preempt_hhmm, fee_rt, preempt_extra_bps, cal_target, require_open_sellable=True):
        smap = rec.get("_fg_sub_map")
        if not smap:
            return orig_jp(px, rec, preempt_dt, preempt_hhmm, fee_rt, preempt_extra_bps, cal_target, require_open_sellable)
        legs = json.loads(rec["legs_json"])
        bd_r = str(rec["buy_date"])[:10]
        if preempt_dt not in px["d2i"] or bd_r not in px["d2i"]:
            return False, 0.0, []
        cal_sub = [d for d in px["cal"] if bd_r <= d <= max(preempt_dt, max(lg["exit_date"] for lg in legs))]
        if preempt_dt not in cal_sub or bd_r not in cal_sub:
            return False, 0.0, []
        is_0925 = preempt_hhmm <= 925
        for lg in legs:
            c6_l = str(lg["code6"]).zfill(6)
            if smap.get(c6_l, (None, 0.0))[0] is None:
                continue
            is_op = (lg["exit_date"] > preempt_dt) or (lg["exit_date"] == preempt_dt and int(lg["exit_hhmm"]) > preempt_hhmm)
            if require_open_sellable and is_op:
                ok_s = bool(px["sell_open"][px["d2i"][preempt_dt], px["c2j"][c6_l]]) if c6_l in px["c2j"] else bool((px20.get(c6_l, {}).get(preempt_dt) or (0, 0, False))[2])
                if not ok_s:
                    return False, 0.0, []
        fr_m, k_n, d2i_cal = 1.0 - preempt_extra_bps / 10000.0, len(legs), {d: i for i, d in enumerate(cal_target)}
        leg_curves, max_ed_s = [], preempt_dt
        for lg in legs:
            c6_l = str(lg["code6"]).zfill(6)
            npx, opx = smap.get(c6_l, (None, 0.0))
            if npx is None or opx <= 0:
                leg_curves.append((bd_r, {bd_r: 1.0 / k_n}, 1.0 / k_n))
                continue
            is_op = (lg["exit_date"] > preempt_dt) or (lg["exit_date"] == preempt_dt and int(lg["exit_hhmm"]) > preempt_hhmm)
            ex_d_l = preempt_dt if is_op else lg["exit_date"]
            max_ed_s = max(max_ed_s, ex_d_l)
            def _bar(ds: str, _c: str = c6_l) -> tuple[float, float]:
                if _c in px["c2j"]:
                    ti, ji = px["d2i"][ds], px["c2j"][_c]
                    return float(px["ao"][ti, ji]), float(px["ac_ff"][ti, ji])
                b = px20.get(_c, {}).get(ds)
                return (b[0], b[1]) if b is not None else (np.nan, np.nan)
            b_px = _bar(bd_r)[0] * (npx / opx)
            v_cur, prev_p, curve = 1.0 / k_n, b_px, {}
            for ds in cal_sub:
                if ds > ex_d_l:
                    break
                ao_t, ac_t = _bar(ds)
                if ds < ex_d_l:
                    cp = ac_t if (np.isfinite(ac_t) and ac_t > 0) else prev_p
                    v_cur *= (cp / prev_p)
                    prev_p = cp
                else:
                    clp = ac_t if (np.isfinite(ac_t) and ac_t > 0) else ao_t
                    ep = ((ao_t if is_0925 else min(ao_t, clp)) * fr_m) if is_op else ac_t
                    v_cur *= (ep / prev_p) * (1.0 - fee_rt)
                curve[ds] = v_cur
            leg_curves.append((ex_d_l, curve, v_cur))
        p_prev, segs = 1.0, []
        for ds in cal_sub:
            if ds > max_ed_s:
                break
            p_cur = sum((cv[ds] if ds <= ed_l else vend) for ed_l, cv, vend in leg_curves)
            if ds in d2i_cal:
                segs.append((d2i_cal[ds], float(p_cur / p_prev)))
            p_prev = p_cur
        return True, float(p_prev - 1.0), segs

    def _tf_hook(cur_hold, dt, eh_ex, tf_data, fee_rt, preempt_extra_bps, d2i_cal):
        smap = cur_hold.get("_fg_sub_map")
        if not smap or "leg_details" not in cur_hold:
            return orig_tf(cur_hold, dt, eh_ex, tf_data, fee_rt, preempt_extra_bps, d2i_cal)
        daily_by_code, b_any = tf_data["daily_by_code"], tf_data["b5m"]
        fr_m, leg_rets = 1.0 - preempt_extra_bps / 10000.0, []
        for lg in cur_hold["leg_details"]:
            c6_l = str(lg["code6"]).zfill(6)
            npx, opx = smap.get(c6_l, (None, 0.0))
            if npx is None or opx <= 0:
                leg_rets.append(0.0)
                continue
            dc_l = daily_by_code[c6_l]
            k_ex = dc_l["d2i"][dt]
            px_ex = float(dc_l["open_raw"][k_ex])
            if eh_ex > 925 and (c6_l, dt) in b_any:
                mb = b_any[(c6_l, dt)][b_any[(c6_l, dt)][:, 0] >= eh_ex]
                if len(mb):
                    px_ex = float(mb[0, 1])
            p_in = float(lg["p_in"]) * (npx / opx)
            leg_rets.append((px_ex * float(dc_l["adjf"][k_ex]) * fr_m / p_in) * (1.0 - fee_rt) - 1.0)
        new_ret = float(np.mean(leg_rets))
        pairs_old = json.loads(cur_hold["mtm_pairs_json"])
        kept_p = [(d2i_cal[str(dp)[:10]], float(mp)) for dp, mp in pairs_old if str(dp)[:10] < dt and str(dp)[:10] in d2i_cal]
        m_sf = float(np.prod([mp for _, mp in kept_p])) if kept_p else 1.0
        if dt in d2i_cal:
            kept_p.append((d2i_cal[dt], float((1.0 + new_ret) / m_sf)))
        return True, new_ret, kept_p

    fe_mod.yse._recompute_20cm_yield_0925 = _yield_hook
    fe_mod.yse.sim._recompute_jiushi_preempt = _jp_hook
    fe_mod.yse._recompute_jiushi_tf_preempt = _tf_hook

    def _restore() -> None:
        fe_mod.yse._recompute_20cm_yield_0925 = orig_yield
        fe_mod.yse.sim._recompute_jiushi_preempt = orig_jp
        fe_mod.yse._recompute_jiushi_tf_preempt = orig_tf

    return _restore


def _miss_block_hhmm(rule: str) -> int:
    if rule == "R1a_Delay_0935":
        return 935
    if rule == "R1b_Delay_0945":
        return 945
    if rule in ("R1c_Delay_1030", "R2d_Dip2_Fallback1030", "R2d_Dip2_Fallback1030_Conf"):
        return 1035
    if rule in ("R3a_Confirm_RedVWAP", "R4a_Brk_Op15_Conf", "R4a_Brk_Op15_Lim", "R4b_Brk_Pre65_Conf"):
        return 1130
    if rule in ("R3b_Confirm_1040", "R3b_Uncond_1040"):
        return 1045
    return 1500



def build_variant_dfs(
    b_ep: pd.DataFrame,
    rules_by_sid: dict[str, str],
    rule_cache: dict[tuple[str, bool], tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]],
    bars: dict,
    dmap: dict,
    miss_mode: str = "BlockDay",  # "BlockDay" | "DropMissed"
    allow_untrig_activate: bool = True,
) -> pd.DataFrame:
    """Rewrite epoch candidate DataFrame (b2 or b3) with per-leg 5m entry replacements."""
    fill_lookup: dict[tuple[str, bool], dict[tuple[str, str, str], dict[str, Any]]] = {}
    for rl in set(rules_by_sid.values()):
        if rl == "R0_BASE":
            continue
        for inc in (False, True):
            df_f = rule_cache[(rl, inc)][0]
            fmap: dict[tuple[str, str, str], dict[str, Any]] = {}
            if not df_f.empty:
                for rec in df_f.to_dict("records"):
                    fmap[(str(rec["buy_date"])[:10], str(rec["code6"]), str(rec["sid"]))] = rec
            fill_lookup[(rl, inc)] = fmap

    out_rows: list[dict[str, Any]] = []
    for r in b_ep.to_dict("records"):
        sid = str(r["sid"])
        rule = rules_by_sid.get(sid, "R0_BASE")
        r_new = dict(r)
        r_new["_orig_bh"] = int(r["buy_hhmm"])
        r_new["_entry_ratio"] = 1.0
        r_new["_fg_sub_map"] = {}
        if rule == "R0_BASE":
            out_rows.append(r_new)
            continue

        is_ut = bool(r.get("is_untrig", False))
        if is_ut and not allow_untrig_activate:
            out_rows.append(r_new)
            continue

        bd, c6 = str(r["buy_date"])[:10], str(r["code6"])
        frec = fill_lookup[(rule, True if is_ut else False)].get((bd, c6, sid))
        if frec is not None:
            r_new["buy_hhmm"] = int(frec["buy_hhmm"])
            r_new["exit_date"] = str(frec["exit_date"])[:10]
            r_new["exit_hhmm"] = int(frec["exit_hhmm"])
            r_new["net_ret"] = float(frec["net_ret_080"])
            r_new["mtm_pairs_json"] = json.dumps(frec["mtm_080"])
            r_new["is_untrig"] = False
            if sid == "s_fangong":
                r_new["_fg_sub_map"] = _compute_fg_sub_map(pd.Series(r), rule, bars, dmap)
            elif not is_ut and pd.notna(frec.get("orig_entry_px")) and float(frec["buy_px"]) > 0:
                r_new["_entry_ratio"] = float(frec["orig_entry_px"]) / float(frec["buy_px"])
            out_rows.append(r_new)
        else:
            if miss_mode == "DropMissed":
                continue
            r_new["is_untrig"] = True
            r_new["net_ret"] = 0.0
            r_new["mtm_pairs_json"] = "[]"
            r_new["exit_date"] = bd
            r_new["exit_hhmm"] = _miss_block_hhmm(rule)
            if rule == "R1a_Delay_0935":
                r_new["buy_hhmm"] = 935
            elif rule == "R1b_Delay_0945":
                r_new["buy_hhmm"] = 945
            elif rule == "R1c_Delay_1030":
                r_new["buy_hhmm"] = 1035
            out_rows.append(r_new)

    return pd.DataFrame(out_rows) if out_rows else b_ep.iloc[0:0].copy()
