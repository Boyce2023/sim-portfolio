# -*- coding: utf-8 -*-
"""astock_mac.shadow_evaluators — V22 早盘单策略独立打分器 (高标 / 三进四 / 二进三 / 20cm)。"""
from __future__ import annotations

import sys
from typing import Any

import numpy as np
import fast_shadow_4piece_today as sh21

assert "yfinance" not in sys.modules, "D12 violation: yfinance forbidden"


def eval_high_dragon_shadow(
    ch: dict,
    q: dict,
    causal: dict,
    args: Any,
    mock_map: dict,
    dhd_str: str,
    yest_10cm_zt: int,
    v22_diffs: list[dict[str, Any]],
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    # 1. 高标首阴 (V21 m1_causal_cold_drop40_t0 + S4.5/S6.0 preW1 两连亏熔断)
    ch_cb_obj = ch.get("cb_state") if isinstance(ch.get("cb_state"), dict) else {}
    sh_cb_paused = bool(ch.get("cb_paused", ch_cb_obj.get("cb_paused", ch_cb_obj.get("paused", False))))
    sh_cb_streak = int(ch.get("cb_streak", ch_cb_obj.get("cb_streak", ch_cb_obj.get("consec_losses", 0))) or 0)
    sh_cb_reason = str(ch.get("cb_reason") or ch_cb_obj.get("cb_reason") or ch_cb_obj.get("reason") or "")
    s_high_cb_state: dict[str, Any] = {
        "rule": "preW1_2loss_cb",
        "loss_threshold_pct": -5.0,
        "cb_paused": sh_cb_paused,
        "cb_streak": sh_cb_streak,
        "cb_reason": sh_cb_reason,
        "recent_signals": list(ch.get("cb_recent_signals") or ch_cb_obj.get("recent_signals") or []),
    }
    hd_eval, hd_v21 = [], []
    drop_cols_hi = causal["models"]["high_drop_cols"]
    for r in ch.get("candidates", []):
        c6 = r["code"]
        rq = q.get(c6, {})
        is_lv = (not args.premarket or c6 in mock_map) and ((not dhd_str) or rq.get("q_dt", "") > dhd_str)
        op = rq.get("opct", 0.0) if is_lv else -0.99
        op2_pts = (8 if op < 0 else (6 if op <= 0.025 else 0)) if is_lv else 0
        v51_raw = int(r["static_score"]) + op2_pts
        vetos = list(r.get("veto_reasons", []))
        is_yz_hd = bool(is_lv and (rq.get("is_yizi") or (rq.get("open", 0) > 0 and rq.get("open", 0) >= rq.get("zt", 999) - 0.005)))
        if sh_cb_paused and not any("preW1" in str(vt) or "熔断" in str(vt) for vt in vetos):
            vetos.insert(0, f"preW1两连亏熔断暂停({sh_cb_reason})" if sh_cb_reason else "preW1两连亏熔断暂停")
        if not is_lv:
            vetos.append("盘前待09:25")
        else:
            if op > 0.045: vetos.append("超涨")
            if op < -0.065: vetos.append("深水低开")
            if is_yz_hd:
                vetos.append("一字")
        us_drop_v = bool(r.get("us_drop_veto", False))
        early_v = bool(r.get("early_launch_veto", False))
        if us_drop_v and not any("美股" in str(vt) for vt in vetos):
            vetos.append("V23.1美股映射昨夜跌<-3%")
        if early_v and not any("Early_Launch" in str(vt) for vt in vetos):
            vetos.append("V23.1题材启动初期D1至D3规避(Early_Launch_D1_D3)")
        is_veto = bool(r.get("is_vetoed", False)) or us_drop_v or early_v or sh_cb_paused or bool(vetos)
        drop_pts = 0
        if yest_10cm_zt < 40 and drop_cols_hi:
            bd = r.get("breakdown", {})
            for dc in drop_cols_hi:
                if dc == "shigh_af_op2_neg":
                    drop_pts += op2_pts
                elif dc in sh21.HIGH_ATOM_KEY_MAP:
                    k_b = sh21.HIGH_ATOM_KEY_MAP[dc]
                    drop_pts += int((bd.get(k_b) or {}).get("pts", 0))
        sc_v21 = (v51_raw - drop_pts) if not is_veto else -999
        in_sweet = bool(r.get("in_pion_sweet", False))
        # V23.1 M1 sweet-zone bonus: +6 ONLY when not vetoed and base score already >= 88
        sweet_bonus = 6 if ((not is_veto) and (sc_v21 >= 88) and in_sweet) else 0
        sc_s = (sc_v21 + sweet_bonus) if not is_veto else -999
        pass_s = (sc_s >= 88) and (not is_veto) and (not sh_cb_paused)
        if is_lv and sh_cb_paused and ((v51_raw - drop_pts) >= 88):
            v22_diffs.append({"strategy": "high", "code": c6, "name": r.get("name", c6), "type": "preW1熔断拦截高标", "v20_score": int(v51_raw - drop_pts), "shadow_score": -999, "reason": sh_cb_reason or "preW1两连亏熔断暂停"})
        elif is_lv and (not bool(r.get("is_vetoed", False)) or us_drop_v or early_v):
            if (us_drop_v or early_v) and ((v51_raw - drop_pts) >= 88):
                v22_diffs.append({"strategy": "high", "code": c6, "name": r.get("name", c6), "type": "V23.1高标双风控过滤", "v20_score": int(v51_raw - drop_pts), "shadow_score": -999, "reason": "；".join([v for v in vetos if "V23.1" in v])})
            elif sweet_bonus > 0 and sc_v21 < 96 <= sc_s:
                sh3 = r.get("m1_pion_sh_3d")
                sh3_t = f"{sh3*100:.1f}%" if sh3 is not None else "甜区"
                v22_diffs.append({"strategy": "high", "code": c6, "name": r.get("name", c6), "type": "V23.1高标甜区升S", "v20_score": int(sc_v21), "shadow_score": int(sc_s), "reason": f"3日先锋占比{sh3_t}落入(4%,22%],+6升入S档"})
        item_hd = {
            "code": c6,
            "name": r.get("name", rq.get("name", c6)),
            "streak_d0": r.get("streak_d0", 4),
            "static_score": int(r["static_score"]),
            "v51_raw": int(v51_raw),
            "drop_pts": int(drop_pts),
            "v21_score": int(sc_v21),
            "sweet_bonus": int(sweet_bonus),
            "in_pion_sweet": in_sweet,
            "m1_pion_sh_3d": r.get("m1_pion_sh_3d"),
            "lifecycle_stage": r.get("lifecycle_stage", ""),
            "us_overnight_ret": r.get("us_overnight_ret"),
            "a2_us_s4_1d": r.get("a2_us_s4_1d"),
            "us_drop_veto": us_drop_v,
            "early_launch_veto": early_v,
            "cb_paused": sh_cb_paused,
            "dual_mine_ok": bool((not us_drop_v) and (not early_v) and (not sh_cb_paused)),
            "sc_base": int(sc_s),
            "is_vetoed": is_veto,
            "veto_reasons": vetos,
            "is_yizi": is_yz_hd,
            "open_pct": op if is_lv else 0.0,
            "cur_pct": float(rq.get("cpct", 0.0)),
            "is_direct_open": (0.0 <= op <= 0.045) if is_lv else False,
            "passed_base": pass_s,
        }
        hd_eval.append(item_hd)
        if pass_s:
            hd_v21.append(item_hd)
    hd_eval.sort(key=lambda x: (-int(x["passed_base"]), -x["sc_base"], 0 if x["is_direct_open"] else 1, x["code"]))
    hd_v21.sort(key=lambda x: (-x["sc_base"], 0 if x["is_direct_open"] else 1, x["code"]))
    return s_high_cb_state, hd_eval, hd_v21


def eval_3to4_shadow(
    c3: dict,
    cands3: list[dict],
    q: dict,
    args: Any,
    mock_map: dict,
    d3_str: str,
    pos750_map: dict,
    min_34_rd049: float,
    af03_req: bool,
    light_5: str,
    p2_pos750_cut: float,
    score_single_3to4_v40_row: Any,
    v22_diffs: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    V22_PRIORITY_CONFIG = {"p2_pos750_cut": p2_pos750_cut}
    # 2. 三进四 (2026-12-03 永久剥离 m4_4way_bl15 5条四因子黑名单 -> 干净基础分>=90 + RD049 5档灯色 + af03 -> P2 pos750 < 0.50 挽救)
    env3 = c3.get("env", {})
    def _is3b(ri, rqi):
        ilv = (not args.premarket or ri["code"] in mock_map) and ((not d3_str) or rqi.get("q_dt", "") > d3_str)
        opx = float(rqi.get("open", 0.0) or 0.0)
        zpx = float(rqi.get("zt") or (np.floor(ri["px_d3"] * 1.10 * 100.0 + 0.5) / 100.0))
        return bool(ilv and opx > 0 and float(rqi.get("opct", -1.0)) < 0.098 and opx < zpx - 0.005 and (not rqi.get("is_yizi", False)))

    buy3 = [r["code"] for r in cands3 if _is3b(r, q.get(r["code"], {}))]
    top1_3 = max(buy3, key=lambda ck: q.get(ck, {}).get("opct", -1.0)) if buy3 else ""

    t34_eval, t34_v21, t34_v22 = [], [], []
    for idx, r in enumerate(cands3):
        c6 = r["code"]
        rq = q.get(c6, {})
        ilv = (not args.premarket or c6 in mock_map) and ((not d3_str) or rq.get("q_dt", "") > d3_str)
        fb_ops = [q.get(fc, {}) for fc in r.get("plate_fb_codes", []) if fc in q and ((not d3_str) or q.get(fc, {}).get("q_dt", "") > d3_str)]
        zt_ops = [q.get(zc, {}).get("opct", 0.0) for zc in r.get("plate_zt_codes", []) if zc in q and ((not d3_str) or q.get(zc, {}).get("q_dt", "") > d3_str)]
        row = dict(r, **env3)
        row["open_pct"] = rq.get("opct", 0.0) if ilv else 0.0
        row["buyable_open"] = _is3b(r, rq)
        row["is_top1_3b_open"] = (c6 == top1_3) if ilv else False
        row["plate_fb_ho_cnt"] = sum(1 for x in fb_ops if x.get("opct", 0) >= 0.03 and not x.get("is_yizi"))
        row["plate_fb_yz_cnt"] = sum(1 for x in fb_ops if x.get("is_yizi"))
        row["plate_peers_open_avg"] = float(np.mean(zt_ops)) if zt_ops else 0.0

        res = score_single_3to4_v40_row(row)
        sc_v = int(res["score"]) if (ilv and res["passed_skeleton"]) else -999
        bl_hit = False  # m4_4way_bl15 permanently stripped on 2026-12-03
        pass_v20 = (sc_v >= 90) and res["passed_skeleton"] and ilv
        pass_v21 = pass_v20

        s34_af03 = float((res.get("components") or {}).get("T04", 0))
        pos750 = float(pos750_map.get(c6, float("nan")))
        pass_rd49 = pass_v21 and (sc_v >= min_34_rd049) and ((not af03_req) or (s34_af03 == 4.0))
        p2_rescued = bool(pass_v21 and (not pass_rd49) and np.isfinite(pos750) and (pos750 < V22_PRIORITY_CONFIG["p2_pos750_cut"]))
        pass_v22 = pass_rd49 or p2_rescued

        trig_px = max(round(r["px_d3"] * 1.065, 2), round(rq.get("open", r["px_d3"] * 1.065), 2)) if ilv else round(r["px_d3"] * 1.065, 2)
        b_str = res.get("breakdown_str", "") if ilv else ("盘后待明日竞价 | " + res.get("breakdown_str", ""))
        item_base = {
            "code": c6,
            "name": r.get("name", rq.get("name", c6)),
            "plate": r.get("plate", ""),
            "px_d3": float(r["px_d3"]),
            "trig_px": trig_px,
            "sc_base": sc_v,
            "tier": res.get("tier", ""),
            "passed_skeleton": bool(res["passed_skeleton"] and ilv),
            "breakdown_str": b_str,
            "pos20_d0": float(r.get("pos20_d0", 0.50)),
            "xq_cnt_2d": int(r.get("xq_cnt_2d", 0)),
            "open_pct": row["open_pct"],
            "cur_pct": float(rq.get("cpct", 0.0)),
            "is_yizi": bool(rq.get("is_yizi", False)) if ilv else False,
            "pos750": pos750,
            "af03": s34_af03,
            "bl_m4": False,
            "bl_m4_cnt": 0,
            "m4_stripped": True,
            "pass_rd49": pass_rd49,
            "p2_rescued": p2_rescued,
            "passed_v21": pass_v21,
            "passed_v22": pass_v22,
            "passed_base": pass_v22,
        }
        t34_eval.append(item_base)
        if pass_v21:
            t34_v21.append({**item_base, "passed_base": True})
        if pass_v22:
            t34_v22.append({**item_base, "passed_base": True})

        if pass_v21 and not pass_v22:
            v22_diffs.append({"strategy": "3to4", "code": c6, "name": r.get("name", c6), "type": "RD049灯色拦截", "v20_score": sc_v, "shadow_score": "灯色降仓拦截", "reason": f"RD049({light_5})需>={int(min_34_rd049)}且af03=4,且pos750={pos750:.2f}>=0.50"})
        elif p2_rescued:
            v22_diffs.append({"strategy": "3to4", "code": c6, "name": r.get("name", c6), "type": "P2低位挽救", "v20_score": sc_v, "shadow_score": sc_v, "reason": f"RD049({light_5})险些误杀但pos750={pos750:.2f}<0.50低位豁免放行"})
        elif args.premarket and res["passed_skeleton"] and (not bl_hit):
            p_txt = f"{pos750:.2f}" if np.isfinite(pos750) else "缺失"
            v22_diffs.append({"strategy": "3to4", "code": c6, "name": r.get("name", c6), "type": "盘前位置预检", "v20_score": "待09:25", "shadow_score": f"pos750={p_txt}", "reason": f"RD049={light_5}(门槛{int(min_34_rd049)}),低位豁免{'已激活(<0.50)' if (np.isfinite(pos750) and pos750 < 0.50) else '未触发(>=0.50)'}"})

    t34_eval.sort(key=lambda x: (-int(x["passed_v22"]), -int(x["passed_v21"]), -x["sc_base"], 0 if x["open_pct"] >= 0.065 else 1, x["code"]))
    t34_v21.sort(key=lambda x: (-x["sc_base"], 0 if x["open_pct"] >= 0.065 else 1, x["code"]))
    t34_v22.sort(key=lambda x: (-x["sc_base"], 0 if x["open_pct"] >= 0.065 else 1, x["code"]))
    return t34_eval, t34_v21, t34_v22


def eval_2to3_shadow(
    c23: dict,
    q: dict,
    causal: dict,
    mkt_f: dict,
    stocks_f: dict,
    args: Any,
    mock_map: dict,
    d23_str: str,
    yest_10cm_zt: int,
    sig_date: str,
    evaluate_2to3_candidate: Any,
    v22_diffs: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], dict[str, Any] | None]:
    # 5. 二进三 (V21 m2_pair_cold45_d15)
    c23_list = c23.get("candidates", [])
    c23_card = causal["models"]["2to3"]
    feat_rows_23 = sh21.attach_dyn_pairs_by_name(
        [sh21.enrich_live_and_ix_features(mkt_f, stocks_f.get(r["code"], {}), None, None) for r in c23_list], c23_card
    )
    deltas_23 = sh21.score_card_by_name(feat_rows_23, c23_card) if (yest_10cm_zt < 45 and c23_list) else np.zeros(len(c23_list), dtype=np.int32)
    e23_eval, p23_v21 = [], []
    for idx, r in enumerate(c23_list):
        c6 = r["code"]
        rq = q.get(c6, {})
        ilv = (not args.premarket or c6 in mock_map) and ((not d23_str) or rq.get("q_dt", "") > d23_str)
        pre_c = float(r.get("prev_close", 0.0)) or rq.get("pre", 0.0)
        opn = rq.get("open", 0.0) if ilv else 0.0
        op = rq.get("opct", 0.0) if (ilv and opn > 0) else 0.0
        zt_23 = float(np.floor(pre_c * 1.10 * 100.0 + 0.5) / 100.0) if pre_c > 0 else 999.0
        is_yz = bool(ilv and (rq.get("is_yizi", False) or opn >= zt_23 - 0.005 or (rq.get("b1", 0.0) > 0 and rq.get("s1", 0.0) == 0 and op >= 0.098)))
        buyable = bool(ilv and opn > 0 and not is_yz)
        ev = evaluate_2to3_candidate(r, op, buyable)
        d_23 = int(deltas_23[idx])
        sc_base_23 = int(ev["score"])
        sc_s = sc_base_23 + d_23
        other_vetos = [vt for vt in ev.get("veto_reasons", []) if "总分" not in str(vt) and "未过" not in str(vt)]
        if not ilv and "盘后待明日09:25竞价" not in other_vetos:
            other_vetos = ["盘后待明日09:25竞价"] + other_vetos
        if ilv and buyable and (not other_vetos) and sc_s < 90:
            other_vetos.append(f"总分{sc_s}<90")
        pass_23 = bool(ilv and buyable and (len([vt for vt in ev.get("veto_reasons", []) if "总分" not in str(vt) and "未过" not in str(vt)]) == 0) and sc_s >= 90)
        it_23 = {
            **r,
            **ev,
            "name": r.get("name") or rq.get("name", c6),
            "open_px": opn,
            "open_pct": op,
            "cur_pct": float(rq.get("cpct", 0.0)),
            "is_yizi": is_yz,
            "base_score": sc_base_23,
            "delta_23": d_23,
            "score": sc_s,
            "passed_std90": pass_23,
            "passed_strict96": bool(pass_23 and sc_s >= 96),
            "veto_reasons": other_vetos,
        }
        e23_eval.append(it_23)
        if pass_23:
            p23_v21.append(it_23)
    e23_eval.sort(key=lambda x: (-int(x["passed_std90"]), -x["score"], x["open_pct"], x["plate_sz"], x["code"]))
    p23_v21.sort(key=lambda x: (-x["score"], x["open_pct"], x["plate_sz"], x["code"]))
    # S5.0/S6.0 二进三 Rank #1 三档量能扣分 (G1_ANC / G1_REF3) + 严格 NO_PROMOTE (异常 fail-closed)
    s5_2to3_rank1_res: dict[str, Any] | None = None
    if p23_v21:
        r1_23 = p23_v21[0]
        r1_c6 = str(r1_23["code"]).zfill(6)
        r1_sc = float(r1_23["score"])
        try:
            import s5_regime_engine as s5_eng
            kpl_map_23 = {
                str(x.get("code") or "").zfill(6): str(x.get("plate") or "")
                for x in c23_list if x.get("code") and x.get("plate")
            }
            s5_2to3_rank1_res = s5_eng.apply_s5_2to3_rank1(
                r1_c6, r1_sc, sig_date, pass_thr=90.0, enable_ref3=True,
                kpl_plates_by_code=kpl_map_23 or None,
            )
            r1_23["s5_rank1"] = s5_2to3_rank1_res
            r1_23["s5_score"] = float(s5_2to3_rank1_res["s5_score"])
            r1_23["s5_delta_anc"] = float(s5_2to3_rank1_res["delta_anc"])
            r1_23["s5_delta_ref3"] = float(s5_2to3_rank1_res["delta_ref3"])
            if s5_2to3_rank1_res["s5_passed"]:
                new_sc = round(float(s5_2to3_rank1_res["s5_score"]), 2)
                r1_23["score"] = int(round(new_sc)) if abs(new_sc - round(new_sc)) < 1e-6 else new_sc
                r1_23["passed_strict96"] = bool(r1_23["score"] >= 96)
                if float(s5_2to3_rank1_res["delta_anc"]) < 0 or float(s5_2to3_rank1_res["delta_ref3"]) < 0:
                    v22_diffs.append({
                        "strategy": "2to3", "code": r1_c6, "name": r1_23.get("name", r1_c6),
                        "type": "S5.0_2to3扣分仍过线",
                        "v20_score": r1_sc, "shadow_score": r1_23["score"],
                        "reason": str(s5_2to3_rank1_res.get("reason") or ""),
                    })
            else:
                veto_msg = f"S5.0_NO_PROMOTE拦截({s5_2to3_rank1_res.get('reason') or 's5_passed=False'})"
                for it in e23_eval:
                    if it.get("passed_std90"):
                        it["passed_std90"] = False
                        it["passed_strict96"] = False
                        if str(it.get("code") or "").zfill(6) == r1_c6:
                            it["s5_rank1"] = s5_2to3_rank1_res
                            it["s5_score"] = float(s5_2to3_rank1_res["s5_score"])
                            it["score"] = float(s5_2to3_rank1_res["s5_score"])
                            it["veto_reasons"] = list(it.get("veto_reasons") or []) + [veto_msg]
                        else:
                            it["veto_reasons"] = list(it.get("veto_reasons") or []) + [f"S5.0_NO_PROMOTE连带置空(Rank1 {r1_c6}未过,严禁Rank2顶位)"]
                v22_diffs.append({
                    "strategy": "2to3", "code": r1_c6, "name": r1_23.get("name", r1_c6),
                    "type": "S5.0_2to3_NO_PROMOTE拦截",
                    "v20_score": r1_sc, "shadow_score": float(s5_2to3_rank1_res["s5_score"]),
                    "reason": str(s5_2to3_rank1_res.get("reason") or ""),
                })
                p23_v21 = []
        except Exception as exc_s5:
            err_msg = f"S5.0_2to3异常fail_closed({type(exc_s5).__name__}: {exc_s5})"
            s5_2to3_rank1_res = {"sid": "s_2to3", "code6": r1_c6, "sig_date": sig_date, "s5_passed": False, "error": err_msg}
            print(f"[ERR_S5_2TO3_FAIL_CLOSED] {err_msg}", file=sys.stderr)
            for it in e23_eval:
                if it.get("passed_std90"):
                    it["passed_std90"] = False
                    it["passed_strict96"] = False
                    it["veto_reasons"] = list(it.get("veto_reasons") or []) + [err_msg]
            v22_diffs.append({
                "strategy": "2to3", "code": r1_c6, "name": r1_23.get("name", r1_c6),
                "type": "S5.0_2to3异常fail_closed",
                "v20_score": r1_sc, "shadow_score": -999,
                "reason": err_msg,
            })
            p23_v21 = []
        e23_eval.sort(key=lambda x: (-int(x["passed_std90"]), -x["score"], x["open_pct"], x["plate_sz"], x["code"]))
    p23_96 = [x for x in p23_v21 if x["score"] >= 96]
    return e23_eval, p23_v21, p23_96, s5_2to3_rank1_res


def eval_20cm_shadow(
    c20: dict,
    q: dict,
    all20_q_map: dict,
    causal: dict,
    mkt_f: dict,
    stocks_f: dict,
    args: Any,
    mock_map: dict,
    d20_str: str,
    yest_10cm_zt: int,
    evaluate_20cm_candidates: Any,
    v22_diffs: list[dict[str, Any]],
) -> tuple[dict, list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    # 6. 20cm (V23.1_Filter_PureSort: gate=(stack_c50_avg + S_20cm_Theme)>=80, multi-stock sort=pure stack_c50_avg)
    c20_eval, meta20 = evaluate_20cm_candidates(c20, q, all20_q_map=all20_q_map, mock_map=mock_map, scan_f08_on_q=(not args.premarket or bool(mock_map)), peer_q_map=q)
    m20_cards = causal["models"]["20cm"]
    c20_v22_eval, p20_v21, p20_obs = [], [], []
    for r20 in c20_eval:
        c6 = r20["code"]
        is_lv20 = bool(r20["is_live"])
        op_v = float(r20["open_pct"]) if is_lv20 else None
        auc_yz = None
        if is_lv20:
            peers10 = stocks_f.get(c6, {}).get("_peers_10_on_sig", [])
            auc_yz = 1.0 if any(((not d20_str) or q.get(pc, {}).get("q_dt", "") > d20_str) and float(q.get(pc, {}).get("opct", 0.0)) >= 0.095 for pc in peers10) else 0.0
        fdict = sh21.enrich_live_and_ix_features(mkt_f, stocks_f.get(c6, {}), op_v, auc_yz)
        d_cb = int(sh21.score_card_by_name([fdict], m20_cards["card_cb"])[0])
        d_mn = int(sh21.score_card_by_name([fdict], m20_cards["card_mn"])[0])
        d_3w = int(sh21.score_card_by_name(sh21.eval_3way_rules_by_name([fdict], m20_cards["rules_3w"]), m20_cards["card_3w"])[0])
        delta20 = int(np.round((d_cb + d_mn + d_3w) / 3.0))
        f06_pts = int((r20.get("static_factors") or {}).get("F06_inst", 0))
        cold_sub = f06_pts if (yest_10cm_zt < 50 and f06_pts > 0) else 0
        sc_base = int(r20["score"]) - cold_sub + delta20
        s20_delta = int(r20.get("s20_theme_delta", 0) or 0)
        sc_thm_gate = int(sc_base + s20_delta)
        pass_20 = bool(r20["gates_ok"] and sc_thm_gate >= 80)
        obs_20 = bool(r20["gates_ok"] and 76 <= sc_thm_gate < 80)
        vetos_20 = list(r20["veto_reasons"])
        if r20["gates_ok"] and (not pass_20) and sc_base >= 80:
            vetos_20.append(f"V23.1题材门槛未过({sc_base}{s20_delta:+d}={sc_thm_gate}<80)")
        if r20["gates_ok"] and ((sc_base >= 80) != pass_20):
            rs_txt = "，".join(r20.get("s20_theme_reasons") or []) or f"题材{s20_delta:+d}"
            v22_diffs.append({
                "strategy": "20cm", "code": c6, "name": r20.get("name", c6),
                "type": "V23.1题材拦截20cm" if not pass_20 else "V23.1题材升格20cm",
                "v20_score": int(sc_base), "shadow_score": int(sc_thm_gate),
                "reason": f"纯base={sc_base}{s20_delta:+d}={sc_thm_gate} ({rs_txt})",
            })
        if not r20["gates_ok"]:
            tier_v22 = r20["tier_label"]
        elif pass_20:
            tier_v22 = f"★S档(含题材{sc_thm_gate}>=80入二梯队09:25直买)"
        elif obs_20:
            tier_v22 = f"👀观察档(含题材{sc_thm_gate}仅观察不入单仓)"
        else:
            tier_v22 = f"⛔未过线(含题材{sc_thm_gate}<76)"
        it_20 = {
            **r20,
            "raw_v11_score": int(r20["score"]),
            "base_score": int(sc_base),
            "cold_sub": int(cold_sub),
            "delta20": int(delta20),
            "s20_premarket_pts": int(r20.get("s20_premarket_pts", 0) or 0),
            "s20_m4_crash": int(r20.get("s20_m4_crash", 0) or 0),
            "s20_theme_delta": int(s20_delta),
            "s20_theme_reasons": list(r20.get("s20_theme_reasons") or []),
            "s20_peer_open_avg": r20.get("s20_peer_open_avg"),
            "score_thm_gate": int(sc_thm_gate),
            "score": int(sc_base),
            "veto_reasons": vetos_20,
            "passed_v22": pass_20,
            "obs_v22": obs_20,
            "tier_label": tier_v22,
        }
        c20_v22_eval.append(it_20)
        if pass_20:
            p20_v21.append(it_20)
        elif obs_20:
            p20_obs.append(it_20)
    # V231_Filter_PureSort: multi-stock ranking preserves pure sc_base descending
    c20_v22_eval.sort(key=lambda x: (-int(x["passed_v22"]), -int(x["obs_v22"]), -x["score"], x["code"]))
    p20_v21.sort(key=lambda x: (-x["score"], x["code"]))
    p20_obs.sort(key=lambda x: (-x["score"], x["code"]))
    return meta20, c20_v22_eval, p20_v21, p20_obs
