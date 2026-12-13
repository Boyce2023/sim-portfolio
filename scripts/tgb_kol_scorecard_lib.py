#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""tgb_kol_scorecard_lib.py — 3-track independent confidence tiering & SSOT JSON builder for Taoguba KOLs."""
from __future__ import annotations

import datetime as dt
import json
import os
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

SCORECARD_SCHEMA = "tgb_kol_confidence_scorecard_v1"
GRADE_LABELS = {"A": "高置信", "B": "中置信", "C": "小样本观察", "D": "禁用反指"}
TIER_ORDER = ["A", "B", "C", "D"]


def _f(v: Any, nd: int = 2) -> float | None:
    if v is None or (isinstance(v, (float, np.floating)) and np.isnan(v)):
        return None
    return round(float(v), nd)


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, ensure_ascii=False, indent=2)
            fh.write("\n")
        os.replace(tmp_name, path)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise


def agg_bull_ext(sub: pd.DataFrame) -> dict[str, Any]:
    s = sub[sub["buyable"] & sub["r_t1%"].notna()]
    if s.empty:
        return {"n": 0, "days": 0, "wr_pct": None, "dew_t1_pct": None, "raw_t1_pct": None, "ex_top1_dew_pct": None, "ex300_t1_pct": None, "bl7_pct": None}
    g1 = s.groupby("buy_date")["r_t1%"].mean()
    ge = s.groupby("buy_date")["ex300_t1%"].mean()
    r = s["r_t1%"].to_numpy(float)
    ex1 = float(s.drop(index=s["r_t1%"].idxmax()).groupby("buy_date")["r_t1%"].mean().mean()) if len(s) >= 2 else np.nan
    return {
        "n": int(len(s)), "days": int(len(g1)), "wr_pct": _f((r > 0).mean() * 100.0, 1),
        "dew_t1_pct": _f(g1.mean(), 2), "raw_t1_pct": _f(r.mean(), 2), "ex_top1_dew_pct": _f(ex1, 2),
        "ex300_t1_pct": _f(ge.mean(), 2) if ge.notna().any() else None, "bl7_pct": _f((r <= -7.0).mean() * 100.0, 1),
    }


def agg_bear_ext(sub: pd.DataFrame) -> dict[str, Any]:
    s = sub[sub["d0_ret%"].notna()]
    if s.empty:
        return {"n": 0, "days": 0, "avoid_wr_pct": None, "dew_d0_pct": None, "raw_d0_pct": None, "ex_best1_dew_pct": None, "d1_hold_pct": None, "drop5_pct": None}
    g0 = s.groupby("buy_date")["d0_ret%"].mean()
    r0 = s["d0_ret%"].to_numpy(float)
    r1 = s["d1_hold%"].dropna().to_numpy(float)
    exb = float(s.drop(index=s["d0_ret%"].idxmin()).groupby("buy_date")["d0_ret%"].mean().mean()) if len(s) >= 2 else np.nan
    return {
        "n": int(len(s)), "days": int(len(g0)), "avoid_wr_pct": _f((r0 < 0).mean() * 100.0, 1),
        "dew_d0_pct": _f(g0.mean(), 2), "raw_d0_pct": _f(r0.mean(), 2), "ex_best1_dew_pct": _f(exb, 2),
        "d1_hold_pct": _f(r1.mean(), 2) if len(r1) else None, "drop5_pct": _f((r0 <= -5.0).mean() * 100.0, 1),
    }


def agg_regime_ext(g: pd.DataFrame) -> dict[str, Any]:
    att = g[g["regime_call"] == "repair_attack"]
    dfn = g[g["regime_call"].isin(["diverge_fade", "ice_defense"])]
    na, nd = int(len(att)), int(len(dfn))
    att_u, dfn_u = att["up_ratio"].to_numpy(float), dfn["up_ratio"].to_numpy(float)
    sp = float(att_u.mean() - dfn_u.mean()) if (na >= 1 and nd >= 1) else np.nan
    cands = []
    if na >= 2 and nd >= 1:
        cands.append(float(np.delete(att_u, np.argmax(att_u)).mean() - dfn_u.mean()))
    if na >= 1 and nd >= 2:
        cands.append(float(att_u.mean() - np.delete(dfn_u, np.argmin(dfn_u)).mean()))
    lodo = min(cands) if cands else np.nan
    zt_sp = float(att["prev_zt_prem"].mean() - dfn["prev_zt_prem"].mean()) if (na >= 1 and nd >= 1) else np.nan
    both = pd.concat([att, dfn])
    if len(both):
        hit = ((both["regime_call"] == "repair_attack") & (both["up_ratio"] >= 50.0)) | (
            (both["regime_call"] != "repair_attack") & (both["up_ratio"] < 50.0)
        )
        hit_wr = float(hit.mean() * 100.0)
    else:
        hit_wr = np.nan
    return {
        "dir_days": na + nd, "att_days": na, "dfn_days": nd,
        "sp_pp": _f(sp, 1), "lodo_sp_pp": _f(lodo, 1), "zt_prem_sp_pct": _f(zt_sp, 2), "hit_wr_pct": _f(hit_wr, 1),
    }


def _fmt_sign(v: float | None, suf: str = "%", nd: int = 2) -> str:
    if v is None:
        return "NA"
    return f"{v:+.{nd}f}{suf}"


def classify_bull(rec: dict[str, Any], all_s: dict[str, Any]) -> dict[str, Any]:
    rn, rd, rwr, rdew, rex1, rex3 = rec["n"], rec["days"], rec["wr_pct"], rec["dew_t1_pct"], rec["ex_top1_dew_pct"], rec["ex300_t1_pct"]
    an, ad, adew, aex1 = all_s["n"], all_s["days"], all_s["dew_t1_pct"], all_s["ex_top1_dew_pct"]
    if (rn >= 10 and rd >= 5 and rwr is not None and rwr >= 55.0 and rdew is not None and rdew >= 1.50
            and rex1 is not None and rex1 >= 0.80 and rex3 is not None and rex3 >= 1.00
            and adew is not None and adew >= 0.50 and aex1 is not None and aex1 >= 0.30):
        grade, reason = "A", "近30日与全期双稳且去极值强正"
    elif (rn >= 10 and rd >= 5 and rwr is not None and rwr >= 45.0 and rdew is not None and rdew >= 0.50
          and rex1 is not None and rex1 > 0.0 and rex3 is not None and rex3 >= 0.50
          and adew is not None and adew >= -0.80):
        grade, reason = "B", "近30日去极值正期望且跑赢沪深300"
    elif (rn >= 10 and rd >= 5 and rdew is not None and rdew <= -0.80) or (
          an >= 10 and ad >= 5 and adew is not None and adew <= -0.50 and (rn < 5 or (rdew is not None and rdew < 0.0))):
        grade, reason = "D", "样本充足且持续亏损禁用"
    else:
        grade = "C"
        reason = "近30日样本不足10笔或不足5天" if (rn < 10 or rd < 5) else "近30日去极值或超额未过B线"
    if grade == "D" and rn < 10 and an > 0:
        badge = f"[D | 全期{all_s['wr_pct']:.1f}%/{_fmt_sign(adew)}(近30日仅{rn}笔) | {an}笔{ad}天]"
    elif rn > 0:
        badge = f"[{grade} | 近30日{rwr:.1f}%/{_fmt_sign(rdew)} | {rn}笔{rd}天]"
    elif an > 0:
        badge = f"[{grade} | 近30日无单/全期{all_s['wr_pct']:.1f}%/{_fmt_sign(adew)} | {an}笔{ad}天]"
    else:
        badge = f"[{grade} | 无有效进攻样本 | 0笔]"
    rk = rdew if (rn >= 10 and rdew is not None) else (adew if adew is not None else -99.0)
    return {"grade": grade, "grade_label": GRADE_LABELS[grade], "allow_in_list": grade in ("A", "B"), "rank_score": _f(rk, 2), "badge": badge, "reason": reason, "rec30": rec, "all": all_s}


def classify_bear(rec: dict[str, Any], all_s: dict[str, Any]) -> dict[str, Any]:
    rn, rd, rwr, rdew, rexb = rec["n"], rec["days"], rec["avoid_wr_pct"], rec["dew_d0_pct"], rec["ex_best1_dew_pct"]
    an, ad, adew, aexb = all_s["n"], all_s["days"], all_s["dew_d0_pct"], all_s["ex_best1_dew_pct"]
    if (rn >= 10 and rd >= 5 and rwr is not None and rwr >= 60.0 and rdew is not None and rdew <= -1.50
            and rexb is not None and rexb <= -1.00 and adew is not None and adew <= -1.00
            and aexb is not None and aexb <= -0.80):
        grade, reason = "A", "近30日与全期双稳且去极值真下跌"
    elif (rn >= 10 and rd >= 5 and rwr is not None and rwr >= 50.0 and rdew is not None and rdew <= -0.50
          and rexb is not None and rexb <= -0.30 and adew is not None and adew <= -0.50
          and aexb is not None and aexb <= -0.30):
        grade, reason = "B", "近30日与全期避坑有效且去极值仍负"
    elif (rn >= 10 and rd >= 5 and rdew is not None and rdew >= 0.50) or (
          an >= 10 and ad >= 5 and adew is not None and adew >= 0.50 and (rn < 10 or (rdew is not None and rdew >= 0.0))):
        grade, reason = "D", "看空反涨易踏空严禁入避坑栏"
    else:
        grade = "C"
        reason = "近30日样本不足10笔或不足5天" if (rn < 10 or rd < 5) else "近30日与全期避坑分化暂观察"
    if grade == "D" and rn < 10 and an > 0:
        badge = f"[D | 全期避坑{all_s['avoid_wr_pct']:.1f}%/次日{_fmt_sign(adew)}(近30日仅{rn}笔) | {an}笔{ad}天]"
    elif rn > 0:
        badge = f"[{grade} | 近30日避坑{rwr:.1f}%/次日{_fmt_sign(rdew)} | {rn}笔{rd}天]"
    elif an > 0:
        badge = f"[{grade} | 近30日无单/全期避坑{all_s['avoid_wr_pct']:.1f}%/{_fmt_sign(adew)} | {an}笔{ad}天]"
    else:
        badge = f"[{grade} | 无有效看空样本 | 0笔]"
    rk = (-rdew) if (rn >= 10 and rdew is not None) else ((-adew) if adew is not None else -99.0)
    return {"grade": grade, "grade_label": GRADE_LABELS[grade], "allow_in_list": grade in ("A", "B"), "rank_score": _f(rk, 2), "badge": badge, "reason": reason, "rec30": rec, "all": all_s}


def classify_regime(rec: dict[str, Any], all_s: dict[str, Any]) -> dict[str, Any]:
    rd, ra, rf, rsp, rlo, rhit = rec["dir_days"], rec["att_days"], rec["dfn_days"], rec["sp_pp"], rec["lodo_sp_pp"], rec["hit_wr_pct"]
    ad, aa, af, asp, alo, ahit = all_s["dir_days"], all_s["att_days"], all_s["dfn_days"], all_s["sp_pp"], all_s["lodo_sp_pp"], all_s["hit_wr_pct"]
    if (rd >= 10 and ra >= 2 and rf >= 2 and rsp is not None and rsp >= 15.0 and rlo is not None and rlo > 0.0
            and rhit is not None and rhit >= 60.0 and asp is not None and asp >= 8.0 and alo is not None and alo > 0.0):
        grade, reason = "A", "近30日与全期节奏差双稳且去极值正"
    elif (rd >= 10 and ra >= 2 and rf >= 2 and rsp is not None and rsp >= 8.0 and rlo is not None and rlo > 0.0
          and rhit is not None and rhit >= 55.0 and asp is not None and asp >= 0.0 and ahit is not None and ahit >= 50.0):
        grade, reason = "B", "近30日节奏有效且去单日极值仍正"
    elif (ad >= 10 and aa >= 2 and af >= 2 and asp is not None and asp >= 10.0 and alo is not None and alo >= 5.0
          and ahit is not None and ahit >= 58.0 and rd >= 5 and rhit is not None and rhit >= 55.0 and (rsp is None or rsp >= 4.0)):
        grade, reason = "B", "全期去极值强有效且近30日方向延续"
    elif (rd >= 10 and ra >= 2 and rf >= 2 and rsp is not None and rsp <= -3.0) or (
          ad >= 10 and aa >= 2 and af >= 2 and asp is not None and asp <= -3.0 and (rsp is None or rsp <= 0.0)):
        grade, reason = "D", "大盘节奏显著反指禁用"
    else:
        grade = "C"
        reason = "有效方向天数或攻防双边样本不足" if (rd < 10 or ra < 2 or rf < 2) else "去单日极值失真或节奏差偏弱"
    if grade == "B" and (rd < 10 or (rsp is not None and rsp < 8.0)) and asp is not None:
        badge = f"[B | 全期{_fmt_sign(asp, 'pp', 1)}/近30日命中{rhit:.1f}% | 近{rd}天全{ad}天]"
    elif rd > 0 and rsp is not None and ra >= 2 and rf >= 2:
        badge = f"[{grade} | 近30日命中{rhit:.1f}%/攻防差{_fmt_sign(rsp, 'pp', 1)} | {rd}天]"
    elif rd > 0:
        badge = f"[{grade} | 近30日单边命中{rhit:.1f}% | {rd}天({ra}攻{rf}防)]"
    elif ad > 0 and asp is not None:
        badge = f"[{grade} | 近30日无单/全期命中{ahit:.1f}%/{_fmt_sign(asp, 'pp', 1)} | {ad}天]"
    else:
        badge = f"[{grade} | 无有效节奏样本 | 0天]"
    rk = rsp if (rd >= 10 and ra >= 2 and rf >= 2 and rsp is not None) else (asp if (ad >= 10 and asp is not None) else -99.0)
    return {"grade": grade, "grade_label": GRADE_LABELS[grade], "allow_in_list": grade in ("A", "B"), "rank_score": _f(rk, 1), "badge": badge, "reason": reason, "rec30": rec, "all": all_s}


RULES_DOC = {
    "window": "近30日按最新完整收盘日向前滚动30个自然日(rec30), 叠加全期(all)防伪; 所有收益均按D15日期等权(dew)计算",
    "attack_bull": {
        "metric": "可买正向单(bullish_buy 或 conditional_watch且开盘满足条件) D0开盘买至D1收盘卖, 扣80bps双边费用",
        "A": "rec30_n>=10 且 rec30_days>=5, wr>=55%, dew_t1>=+1.50%, 去最大1笔ex_top1>=+0.80%, ex300>=+1.00%, 且全期dew_t1>=+0.50%与ex_top1>=+0.30%",
        "B": "rec30_n>=10 且 rec30_days>=5, wr>=45%, dew_t1>=+0.50%, ex_top1>0%, ex300>=+0.50%, 且全期dew_t1>=-0.80%",
        "C": "样本不足(rec30_n<10或days<5)或指标介于B与D之间, 仅低权观察",
        "D": "(rec30_n>=10且days>=5且dew_t1<=-0.80%) 或 (all_n>=10且days>=5且all_dew<=-0.50%且近期未转正), 严禁进正向推荐栏",
    },
    "avoid_bear": {
        "metric": "看空避坑与清仓警示(bearish_avoid+sold_exit) 次日D0日期等权涨跌幅(负数代表真下跌, 正数代表反涨踏空)",
        "A": "rec30_n>=10 且 rec30_days>=5, avoid_wr>=60%, dew_d0<=-1.50%, 去最惨1笔ex_best1<=-1.00%, 且全期dew_d0<=-1.00%与ex_best1<=-0.80%",
        "B": "rec30_n>=10 且 rec30_days>=5, avoid_wr>=50%, dew_d0<=-0.50%, ex_best1<=-0.30%, 且全期dew_d0<=-0.50%与ex_best1<=-0.30%",
        "C": "样本不足或近期与全期分化, 严禁进主力避坑栏",
        "D": "(rec30_n>=10且days>=5且dew_d0>=+0.50%) 或 (all_n>=10且days>=5且all_dew>=+0.50%且近期样本不足或仍>=0), 严禁进避坑栏",
    },
    "regime_timing": {
        "metric": "大盘方向预判(repair_attack进攻修复 vs diverge_fade/ice_defense防守分歧), 核次日全市场上涨家数占比攻防差(sp_pp)与方向命中率(hit_wr)",
        "A": "rec30有效方向>=10天(攻>=2且防>=2), sp_pp>=+15pp, 去单日极值lodo_sp>0, hit_wr>=60%, 且全期sp_pp>=+8pp与lodo_sp>0",
        "B": "满足(近期>=10天攻>=2防>=2, sp_pp>=+8pp, lodo_sp>0, hit>=55%, 全期sp>=0且hit>=50%) 或 (全期>=10天攻>=2防>=2, sp>=+10pp, lodo>=+5pp, hit>=58%, 近30日>=5天hit>=55%且sp不翻负)",
        "C": "有效天数或攻防双边样本不足, 或去单日极值失真, 仅观察",
        "D": "(近30日>=10天攻>=2防>=2且sp_pp<=-3pp) 或 (全期>=10天攻>=2防>=2且sp_pp<=-3pp且近期未翻正), 严禁引用大盘节奏",
    },
}


def build_scorecard(
    out_df: pd.DataFrame, m_pit: pd.DataFrame, roster: list[dict[str, Any]], as_of_close_date: str, rec30_cut: str
) -> dict[str, Any]:
    pos_all = out_df[(out_df["stance"] == "bullish_buy") | ((out_df["stance"] == "conditional_watch") & out_df["cond_met"])]
    bear_all = out_df[out_df["stance"].isin(["bearish_avoid", "sold_exit"])]
    roster_map = {str(r["kol"]): r for r in roster}
    all_kols = sorted(set(roster_map.keys()) | set(out_df["kol"].unique()) | set(m_pit["kol"].unique()))
    kols_out: dict[str, Any] = {}
    for kol in all_kols:
        rm = roster_map.get(kol, {})
        pk, bk, gk = pos_all[pos_all["kol"] == kol], bear_all[bear_all["kol"] == kol], m_pit[m_pit["kol"] == kol]
        b_res = classify_bull(agg_bull_ext(pk[pk["buy_date"] >= rec30_cut]), agg_bull_ext(pk))
        a_res = classify_bear(agg_bear_ext(bk[bk["buy_date"] >= rec30_cut]), agg_bear_ext(bk))
        r_res = classify_regime(agg_regime_ext(gk[gk["buy_date"] >= rec30_cut]), agg_regime_ext(gk))
        best_dims = [f"{dim}:{res['grade']}" for dim, res in (("attack_bull", b_res), ("avoid_bear", a_res), ("regime_timing", r_res)) if res["grade"] in ("A", "B")]
        kols_out[kol] = {
            "kol": kol, "uid": str(rm.get("uid", "")), "roster_tier": str(rm.get("tier", "unlisted")),
            "best_dimensions": best_dims, "attack_bull": b_res, "avoid_bear": a_res, "regime_timing": r_res,
        }
    tier_summary: dict[str, dict[str, list[str]]] = {}
    for dim in ("attack_bull", "avoid_bear", "regime_timing"):
        tier_summary[dim] = {g: [] for g in TIER_ORDER}
        ranked = sorted(kols_out.values(), key=lambda x: (TIER_ORDER.index(x[dim]["grade"]), -(x[dim]["rank_score"] if x[dim]["rank_score"] is not None else -999.0), x["kol"]))
        for item in ranked:
            tier_summary[dim][item[dim]["grade"]].append(item["kol"])
    bull_done = pos_all[pos_all["buyable"] & pos_all["r_t1%"].notna()]["buy_date"]
    return {
        "schema": SCORECARD_SCHEMA,
        "generated_at": dt.datetime.now().strftime("%Y-%m-%dT%H:%M:%S+08:00"),
        "as_of_close_date": as_of_close_date,
        "rec30_window": {"start_date": rec30_cut, "end_date": as_of_close_date, "calendar_days": 30},
        "last_eval_buy_date": {
            "attack_bull": str(bull_done.max()) if len(bull_done) else "",
            "avoid_bear": str(bear_all["buy_date"].max()) if len(bear_all) else "",
            "regime_timing": str(m_pit["buy_date"].max()) if len(m_pit) else "",
        },
        "n_kols": len(kols_out),
        "source_script": "sim-portfolio/backtests_astock/taoguba_kol_v1_accuracy_audit_20261210/run_tgb_v1_4track_audit.py",
        "recommended_refresh": "每周五盘后(stock_flow_chip_pit更新后)自动重跑滚动更新",
        "display_policy": {
            "tier_order": TIER_ORDER,
            "grade_labels": GRADE_LABELS,
            "attack_bull_primary_tiers": ["A", "B"],
            "attack_bull_watch_tiers": ["C"],
            "avoid_bear_allowed_tiers": ["A", "B"],
            "regime_timing_allowed_tiers": ["A", "B"],
            "hard_ban_rule": "避坑看空栏严禁放入C档与D档游资; 进攻与大盘节奏栏严禁放入D档游资, 且人名后必须硬附对应维度badge",
        },
        "rules": RULES_DOC,
        "tier_summary": tier_summary,
        "kols": kols_out,
    }


def load_scorecard(path: Path = Path("sim-portfolio/data/tgb_kol_confidence_scorecard.json")) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))
