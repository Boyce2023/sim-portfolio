import os, sys; assert "yfinance" not in sys.modules
"""Build Buwen's 82-Track Front-Sight Dynamic Leader Roster (2026-12-11)."""

import json
import re
from pathlib import Path
from typing import Any

import pandas as pd

REPO_ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
RD064_DIR = REPO_ROOT / "sim-portfolio/backtests_astock2/rd064_wave_leader_engine_20261214"
LIVE_MASTER_JSON = REPO_ROOT / "sim-portfolio/data/mainline_master/all_a_mainline_live_master.json"
TAXONOMY_JSON = REPO_ROOT / "sim-portfolio/backtests_astock2/all_a_mainline_master_20261214/mainline_taxonomy_v1.json"

WAVE_ELO_PARQUET = RD064_DIR / "stock_wave_elo_pit_5y.parquet"
ANTI_WH_PARQUET = RD064_DIR / "anti_whitehorse_score_pit_5y.parquet"
WAVES_PARQUET = RD064_DIR / "track_discrete_waves_5y_pit.parquet"

OUT_JSON = RD064_DIR / "frontsight_live_82tracks_20261214.json"
OUT_MD = RD064_DIR / "frontsight_live_82tracks_20261214.md"

HOT_TRACKS = [
    "L2_ROB_CORE_HARDWARE", "L2_ROB_DATA_TEST_SENSOR", "L2_ROB_BRAIN_SOFTWARE",
    "L2_ROB_BODY_OEM", "L2_OAI_OPTICAL_INTERCONNECT", "L2_DA_CHIP_ASCEND",
    "L2_DS_DEPLOY_ECO", "L2_BAT_SOLID_EQUIP", "L2_ADV_3D_PRINTING",
    "L2_SPC_ROCKET_SAT",
]


def norm_c6(raw: Any) -> str:
    s = str(raw or "").strip()
    if s.upper().endswith(".BJ"):
        return ""
    m = re.search(r"(\d{6})", s)
    if not m:
        return ""
    c = m.group(1)
    return "" if c.startswith(("4", "8", "92")) else c


def pick_col(df: pd.DataFrame, cands: list[str], default: Any = None) -> pd.Series:
    for c in cands:
        if c in df.columns:
            return df[c]
    return pd.Series([default] * len(df), index=df.index)


def clean_pitch(rec: dict[str, Any]) -> str:
    raw = str(rec.get("exact_part_work") or "").strip()
    if raw.startswith("明确反例："):
        raw = raw.replace("明确反例：", "", 1).split("，严禁")[0].split("，与")[0].strip()
    if not raw:
        raw = str(rec.get("mainline_biz_clue") or "").strip()
    raw = raw.replace("—", "，").replace("-", " ")
    return raw[:36] if len(raw) > 36 else (raw or "暂无核心卡位描述")


def load_latest_wave_elo(path: Path) -> pd.DataFrame:
    df = pd.read_parquet(path)
    df["code6"] = df["code6"].map(norm_c6)
    df = df[df["code6"] != ""].copy()
    date_col = "as_of_date" if "as_of_date" in df.columns else ("wave_confirm_end_date" if "wave_confirm_end_date" in df.columns else None)
    if date_col:
        df[date_col] = df[date_col].astype(str).str.slice(0, 10)
        df = df[df[date_col] <= "2026-12-11"].sort_values(date_col)
    return df.drop_duplicates(subset=["code6", "l2_id"], keep="last").reset_index(drop=True)


def load_latest_anti_wh(path: Path) -> pd.DataFrame:
    df = pd.read_parquet(path, filters=[("date", "==", "2026-12-11")])
    if df.empty:
        df = pd.read_parquet(path)
        dcol = "date" if "date" in df.columns else "as_of_date"
        df[dcol] = df[dcol].astype(str).str.slice(0, 10)
        df = df[df[dcol] <= "2026-12-11"].sort_values(dcol)
    df["code6"] = df["code6"].map(norm_c6)
    return df[df["code6"] != ""].drop_duplicates(subset=["code6"], keep="last").reset_index(drop=True)


def build_roster() -> dict[str, Any]:
    tax = json.loads(TAXONOMY_JSON.read_text(encoding="utf-8"))
    live = json.loads(LIVE_MASTER_JSON.read_text(encoding="utf-8")).get("stocks", {})
    elo_df = load_latest_wave_elo(WAVE_ELO_PARQUET)
    awh_df = load_latest_anti_wh(ANTI_WH_PARQUET)
    waves_df = pd.read_parquet(WAVES_PARQUET) if WAVES_PARQUET.exists() else pd.DataFrame()

    elo_map = {(r["code6"], r["l2_id"]): r for r in elo_df.to_dict("records")}
    awh_map = {r["code6"]: r for r in awh_df.to_dict("records")}
    wave_cnt_map = waves_df.groupby("l2_id").size().to_dict() if not waves_df.empty and "l2_id" in waves_df.columns else {}

    l2_members: dict[str, list[dict[str, Any]]] = {}
    for c6, rec in live.items():
        if norm_c6(c6) == "" or rec.get("is_st"):
            continue
        awh = awh_map.get(c6, {})
        fmv = float(awh.get("float_mv_yi") or 0.0)
        ffund = int(awh.get("fund_full_cnt") or awh.get("fund_cnt") or 0)
        zt60 = int(awh.get("zt_cnt_60d") or 0)
        awh_score = float(awh.get("anti_whitehorse_youzi_score") or 50.0)
        arch = str(awh.get("archetype_tag") or "")
        for m in rec.get("mainlines", []):
            l2_id = m["l2_id"]
            elo = elo_map.get((c6, l2_id), {})
            w_elo = float(elo.get("wave_elo_score") or 1000.0)
            lead_c = int(elo.get("lead_cnt") or 0)
            miss_s = int(elo.get("miss_streak") or 0)
            def_f = bool(elo.get("defected_flag") or False)
            is_wh = (fmv >= 300.0) or ((arch.startswith("A_") or ("白马" in arch) or ffund >= 300) and fmv >= 50.0)
            row = {
                "code6": c6, "name": rec["name"], "l2_id": l2_id,
                "core_tier": m.get("core_tier", ""), "total_score": float(m.get("total_score") or 0.0),
                "wave_elo": round(w_elo, 2), "lead_cnt": lead_c, "miss_streak": miss_s,
                "defected_flag": def_f, "float_mv_yi": round(fmv, 1),
                "fund_full_cnt": ffund, "zt_cnt_60d": zt60,
                "anti_wh_score": round(awh_score, 2), "archetype": arch,
                "is_whitehorse": is_wh, "pitch": clean_pitch(rec),
                "rank_score": round(0.50 * w_elo + 0.50 * (1000.0 + 4.0 * awh_score), 2),
            }
            l2_members.setdefault(l2_id, []).append(row)

    tracks_out: list[dict[str, Any]] = []
    for l1 in tax.get("mainlines", []):
        for s in l1.get("subsectors", []):
            l2_id = s["l2_id"]
            pool = l2_members.get(l2_id, [])
            is_t12 = lambda r: r["core_tier"].startswith(("T1", "T2"))
            yz_pool = [r for r in pool if not r["is_whitehorse"] and r["miss_streak"] < 2 and not r["defected_flag"]]
            def _yz_key(r: dict[str, Any]) -> tuple[int, float, float, str]:
                ge40 = r["float_mv_yi"] >= 40.0
                b_pri = 0 if (is_t12(r) and r["archetype"].startswith("B_") and ge40) else (1 if (is_t12(r) and not r["archetype"].startswith("D_") and ge40) else (2 if is_t12(r) else 3))
                return (b_pri, -r["rank_score"], -r["total_score"], r["code6"])
            active_yz = sorted(yz_pool, key=_yz_key)[:5]
            wh_pool = [r for r in pool if r["is_whitehorse"]]
            wh_t12 = sorted([r for r in wh_pool if is_t12(r)], key=lambda x: (-x["wave_elo"], -x["total_score"], x["code6"]))
            wh_rest = sorted([r for r in wh_pool if not is_t12(r)], key=lambda x: (-x["wave_elo"], -x["total_score"], x["code6"]))
            wh_refs = (wh_t12 + wh_rest)[:2]
            demoted = [r for r in pool if (r["miss_streak"] >= 2 or r["defected_flag"]) and r["lead_cnt"] >= 1]
            demoted.sort(key=lambda x: (-x["lead_cnt"], -x["miss_streak"], x["code6"]))
            tracks_out.append({
                "l1_id": l1["l1_id"], "l1_name": l1["l1_name"],
                "l2_id": l2_id, "l2_name": s["l2_name"],
                "is_hot_track": l2_id in HOT_TRACKS,
                "n_waves": int(wave_cnt_map.get(l2_id, 0)),
                "n_members": len(pool),
                "youzi_top5": active_yz[:5],
                "whitehorse_top2": wh_refs[:2],
                "demoted_warnings": demoted[:5],
            })
    return {"as_of_date": "2026-12-11", "generated_date": "2026-12-14", "n_tracks": len(tracks_out), "tracks": tracks_out}


def render_markdown(roster: dict[str, Any]) -> str:
    lines = [
        "# 全 82 赛道实时前视镜动态老大花名册",
        "",
        f"数据截止日期: {roster['as_of_date']} | 生成日期: {roster['generated_date']} | 覆盖赛道数: {roster['n_tracks']}",
        "",
        "说明: 每条赛道严格拆分为游资中腰弹性活龙 Top 5（五洲新春/北特档）、机构大白马参考 Top 2（拓普/绿的档）与已掉队/变心老龙警示。",
        "",
    ]
    for t in roster["tracks"]:
        tag = " [重点赛道]" if t["is_hot_track"] else ""
        lines.append(f"## {t['l1_name']} / {t['l2_name']}{tag} (`{t['l2_id']}`, 历史波次 {t['n_waves']})")
        lines.append("")
        lines.append("### 1. 游资中腰弹性活龙 Top 5（五洲新春/北特档）")
        lines.append("| code6 | name | Wave-Elo 分 | 已领涨波次 | 连续缺席波次 | 是否变心切新赛道 | 自由流通市值(亿) | 全口径公募家数 | 近60日涨停次数 | 一句话核心卡位 |")
        lines.append("|---|---|---|---|---|---|---|---|---|---|")
        for s in t["youzi_top5"]:
            def_str = "是" if s["defected_flag"] else "否"
            lines.append(f"| {s['code6']} | {s['name']} | {s['wave_elo']:.1f} | {s['lead_cnt']} | {s['miss_streak']} | {def_str} | {s['float_mv_yi']:.1f} | {s['fund_full_cnt']} | {s['zt_cnt_60d']} | {s['pitch']} |")
        if not t["youzi_top5"]:
            lines.append("| 暂无 | 暂无 | 0.0 | 0 | 0 | 否 | 0.0 | 0 | 0 | 本赛道暂无符合条件的中腰活龙 |")
        lines.append("")
        lines.append("### 2. 机构大白马参考 Top 2（拓普/绿的档）")
        for s in t["whitehorse_top2"]:
            lines.append(f"* {s['code6']} {s['name']} (Wave-Elo {s['wave_elo']:.1f}, 领涨 {s['lead_cnt']} 波, 自由流通市值 {s['float_mv_yi']:.1f} 亿, 公募 {s['fund_full_cnt']} 家): {s['pitch']}")
        if not t["whitehorse_top2"]:
            lines.append("* 暂无机构大白马参考标的")
        lines.append("")
        lines.append("### 3. 已掉队/变心老龙警示")
        for s in t["demoted_warnings"]:
            reason = f"连续缺席 {s['miss_streak']} 波" if s["miss_streak"] >= 2 else "已变心切入新赛道"
            lines.append(f"* {s['code6']} {s['name']} ({reason}, 曾领涨 {s['lead_cnt']} 波, Wave-Elo {s['wave_elo']:.1f}): {s['pitch']}")
        if not t["demoted_warnings"]:
            lines.append("* 暂无掉队或变心老龙")
        lines.append("")
    return "\n".join(lines)


def main() -> None:
    if not WAVE_ELO_PARQUET.exists() or not ANTI_WH_PARQUET.exists():
        sys.exit("Waiting for wave_elo and anti_whitehorse parquets before building roster.")
    roster = build_roster()
    OUT_JSON.write_text(json.dumps(roster, ensure_ascii=False, indent=2), encoding="utf-8")
    OUT_MD.write_text(render_markdown(roster), encoding="utf-8")
    print(f"Built {roster['n_tracks']} tracks -> {OUT_JSON.name}, {OUT_MD.name}")


if __name__ == "__main__":
    main()
