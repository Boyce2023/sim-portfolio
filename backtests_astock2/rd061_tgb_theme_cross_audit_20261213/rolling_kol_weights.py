import os, sys
assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
from pathlib import Path
import datetime as dt
import json
import numpy as np
import pandas as pd

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
sys.path.insert(0, str(ROOT / "sim-portfolio/scripts"))
import tgb_kol_scorecard_lib as scl  # noqa: E402


def compute_rolling_regime_grades(mv: pd.DataFrame, mkt: pd.DataFrame, target_dates: list[str]) -> tuple[dict[tuple[str, str], str], dict[tuple[str, str], str]]:
    """Strictly PIT rolling regime_timing grades on day t using ONLY buy_date < t settled market breadth."""
    # Deduplicate latest post per (kol, target_buy_date) strictly <= 09:25
    m = mv[["kol", "pub_dt", "target_buy_date", "regime_call"]].copy()
    m["buy_date"] = m["target_buy_date"].astype(str).str[:10]
    m = m.sort_values(["buy_date", "kol", "pub_dt"]).drop_duplicates(["buy_date", "kol"], keep="last")
    m = m.merge(mkt[["date", "up_ratio", "prev_zt_prem"]], left_on="buy_date", right_on="date", how="inner")
    m = m.sort_values("buy_date").reset_index(drop=True)

    strict_g: dict[tuple[str, str], str] = {}
    warm_g: dict[tuple[str, str], str] = {}
    by_kol = {k: grp.reset_index(drop=True) for k, grp in m.groupby("kol")}

    for t in target_dates:
        rec30_cut = (dt.date.fromisoformat(t) - dt.timedelta(days=30)).isoformat()
        for kol, gk in by_kol.items():
            # Strictly settled BEFORE day t (buy_date < t means settled by t-1 15:00)
            past = gk[gk["buy_date"] < t]
            if past.empty:
                strict_g[(t, kol)] = "C"
                warm_g[(t, kol)] = "C"
                continue
            rec = scl.agg_regime_ext(past[past["buy_date"] >= rec30_cut])
            all_s = scl.agg_regime_ext(past)
            strict_g[(t, kol)] = scl.classify_regime(rec, all_s)["grade"]
            # Warm-start PIT variant: expanding >=5 directional days with positive spread
            ad, aa, af = all_s["dir_days"], all_s["att_days"], all_s["dfn_days"]
            asp, ahit = all_s["sp_pp"], all_s["hit_wr_pct"]
            if strict_g[(t, kol)] in ("A", "B", "D"):
                warm_g[(t, kol)] = strict_g[(t, kol)]
            elif ad >= 5 and aa >= 1 and af >= 1 and asp is not None and asp >= 8.0 and ahit is not None and ahit >= 55.0:
                warm_g[(t, kol)] = "B"
            elif ad >= 5 and aa >= 1 and af >= 1 and asp is not None and asp <= -3.0:
                warm_g[(t, kol)] = "D"
            else:
                warm_g[(t, kol)] = "C"
    return strict_g, warm_g


def compute_rolling_theme_hit_grades(calls: pd.DataFrame, cal_idx: dict[str, int], target_dates: list[str]) -> dict[tuple[str, str], tuple[str, float, int]]:
    """Strictly PIT rolling KOL theme forward hit-rate using ONLY calls whose 5d return settled strictly < t."""
    # calls has columns: buy_date, kol, sub_theme, stance, ex_ew_5d, settle_5d_idx
    c = calls[calls["stance"].isin(["attack_mainline", "accel_fade"]) & calls["ex_ew_5d"].notna() & calls["settle_5d_idx"].notna()].copy()
    c["dir_edge"] = np.where(c["stance"] == "attack_mainline", c["ex_ew_5d"], -c["ex_ew_5d"])
    c["hit"] = (c["dir_edge"] > 0).astype(np.float32)
    # Deduplicate to 1 observation per (kol, buy_date, sub_theme)
    c = c.drop_duplicates(["kol", "buy_date", "sub_theme"], keep="last")
    by_kol = {k: grp.sort_values("settle_5d_idx").reset_index(drop=True) for k, grp in c.groupby("kol")}

    out: dict[tuple[str, str], tuple[str, float, int]] = {}
    for t in target_dates:
        ti = cal_idx.get(t, -1)
        if ti < 0:
            continue
        for kol, gk in by_kol.items():
            # STRICT PIT: 5d exit close day index MUST be strictly < ti (settled by t-1 close!)
            past = gk[gk["settle_5d_idx"] < ti]
            n = len(past)
            if n < 5:
                out[(t, kol)] = ("C", 0.0, n)
                continue
            wr = float(past["hit"].mean())
            edge = float(past["dir_edge"].mean()) * 100.0
            if n >= 10 and wr >= 0.55 and edge >= 0.50:
                out[(t, kol)] = ("A", edge, n)
            elif wr >= 0.50 and edge > 0.0:
                out[(t, kol)] = ("B", edge, n)
            elif wr < 0.45 and edge <= -0.30:
                out[(t, kol)] = ("D", edge, n)
            else:
                out[(t, kol)] = ("C", edge, n)
    return out


def grade_theme_from_votes(votes: list[tuple[str, str, float]], mode: str) -> tuple[str, float, int, int, int]:
    """Aggregate per-KOL (kol, stance, pts) into (theme_grade, net_score, n_kol, n_att, n_fade)."""
    n_kol = len(votes)
    n_att = sum(1 for _, st, _ in votes if st == "attack_mainline")
    n_fade = sum(1 for _, st, _ in votes if st == "accel_fade")
    score = float(sum(p for _, _, p in votes))
    pos_strong = [p for _, _, p in votes if p >= (1.0 if mode == "RAW" else 2.0)]
    pos_any = [p for _, _, p in votes if p > 0]
    neg_any = [p for _, _, p in votes if p < 0]
    if mode == "RAW":
        if n_att >= 2 and score >= 2.0 and not neg_any:
            tg = "主攻"
        elif n_att >= 2 and score >= 2.5:
            tg = "主攻"
        elif score <= -1.5 or (n_fade >= 2 and score < 0):
            tg = "退潮避坑"
        elif pos_any and neg_any:
            tg = "分歧"
        elif score > 0:
            tg = "轮动观察"
        elif score < 0:
            tg = "退潮避坑"
        else:
            tg = "低置信参考"
    else:
        if not pos_any and not neg_any:
            tg = "低置信参考"
        elif score >= 5.0 and len(pos_strong) >= 2:
            tg = "主攻"
        elif score <= -4.0:
            tg = "退潮避坑"
        elif pos_any and neg_any:
            tg = "分歧"
        elif score >= 4.0 and len(pos_any) >= 2:
            tg = "主攻"
        elif score <= -2.0:
            tg = "退潮避坑"
        else:
            tg = "轮动观察"
    return tg, round(score, 3), n_kol, n_att, n_fade
