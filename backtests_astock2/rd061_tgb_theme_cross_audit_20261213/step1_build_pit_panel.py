import os, sys
assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
from pathlib import Path
import json
import numpy as np
import pandas as pd

THIS = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS))
ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
DATA = ROOT / "sim-portfolio/data"

import pit_returns_lib as prl  # noqa: E402
import rolling_kol_weights as rkw  # noqa: E402
from theme_mapper import map_raw_tgb_to_sub_themes  # noqa: E402


def build_pit_theme_scores(end_date: str | None = None, save: bool = True) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    mv = pd.read_parquet(DATA / "tgb_kol_market_theme_views.parquet")
    mv["buy_date"] = mv["target_buy_date"].astype(str).str[:10]
    mv["pub_d"] = mv["pub_dt"].astype(str).str[:10]
    mv["pub_hm"] = mv["pub_dt"].astype(str).str[11:16]
    # Strict PIT filter: ONLY posts visible <= target_buy_date 09:25:00
    pit_ok = (mv["pub_d"] < mv["buy_date"]) | ((mv["pub_d"] == mv["buy_date"]) & (mv["pub_hm"] <= "09:25"))
    assert bool(pit_ok.all()), f"PIT violation rows: {(~pit_ok).sum()}"
    if end_date:
        mv = mv[mv["buy_date"] <= end_date].copy()

    sub_ret, mkt, _ = prl.compute_pit_subtheme_returns(start_date="2024-12-01", end_date=end_date)
    cal = mkt["date"].astype(str).tolist()
    cal_idx = {d: i for i, d in enumerate(cal)}
    max_mkt_date = cal[-1]

    # Expand theme_views_json into structured (buy_date, kol, pub_dt, sub_theme, stance)
    raw_rows = []
    n_total_m, n_mapped_m, n_nonind_m, n_unmapped_m = 0, 0, 0, 0
    for r in mv.itertuples(index=False):
        if not r.theme_views_json:
            continue
        arr = json.loads(r.theme_views_json)
        if not arr:
            continue
        bd = str(r.buy_date)
        if bd > max_mkt_date:
            continue
        for it in arr:
            n_total_m += 1
            rname = str(it.get("theme_name") or "").strip()
            st = str(it.get("theme_stance") or "").strip()
            subs, is_ni = map_raw_tgb_to_sub_themes(rname)
            if subs:
                n_mapped_m += 1
                for sub in subs:
                    raw_rows.append((bd, str(r.kol), str(r.pub_dt), rname, sub, st))
            elif is_ni:
                n_nonind_m += 1
            else:
                n_unmapped_m += 1

    calls = pd.DataFrame(raw_rows, columns=["buy_date", "kol", "pub_dt", "raw_theme", "sub_theme", "stance"])
    calls["buy_idx"] = calls["buy_date"].map(cal_idx)
    calls["settle_5d_idx"] = calls["buy_idx"] + 4
    calls = calls.merge(sub_ret[["date", "sub_theme", "ex_ew_5d"]], left_on=["buy_date", "sub_theme"], right_on=["date", "sub_theme"], how="left")

    # Daily total distinct KOLs with any theme view (for coverage window stratification)
    has_tv = mv[(mv["buy_date"] <= max_mkt_date) & mv["theme_views_json"].notna() & (mv["theme_views_json"].astype(str) != "[]")]
    day_kol_cnt = has_tv.groupby("buy_date")["kol"].nunique().to_dict()
    target_dates = sorted(calls["buy_date"].unique().tolist())

    # Compute strictly PIT rolling weights
    reg_strict, reg_warm = rkw.compute_rolling_regime_grades(mv, mkt, target_dates)
    th_hit = rkw.compute_rolling_theme_hit_grades(calls, cal_idx, target_dates)

    # Static lookahead benchmark (ONLY for measuring lookahead inflation, NEVER for trading!)
    sc_static = json.loads((DATA / "tgb_kol_confidence_scorecard.json").read_text(encoding="utf-8")).get("kols", {})
    static_g = {k: str((v.get("regime_timing") or {}).get("grade") or "C") for k, v in sc_static.items()}

    # Dedup latest post per (buy_date, sub_theme, kol)
    dedup = calls.sort_values(["buy_date", "sub_theme", "kol", "pub_dt"]).drop_duplicates(["buy_date", "sub_theme", "kol"], keep="last")

    def _pts(g: str, st: str, raw_mode: bool = False) -> float:
        if raw_mode:
            return 1.0 if st == "attack_mainline" else (0.5 if st == "defense_transition" else (-1.0 if st == "accel_fade" else 0.0))
        if g == "A":
            return 3.0 if st == "attack_mainline" else (1.0 if st == "defense_transition" else (-3.0 if st == "accel_fade" else 0.0))
        if g == "B":
            return 2.0 if st == "attack_mainline" else (1.0 if st == "defense_transition" else (-2.0 if st == "accel_fade" else 0.0))
        return 0.0

    scored_rows = []
    for (bd, sub), grp in dedup.groupby(["buy_date", "sub_theme"]):
        v_raw, v_reg, v_warm, v_th, v_stat = [], [], [], [], []
        for r in grp.itertuples(index=False):
            k, st = r.kol, r.stance
            v_raw.append((k, st, _pts("A", st, raw_mode=True)))
            v_reg.append((k, st, _pts(reg_strict.get((bd, k), "C"), st)))
            v_warm.append((k, st, _pts(reg_warm.get((bd, k), "C"), st)))
            v_th.append((k, st, _pts(th_hit.get((bd, k), ("C", 0.0, 0))[0], st)))
            v_stat.append((k, st, _pts(static_g.get(k, "C"), st)))
        g1, s1, nk, na, nf = rkw.grade_theme_from_votes(v_raw, "RAW")
        g2, s2, _, _, _ = rkw.grade_theme_from_votes(v_reg, "AB")
        g2w, s2w, _, _, _ = rkw.grade_theme_from_votes(v_warm, "AB")
        g3, s3, _, _, _ = rkw.grade_theme_from_votes(v_th, "AB")
        g4, s4, _, _, _ = rkw.grade_theme_from_votes(v_stat, "AB")
        scored_rows.append((bd, sub, day_kol_cnt.get(bd, 0), nk, na, nf, g1, s1, g2, s2, g2w, s2w, g3, s3, g4, s4))

    scores = pd.DataFrame(scored_rows, columns=[
        "buy_date", "sub_theme", "day_n_kol", "th_n_kol", "n_att", "n_fade",
        "g_raw", "s_raw", "g_reg_pit", "s_reg_pit", "g_reg_warm", "s_reg_warm",
        "g_th_pit", "s_th_pit", "g_static_leak", "s_static_leak",
    ])
    scores = scores.merge(sub_ret, left_on=["buy_date", "sub_theme"], right_on=["date", "sub_theme"], how="left")
    meta = {
        "max_mkt_date": max_mkt_date, "n_total_mentions": n_total_m,
        "n_mapped": n_mapped_m, "mapped_pct": round(n_mapped_m / max(n_total_m, 1) * 100.0, 1),
        "n_nonind": n_nonind_m, "n_unmapped": n_unmapped_m,
        "n_scored_theme_days": len(scores), "n_days": scores["buy_date"].nunique(),
    }
    if save:
        scores.to_parquet(THIS / "tgb_pit_theme_scores.parquet", index=False)
        sub_ret.to_parquet(THIS / "subtheme_fwd_returns.parquet", index=False)
        mkt.to_parquet(THIS / "mkt_daily_pit.parquet", index=False)
        (THIS / "step1_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return scores, sub_ret, mkt, meta


if __name__ == "__main__":
    scores, _, _, meta = build_pit_theme_scores(end_date=None, save=True)
    print("STEP1_FULL:", json.dumps(meta, ensure_ascii=False))
    # Physical truncation zero-drift proof (2026-06-30 & 2026-10-30)
    for cut in ("2026-06-30", "2026-10-30"):
        sc_t, _, _, _ = build_pit_theme_scores(end_date=cut, save=False)
        ref = scores[scores["buy_date"] <= cut].sort_values(["buy_date", "sub_theme"]).reset_index(drop=True)
        sc_t = sc_t.sort_values(["buy_date", "sub_theme"]).reset_index(drop=True)
        assert len(ref) == len(sc_t), f"Trunc len mismatch at {cut}: {len(ref)} vs {len(sc_t)}"
        drift = max(float((ref[c] - sc_t[c]).abs().max()) for c in ("s_raw", "s_reg_pit", "s_reg_warm", "s_th_pit"))
        g_diff = sum(int((ref[c] != sc_t[c]).sum()) for c in ("g_raw", "g_reg_pit", "g_reg_warm", "g_th_pit"))
        print(f"TRUNC_PROOF({cut}): rows={len(ref)} score_drift={drift:.1e} grade_diff={g_diff}")
        assert drift == 0.0 and g_diff == 0, f"PIT LEAK AT {cut}!"
    # Print rolling A/B coverage across windows
    for w_lbl, min_k in [("ALL>=2", 2), ("1Y>=3", 3), ("6M>=5", 5), ("2M>=10", 10)]:
        sub = scores[scores["day_n_kol"] >= min_k]
        print(f"  [{w_lbl:6s}] days={sub['buy_date'].nunique():3d} rows={len(sub):4d} | "
              f"RAW主攻={(sub['g_raw']=='主攻').sum():3d}/退潮={(sub['g_raw']=='退潮避坑').sum():3d} | "
              f"REG_PIT主攻={(sub['g_reg_pit']=='主攻').sum():3d}/退潮={(sub['g_reg_pit']=='退潮避坑').sum():3d} | "
              f"REG_WARM主攻={(sub['g_reg_warm']=='主攻').sum():3d}/退潮={(sub['g_reg_warm']=='退潮避坑').sum():3d} | "
              f"TH_HIT主攻={(sub['g_th_pit']=='主攻').sum():3d}/退潮={(sub['g_th_pit']=='退潮避坑').sum():3d}")
