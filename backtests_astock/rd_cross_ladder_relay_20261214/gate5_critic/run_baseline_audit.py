#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""run_baseline_audit.py — Verify S4.5+F061 Gate 5 harness & export baseline cross-ladder inventory."""
from __future__ import annotations

import json, sys, time
from pathlib import Path

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

CUR = Path(__file__).resolve().parent
if str(CUR) not in sys.path:
    sys.path.insert(0, str(CUR))

import _relay_gate5_lib as g5  # noqa: E402
import _relay_mtm_lib as rmtm  # noqa: E402

EXISTING_CROSS_LADDER = {
    "s_1to2": {
        "buy_side_forward_next": "NONE (无任何预测次日 2to3 承接的前瞻因子)",
        "sell_side_next_ladder": "PARTIAL (M1_day3_relay_exempt: 封二板次日开盘落入[-6.5%,+2.5%]且雪球<4且封成比<25%或缺失时豁免10:30破VWAP弱斩，未调用2to3完整打分卡与硬门)",
        "code_ref": "sim-portfolio/scripts/fast_1to2_today.py L14-16, L1871-1872",
    },
    "s_2to3": {
        "buy_side_forward_next": "NONE (V2.0互学买点仅为历史因子借鉴，不读次日3to4得分)",
        "sell_side_next_ladder": "BOUNDARY_ONLY (封三板次日极高开>+9.2%非一字于09:25直接止盈，恰对应3to4开盘窗上沿+9.2%之外；余无3to4打分/硬门联动)",
        "code_ref": "sim-portfolio/scripts/fast_2to3_today.py L1302, L1463",
    },
    "s_3to4": {
        "buy_side_forward_next": "NONE (无预测次日 4to5 承接的前瞻因子)",
        "sell_side_next_ladder": "NONE (XF30_7f_ge1仅读当日7项通用风险因子，不调用4to5打分与硬门)",
        "code_ref": "sim-portfolio/scripts/fast_3to4_today.py L91-97",
    },
    "s_4to5": {
        "buy_side_upstream_prev": "UPSTREAM_MEMORY (left_gene最高+12分: 昨日3to4卡边82-89分独苗+5、昨日3to4持有+4、昨日被3to4窗挡住/一字今开2%-6%+3)",
        "sell_side_next_ladder": "NONE (E4_DtDefer + 13:45护利 + 首真阳免死，无5板跨梯队联动)",
        "code_ref": "sim-portfolio/scripts/fast_4to5_today.py L782-794",
    },
}


def main() -> None:
    t0 = time.time()
    st = g5.init_relay_gate5()
    row, diffs, extra = g5.eval_relay_variant(st, "00_BASE_S45_F061", "BASE", {})
    assert abs(row["m2_80x"] - 39447.71) < 0.05, f"M2 mismatch: {row['m2_80x']}"
    assert abs(row["m3_80x"] - 142154.45) < 0.05, f"M3 mismatch: {row['m3_80x']}"
    assert abs(row["oos26_80x"] - 501.05) < 0.05, f"26OOS mismatch: {row['oos26_80x']}"

    # Self-test MTM exit override engine on 5 real EOD-1500 trades
    sub10 = extra["v3"][(extra["v3"]["sid"].isin(["s_1to2", "s_2to3", "s_3to4"])) & (~extra["v3"]["is_untrig"].fillna(False)) & (extra["v3"]["exit_hhmm"] == 1500)].head(5)
    codes = set(sub10["code6"].astype(str).str.zfill(6))
    sfc_map = rmtm.load_sfc_daily_map(codes)
    ov_map = {}
    for r in sub10.itertuples(index=False):
        c6, bd, ed = str(r.code6).zfill(6), str(r.buy_date)[:10], str(r.exit_date)[:10]
        dc = sfc_map[c6]
        ov_map[(str(r.sid), bd, c6)] = {"exit_date": ed, "exit_hhmm": 1500, "exit_px_raw": float(dc["close"][dc["d2i"][ed]])}
    r_id, _, _ = g5.eval_relay_variant(st, "00_SELFTEST_MTM_ID", "TEST", {"post_pool": rmtm.make_exit_override_post_pool(sfc_map, ov_map)})
    m3_diff_pct = abs(r_id["m3_80x"] / row["m3_80x"] - 1.0) * 100.0
    assert m3_diff_pct < 0.05, f"MTM self-test drift too large: {m3_diff_pct:.4f}%"

    out = {
        "existing_cross_ladder": EXISTING_CROSS_LADDER,
        "baseline_s45_f061": row,
        "mtm_selftest_m3_drift_pct": round(m3_diff_pct, 6),
        "elapsed_s": round(time.time() - t0, 1),
    }
    (CUR / "baseline_cross_ladder_inventory.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[BASELINE OK in {out['elapsed_s']}s] M2={row['m2_80x']}x M3={row['m3_80x']}x 26OOS={row['oos26_80x']}x | MTM_id_drift={m3_diff_pct:.5f}%", flush=True)


if __name__ == "__main__":
    main()
