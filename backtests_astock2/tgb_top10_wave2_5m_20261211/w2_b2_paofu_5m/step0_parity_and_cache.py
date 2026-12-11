#!/opt/homebrew/bin/python3.13
import os
import sys
assert "yfinance" not in sys.modules, "D12 VIOLATION"
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import time
from pathlib import Path
import numpy as np
import pandas as pd

OUT_DIR = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock2/tgb_top10_wave2_5m_20261211/w2_b2_paofu_5m")
W1B_DIR = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock2/tgb_top10_wave1_20261211/w1_b_paofu_swing")
if str(OUT_DIR) not in sys.path:
    sys.path.insert(0, str(OUT_DIR))

from w2b2_data_lib import build_w1b_top1_bars  # noqa: E402
from w2b2_exec_eval_lib import eval_fills_ew_and_slots, slice_metrics  # noqa: E402


def main() -> None:
    t0 = time.time()
    data = build_w1b_top1_bars("2026-12-10", "V1_PWL_STRICT", excl_924=True)
    cands = data["cands"]
    px = data["px"]
    dates = px["dates"]
    c300 = px["c300_c"]
    i1_full = int(px["T"]) - 1

    print(f"[Step0] Candidates={len(cands)}, has_5m={int(data['has_5m'].sum())} ({data['has_5m'].mean()*100:.2f}%)")
    print(f"[Step0] Volume unit check median amount/(vol*close)={data['vol_unit_med']:.6f}")
    print(f"[Step0] Date range: {cands['entry_date'].min()} .. {cands['entry_date'].max()}")

    # Exact parity check against W1_B trades_best.csv (09:25 open = bar 0 open * qr_raw)
    fill_bar = np.zeros(len(cands), dtype=np.int32)
    p_fill_qfq = data["op"][:, 0] * cands["qr_raw"].to_numpy(np.float64)
    res = eval_fills_ew_and_slots(px, cands, fill_bar, p_fill_qfq, "D3", -0.01, 80.0, 0, i1_full, excl_924=True)

    tb_ref = pd.read_csv(W1B_DIR / "trades_best.csv", dtype={"code6": str})
    tb_ref["code6"] = tb_ref["code6"].str.zfill(6)
    tr_ew1 = res["EW_Top1"][2]
    m_chk = tr_ew1.merge(tb_ref, on=["entry_date", "code6"], suffixes=("_w2", "_w1"))
    assert len(m_chk) == len(tb_ref) == 1422, f"Row mismatch {len(m_chk)} vs {len(tb_ref)}"
    max_ret_diff = float(np.max(np.abs(m_chk["ret_w2"] - m_chk["ret_w1"])))
    print(f"[Step0] 09:25 baseline parity vs trades_best.csv: n={len(m_chk)}, max|ret_diff|={max_ret_diff:.2e}")
    assert max_ret_diff < 1e-6, f"Parity diff too large: {max_ret_diff}"

    for port in ("EW_Top1", "2Slot", "Act_1S"):
        dr, hf, tr = res[port]
        mf = slice_metrics(dates, dr, hf, c300, tr, "2021-01-04", "2026-12-10", True)
        print(f"  FULL_EX924 {port:7s}: mult={mf['mult']:.4f}x, mdd={mf['mdd_pct']:.2f}%, n={mf['n']}, wr={mf['wr_pct']:.1f}%, ex3={mf['ex3_mult']:.4f}x")

    i0_26 = int(np.searchsorted(dates, "2026-01-01", side="left"))
    res26 = eval_fills_ew_and_slots(px, cands, fill_bar, p_fill_qfq, "D3", -0.01, 80.0, i0_26, i1_full, excl_924=True)
    for port in ("EW_Top1", "2Slot", "Act_1S"):
        dr, hf, tr = res26[port]
        mo = slice_metrics(dates[i0_26:], dr, hf, c300[i0_26:], tr, "2026-01-01", "2026-12-10", True)
        print(f"  OOS26_FULL {port:7s}: mult={mo['mult']:.4f}x, mdd={mo['mdd_pct']:.2f}%, n={mo['n']}, wr={mo['wr_pct']:.1f}%, ex3={mo['ex3_mult']:.4f}x")

    # Save fast local cache in w2_b2_paofu_5m/_cache/
    cache_dir = OUT_DIR / "_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    cands.to_parquet(cache_dir / "w2b2_cands_1422.parquet", index=False)
    np.savez(
        cache_dir / "w2b2_bars_1422.npz",
        hhmm=data["hhmm"], has_5m=data["has_5m"],
        op=data["op"], hi=data["hi"], lo=data["lo"], cl=data["cl"],
        vol=data["vol"], amt=data["amt"], cum_amt=data["cum_amt"], cum_vol=data["cum_vol"],
        vwap=data["vwap"], ret_cl=data["ret_cl"], ret_op=data["ret_op"],
        frac_is=data["frac_is"], proj_vol_ratio=data["proj_vol_ratio"],
    )
    print(f"[Step0] Cached w2b2_cands_1422.parquet & w2b2_bars_1422.npz in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
