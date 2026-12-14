import os, sys
assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
THIS = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS))
sys.path.insert(0, str(ROOT / "sim-portfolio/l51_factor_lab"))
sys.path.insert(0, str(ROOT / "sim-portfolio/backtests_astock2/l50_ground_up_20261209"))

import l51_lab_core as core  # noqa: E402
import l50_referee as ref  # noqa: E402
import stage4_l50_modules as s4a  # noqa: E402
import pit_returns_lib as prl  # noqa: E402


def build_exact_l52_base(df: pd.DataFrame, px: dict, cutoff: str) -> dict:
    """Exact L5.2 (L52_CORE_CLEAN) matching verify_l52_live_parity.py & L52_BASELINE_PARITY."""
    base = core.build_l51_base(df, px, cutoff)
    bun = base["bun"]
    l5_clean = s4a.apply_spec(df, bun, "L5_CORE_CLEAN")
    sc = l5_clean["sc"].copy()
    br = l5_clean["br"]
    dma20 = df["dist_ma20"].fillna(0.0).to_numpy(np.float64)
    old_pb = np.interp(dma20, [-0.015, 0.04, 0.12, 0.20], [14.0, 16.0, 8.0, 0.0])
    new_pb = np.where((dma20 >= -0.03) & (dma20 <= 0.08), 15.0, 0.0)
    is_pb = br == "PB"
    sc = np.where(is_pb & (sc > -1e8), sc - old_pb + new_pb, sc)
    sc_l52 = np.where((sc >= 95.0) & base["c6_mask"], -1e9, sc)
    return {**base, "sc_l52": sc_l52}


def inject_l52_time_b(
    base: dict, delta: np.ndarray | None = None,
    veto_mask: np.ndarray | None = None, branch_target: str = "ALL",
) -> np.ndarray:
    """Causal S+1 09:25 (Time Class B) injection directly onto exact L5.2 S 15:00 scores."""
    br = base["br"]
    sc0 = base["sc_l52"]
    m_br = (br != "ROT") & (br != "NONE") if branch_target == "ALL" else (br == branch_target)
    m_act = m_br & (sc0 > -1e8)
    d_vec = np.zeros(len(sc0), dtype=np.float64) if delta is None else np.nan_to_num(np.asarray(delta, dtype=np.float64), nan=0.0)
    v_vec = np.zeros(len(sc0), dtype=bool) if veto_mask is None else np.asarray(veto_mask, dtype=bool)
    return np.where(m_act, np.where(v_vec, -1e9, sc0 + d_vec), sc0)


def attach_tgb_theme_signals(df: pd.DataFrame, scores: pd.DataFrame, cal: list[str]) -> pd.DataFrame:
    """Align TGB target_buy_date=t (pub_dt <= t 09:25) strictly to L5.2 signal_date S=prev_trade_day(t)."""
    c2i = {d: i for i, d in enumerate(cal)}
    # Map L5.2 signal_date S -> next trading day buy_date t = cal[i+1]
    sig_to_buy = {cal[i]: cal[i + 1] for i in range(len(cal) - 1)}
    c2s = prl.build_stock_subtheme_map()

    # Pre-index TGB theme scores by (buy_date, sub_theme)
    sc_lu = {}
    day_k_lu = {}
    for r in scores.itertuples(index=False):
        day_k_lu[r.buy_date] = max(day_k_lu.get(r.buy_date, 0), int(r.day_n_kol))
        sc_lu[(r.buy_date, r.sub_theme)] = (
            r.g_raw, float(r.s_raw), r.g_reg_pit, float(r.s_reg_pit),
            r.g_th_pit, float(r.s_th_pit), int(r.n_att), int(r.n_fade),
        )

    prio = {"主攻": 4, "退潮避坑": 3, "分歧": 2, "轮动观察": 1, "低置信参考": 0, "未提": -1}
    n = len(df)
    out_cols = {
        "buy_date": np.empty(n, dtype=object), "day_n_kol": np.zeros(n, dtype=np.int16),
        "tgb_g_raw": np.full(n, "未提", dtype=object), "tgb_s_raw": np.zeros(n, dtype=np.float32),
        "tgb_g_reg": np.full(n, "未提", dtype=object), "tgb_s_reg": np.zeros(n, dtype=np.float32),
        "tgb_g_th": np.full(n, "未提", dtype=object), "tgb_s_th": np.zeros(n, dtype=np.float32),
        "tgb_any_att_raw": np.zeros(n, dtype=np.int8), "tgb_any_fade_raw": np.zeros(n, dtype=np.int8),
        "tgb_any_div_raw": np.zeros(n, dtype=np.int8),
        "tgb_any_att_th": np.zeros(n, dtype=np.int8), "tgb_any_fade_th": np.zeros(n, dtype=np.int8),
        "tgb_any_div_th": np.zeros(n, dtype=np.int8),
        "tgb_any_att_reg": np.zeros(n, dtype=np.int8), "tgb_any_fade_reg": np.zeros(n, dtype=np.int8),
        "tgb_any_div_reg": np.zeros(n, dtype=np.int8),
    }

    dts = df["date"].astype(str).tolist()
    c6s = df["code6"].astype(str).str.zfill(6).tolist()
    for i in range(n):
        bd = sig_to_buy.get(dts[i], "")
        out_cols["buy_date"][i] = bd
        dk = day_k_lu.get(bd, 0)
        out_cols["day_n_kol"][i] = dk
        if dk == 0:
            continue
        subs = c2s.get(c6s[i])
        if not subs:
            continue
        best_r, best_g, best_t = ("未提", 0.0), ("未提", 0.0), ("未提", 0.0)
        s_r_sum, s_g_sum, s_t_sum, cnt = 0.0, 0.0, 0.0, 0
        for st in subs:
            v = sc_lu.get((bd, st))
            if v is None:
                continue
            cnt += 1
            gr, sr, gg, sg, gt, stv, _, _ = v
            s_r_sum += sr; s_g_sum += sg; s_t_sum += stv
            if gr == "主攻": out_cols["tgb_any_att_raw"][i] = 1
            if gr == "退潮避坑": out_cols["tgb_any_fade_raw"][i] = 1
            if gr == "分歧": out_cols["tgb_any_div_raw"][i] = 1
            if gg == "主攻": out_cols["tgb_any_att_reg"][i] = 1
            if gg == "退潮避坑": out_cols["tgb_any_fade_reg"][i] = 1
            if gg == "分歧": out_cols["tgb_any_div_reg"][i] = 1
            if gt == "主攻": out_cols["tgb_any_att_th"][i] = 1
            if gt == "退潮避坑": out_cols["tgb_any_fade_th"][i] = 1
            if gt == "分歧": out_cols["tgb_any_div_th"][i] = 1
            if prio.get(gr, -1) > prio.get(best_r[0], -1): best_r = (gr, sr)
            if prio.get(gg, -1) > prio.get(best_g[0], -1): best_g = (gg, sg)
            if prio.get(gt, -1) > prio.get(best_t[0], -1): best_t = (gt, stv)
        if cnt:
            out_cols["tgb_g_raw"][i], out_cols["tgb_s_raw"][i] = best_r[0], s_r_sum / cnt
            out_cols["tgb_g_reg"][i], out_cols["tgb_s_reg"][i] = best_g[0], s_g_sum / cnt
            out_cols["tgb_g_th"][i], out_cols["tgb_s_th"][i] = best_t[0], s_t_sum / cnt

    return pd.DataFrame(out_cols, index=df.index)
