#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""w1c_builders.py — Strictly PIT Candidate Builders for RD068 Wave 1C."""
from __future__ import annotations

import os
import sys

for _k in (
    "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"
assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"

import gc
import importlib.util
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
DATA_DIR = ROOT / "sim-portfolio/data"
L50_DIR = ROOT / "sim-portfolio/backtests_astock2/l50_ground_up_20261209"
L51_DIR = ROOT / "sim-portfolio/l51_factor_lab"
RD061_DIR = ROOT / "sim-portfolio/backtests_astock2/rd061_tgb_theme_cross_audit_20261213"
RD062_DIR = ROOT / "sim-portfolio/backtests_astock2/rd062_mainline_master_l52_20261214"
RD064_DIR = ROOT / "sim-portfolio/backtests_astock2/rd064_wave_leader_engine_20261214"
RD067_DIR = ROOT / "sim-portfolio/backtests_astock2/rd067_l60_ground_up_rebuild_20261214"
MON_DIR = ROOT / "sim-portfolio/backtests_astock2/monster_19_grand_study_20261211/stage2_fullmarket_backtest"
RD068_DIR = ROOT / "sim-portfolio/backtests_astock2/rd068_grand_marathon_and_parity_20261214"

for _p in (str(L50_DIR), str(L51_DIR), str(RD061_DIR), str(RD062_DIR), str(RD064_DIR), str(RD068_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import l50_referee as ref  # noqa: E402
import w0_mother_panel_audit as w0m  # noqa: E402
import w1c_eval_lib as ev  # noqa: E402


def _load_mod(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_mkt_amt_map(cutoff: str) -> dict[str, float]:
    mr = pd.read_parquet(
        DATA_DIR / "feature_store/mainline_reflexivity_pit.parquet",
        columns=["trade_date", "mkt_amt_yi"],
        filters=[("trade_date", "<=", cutoff)],
    ).drop_duplicates("trade_date")
    mr["trade_date"] = mr["trade_date"].astype(str).str[:10]
    return dict(zip(mr["trade_date"], pd.to_numeric(mr["mkt_amt_yi"], errors="coerce").fillna(10000.0)))


def load_mother_panel_full(cutoff: str = ev.FULL_END) -> tuple[pd.DataFrame, dict[str, Any]]:
    df_m = pd.read_parquet(L50_DIR / "l50_master_panel_2021_2026.parquet")
    df_s = pd.read_parquet(L50_DIR / "l50_sanity_20261208.parquet")
    px = ref._get_px(cutoff)
    df_s_hyd = w0m.hydrate_sanity_l48(df_s, px, cutoff)
    df_all = pd.concat([df_m, df_s_hyd], ignore_index=True)
    df_all = df_all[df_all["date"].astype(str).str[:10] <= cutoff].sort_values(["date", "code6"], kind="mergesort").reset_index(drop=True)
    del df_m, df_s, df_s_hyd
    gc.collect()
    return df_all, px


def scores_to_l53_cands(
    df: pd.DataFrame, px: dict[str, Any], mkt_map: dict[str, float],
    sc_vec: np.ndarray, br_vec: np.ndarray, hd_vec: np.ndarray,
    tr_vec: np.ndarray, tie_vec: np.ndarray, veto_vec: np.ndarray | None,
    cutoff: str,
) -> pd.DataFrame:
    ds = df["date"].astype(str).str[:10].to_numpy()
    gap = df["t1_open_gap_pct"].to_numpy(np.float64)
    buy_ok = df["buyable_t1o"].to_numpy(np.int8) == 1
    veto = np.zeros(len(df), dtype=bool) if veto_vec is None else np.asarray(veto_vec, dtype=bool)
    m = np.isfinite(sc_vec) & (sc_vec >= 95.0) & buy_ok & (~veto) & (gap >= -2.0) & (gap <= 4.5) & (ds <= cutoff)
    if not m.any():
        return pd.DataFrame()
    out = pd.DataFrame({
        "sig_date": ds[m],
        "code6": df["code6"].astype(str).str.zfill(6).to_numpy()[m],
        "score": tr_vec[m].astype(np.float64) * 1000.0 + sc_vec[m],
        "tie": np.nan_to_num(tie_vec[m].astype(np.float64), nan=0.0),
        "hold_d": hd_vec[m].astype(np.int16),
        "exit_mode": "l52_trail",
        "branch": br_vec[m].astype(str),
        "mkt_yi": pd.Series(ds[m]).map(mkt_map).fillna(10000.0).to_numpy(np.float64),
    })
    return out
def build_l53_baseline_ctx(
    df_all: pd.DataFrame, px: dict[str, Any], mkt_map: dict[str, float], cutoff: str = ev.FULL_END,
) -> dict[str, Any]:
    bun53 = w0m.compute_l53_bundle(df_all, px, cutoff)
    b52 = bun53["b52"]
    l53_df = scores_to_l53_cands(
        bun53["df"], px, mkt_map, bun53["sc53_pol_hyb"], b52["br"],
        b52["hd"], b52["tr"], b52["tie"], b52["veto"], cutoff,
    )
    pool_df = ev._cand_df_to_pool(l53_df, px, cutoff)
    dates = px["dates"]
    i1_cut = int(np.searchsorted(dates, cutoff, side="right")) - 1
    i0 = int(np.searchsorted(dates, ev.IS_LO, side="left"))
    ent_set = set(pool_df["ent_ti"].tolist())
    all_ent_valid = {
        t for t in range(i0 + 1, i1_cut)
        if not (ev.CUTOFF_924_LO <= str(dates[t]) <= ev.CUTOFF_924_HI)
    }
    empty_ent_set = all_ent_valid - ent_set

    # Also compute Act_1S held days so we know exact idle days of L5.3 1-slot
    top1_df = pool_df.drop_duplicates("ent_ti", keep="first")
    cb80, cs80 = ev.calc_fee_rates(80.0)
    traces80 = {}
    for r in top1_df.itertuples(index=False):
        et, mj = int(r.ent_ti), int(r.j)
        ex_t, dr_t, net_t = ev.trace_trade_unified(px, mj, et, i1_cut, int(r.hold_d), "l52_trail", cb80, cs80)
        traces80[et] = (ex_t, dr_t, net_t, int(r.sig_ti))
    held_1s_ets, _ = ev._replay_1s_trades(traces80, dates, i0, i1_cut)
    idle_1s_ent_set = all_ent_valid - held_1s_ets
    return {
        "bun53": bun53, "l53_df": l53_df, "ent_set": ent_set,
        "empty_ent_set": empty_ent_set, "idle_1s_ent_set": idle_1s_ent_set,
    }


def build_rd067_inst_specs(cutoff: str = ev.FULL_END) -> tuple[dict[str, pd.DataFrame], pd.DataFrame, dict[str, np.ndarray]]:
    """Build RD067 L6_INST specs using semi-annual hold_pct_float_full (zero fund_cnt_qoq)."""
    inst02 = _load_mod("inst02_w1c", RD067_DIR / "02_l6_inst_engine.py")
    df_inst, _, _ = inst02.load_all_pit_data(cutoff)
    c = inst02.compute_inst_components(df_inst)
    core_hyb = c["hyg"] & c["amt5"] & c["u_inst_hyb"] & c["c_t12"] & c["elo_act"] & c["conv_core"] & c["rt12"] & c["tr_ex20_3"] & c["dual_dip"]
    core_inst = c["hyg"] & c["amt5"] & c["u_inst_only"] & c["c_t12"] & c["elo_act"] & c["conv_core"] & c["rt12"] & c["tr_ex20_3"] & c["dual_dip"]
    gap_ok = df_inst["t1_open_gap_pct"].between(-2.0, 4.5).to_numpy(bool)
    buy_ok = (df_inst["buyable_t1o"].to_numpy() == 1) & gap_ok
    ds = df_inst["date"].astype(str).str[:10].to_numpy()
    c6 = df_inst["code6"].astype(str).str.zfill(6).to_numpy()
    tie = df_inst["abps"].fillna(0.0).to_numpy(np.float64) * 1e-4
    mkt = c["mkt"]

    def _mk(msk: np.ndarray, hd: int, exm: str = "l52_trail") -> pd.DataFrame:
        m = msk & buy_ok & (ds <= cutoff)
        return pd.DataFrame({
            "sig_date": ds[m], "code6": c6[m], "score": c["sc_base"][m],
            "tie": tie[m], "hold_d": np.int16(hd), "exit_mode": exm, "mkt_yi": mkt[m],
        })

    specs = {
        "L6_INST_ONLY_13T_NC_15L": _mk(core_inst & c["no_crash"] & (mkt >= 13000.0), 15),
        "L6_INST_ONLY_17T_NC_15L": _mk(core_inst & c["no_crash"] & (mkt >= 17000.0), 15),
        "L6_INST_ONLY_17T_NC_20L": _mk(core_inst & c["no_crash"] & (mkt >= 17000.0), 20),
        "L6_INST_DUAL_13T_BETA_15L": _mk(core_hyb & c["beta_ok"] & (mkt >= 13000.0), 15),
        "L6_INST_DUAL_17T_BETA_15L": _mk(core_hyb & c["beta_ok"] & (mkt >= 17000.0), 15),
        "L6_INST_DUAL_17T_BETA_20L": _mk(core_hyb & c["beta_ok"] & (mkt >= 17000.0), 20),
        "L6_INST_ONLY_ALLMKT_15L": _mk(core_inst & c["no_crash"], 15),
    }
    return specs, df_inst, c


def build_rd067_youzi_specs(cutoff: str = ev.FULL_END) -> dict[str, pd.DataFrame]:
    """Build RD067 L6_YOUZI specs using semi-annual hold_pct_float_full (<20% / <15%)."""
    yz = pd.read_parquet(RD067_DIR / "l6_youzi_candidates_pit_5y.parquet")
    yz["sig_date"] = yz["date"].astype(str).str[:10]
    yz = yz[(yz["sig_date"] <= cutoff) & (yz["buyable_t1o"] == 1)].copy()

    def _mk(sub: pd.DataFrame, sc_col: str, hd: int, exm: str) -> pd.DataFrame:
        return pd.DataFrame({
            "sig_date": sub["sig_date"].to_numpy(),
            "code6": sub["code6"].astype(str).str.zfill(6).to_numpy(),
            "score": sub[sc_col].to_numpy(np.float64),
            "tie": np.zeros(len(sub), dtype=np.float64),
            "hold_d": np.int16(hd), "exit_mode": exm,
            "mkt_yi": sub["mkt_amt_t1_yi"].fillna(10000.0).to_numpy(np.float64),
        })

    m_pbc = yz["pass_yz_pb_core"] & yz["t1_open_gap_pct"].between(-2.5, 3.5)
    m_13_20 = yz["mkt_amt_t1_yi"].between(13000.0, 20000.0)
    m_hpf15 = yz["hold_pct_float_full"].fillna(99.0) < 15.0
    m_wide = yz["pass_yz_pb_wide"] & yz["t1_open_gap_pct"].between(-2.5, 3.5)
    m_ons = yz["pass_yz_onset_zsxq"] & yz["t1_open_gap_pct"].between(-3.0, 5.5)
    return {
        "L6_YOUZI_PBCORE_FT5": _mk(yz[m_pbc], "score_pb", 5, "fast_trail"),
        "L6_YOUZI_PBCORE_13_20T_FT5": _mk(yz[m_pbc & m_13_20], "score_pb", 5, "fast_trail"),
        "L6_YOUZI_PBCORE_HPF15_13_20T": _mk(yz[m_pbc & m_13_20 & m_hpf15], "score_pb", 5, "fast_trail"),
        "L6_YOUZI_PBCORE_H5": _mk(yz[m_pbc], "score_pb", 5, "close_n"),
        "L6_YOUZI_PBWIDE_H5": _mk(yz[m_wide], "score_pb", 5, "close_n"),
        "L6_YOUZI_ONSET_H5": _mk(yz[m_ons], "score_onset", 5, "close_n"),
        "L6_YOUZI_ONSET_13_20T_H5": _mk(yz[m_ons & m_13_20], "score_onset", 5, "close_n"),
    }
def build_rd067_spillover_specs(cutoff: str = ev.FULL_END) -> dict[str, pd.DataFrame]:
    """Build RD067 L6_SPILLOVER specs (ALL vs 1.3T..1.7T vs >=1.3T, A2 vs A1 vs A12)."""
    sp = pd.read_parquet(RD067_DIR / "l6_spillover_candidates_pit_5y.parquet")
    sp["sig_date"] = sp["date"].astype(str).str[:10]
    sp = sp[(sp["sig_date"] <= cutoff) & (sp["buyable_t1o"] == 1)].copy()
    mkt = sp["mkt_amt_t1_yi"].fillna(10000.0).to_numpy(np.float64)
    hpf = sp["hold_pct_float"].fillna(0.0).to_numpy(np.float64)
    m_13_17 = (mkt >= 13000.0) & (mkt < 17000.0)
    m_13_20 = (mkt >= 13000.0) & (mkt < 20000.0)
    m_hpf20 = hpf < 20.0

    def _mk(sub: pd.DataFrame, hd: int = 5, exm: str = "close_n") -> pd.DataFrame:
        return pd.DataFrame({
            "sig_date": sub["sig_date"].to_numpy(),
            "code6": sub["code6"].astype(str).str.zfill(6).to_numpy(),
            "score": sub["score"].to_numpy(np.float64),
            "tie": np.zeros(len(sub), dtype=np.float64),
            "hold_d": np.int16(hd), "exit_mode": exm,
            "mkt_yi": sub["mkt_amt_t1_yi"].fillna(10000.0).to_numpy(np.float64),
        })

    a2_bg = sp["pass_sp_a2_l2_bg"] == 1
    a1_bg = sp["pass_sp_a1_sw2l2_bg"] == 1
    return {
        "L6_SPILL_A2_BG_ALL": _mk(sp[a2_bg], 5, "close_n"),
        "L6_SPILL_A2_BG_13_17T": _mk(sp[a2_bg & m_13_17], 5, "close_n"),
        "L6_SPILL_A2_BG_13_17T_HPF": _mk(sp[a2_bg & m_13_17 & m_hpf20], 5, "close_n"),
        "L6_SPILL_A1_SW2L2_13_17T": _mk(sp[a1_bg & m_13_17], 5, "close_n"),
        "L6_SPILL_A12_DUAL_13_20T": _mk(sp[(a2_bg | a1_bg) & m_13_20 & m_hpf20], 5, "close_n"),
    }


def _attach_hpf_elo_to_df(df: pd.DataFrame, mkt_map: dict[str, float], cutoff: str) -> pd.DataFrame:
    """Attach strictly PIT semi-annual hold_pct_float_full and Wave-Elo rank=1 <= cutoff."""
    out = df.copy()
    out["_row"] = np.arange(len(out), dtype=np.int32)
    out["sig_dt"] = pd.to_datetime(out["date"].astype(str).str[:10])
    out["code6"] = out["code6"].astype(str).str.zfill(6)
    out["mkt_yi"] = out["date"].astype(str).str[:10].map(mkt_map).fillna(10000.0).to_numpy(np.float64)

    fh = pd.read_parquet(
        DATA_DIR / "a_fund_holdings_pit_2015_2026.parquet",
        columns=["code", "report_date", "pit_avail_date", "hold_pct_float"],
    )
    fh["code6"] = fh["code"].astype(str).str.zfill(6)
    fh["pit_avail_date"] = fh["pit_avail_date"].astype(str).str[:10]
    fh = fh[(fh["pit_avail_date"] <= cutoff) & (fh["report_date"].astype(str).str[5:7].isin(["06", "12"]))].copy()
    fh["hpf_full"] = pd.to_numeric(fh["hold_pct_float"], errors="coerce").fillna(0.0)
    fh["as_dt"] = pd.to_datetime(fh["pit_avail_date"])
    fh = fh.sort_values(["as_dt", "code6"], kind="mergesort").drop_duplicates(["as_dt", "code6"], keep="last")

    elo = pd.read_parquet(
        RD064_DIR / "stock_wave_elo_pit_5y.parquet",
        columns=["as_of_date", "snapshot_type", "code6", "stock_ml_rank", "core_tier", "wave_elo_score", "miss_streak", "defected_flag"],
        filters=[("as_of_date", "<=", cutoff)],
    )
    elo = elo[(elo["as_of_date"].astype(str).str[:10] <= cutoff) & (elo["stock_ml_rank"] == 1)].copy()
    elo["code6"] = elo["code6"].astype(str).str.zfill(6)
    elo["as_dt"] = pd.to_datetime(elo["as_of_date"].astype(str).str[:10])
    elo = elo.sort_values(["as_dt", "code6", "snapshot_type"], kind="mergesort").drop_duplicates(["as_dt", "code6"], keep="last")

    m1 = pd.merge_asof(
        out.sort_values(["sig_dt", "code6"], kind="mergesort"),
        fh[["as_dt", "code6", "hpf_full"]],
        left_on="sig_dt", right_on="as_dt", by="code6", direction="backward",
    )
    m2 = pd.merge_asof(
        m1.sort_values(["sig_dt", "code6"], kind="mergesort"),
        elo[["as_dt", "code6", "core_tier", "wave_elo_score", "miss_streak", "defected_flag"]],
        left_on="sig_dt", right_on="as_dt", by="code6", direction="backward", suffixes=("", "_e"),
    ).sort_values("_row", kind="mergesort").reset_index(drop=True)
    m2["hpf_full"] = m2["hpf_full"].fillna(0.0)
    m2["miss_streak"] = m2["miss_streak"].fillna(0.0)
    m2["defected_flag"] = m2["defected_flag"].astype("boolean").fillna(False).to_numpy(bool)
    m2["core_tier"] = m2["core_tier"].fillna("NONE").astype(str)
    return m2
def build_rd058_specs(mkt_map: dict[str, float], cutoff: str = ev.FULL_END) -> dict[str, pd.DataFrame]:
    """Reproduce RD058 TrackB (wave2_reignite) & TrackC (trend_scarcity) and test Era/WaveElo/HPF rescues."""
    if str(MON_DIR) not in sys.path:
        sys.path.insert(0, str(MON_DIR))
    import m_px_hub as mpx  # noqa: E402
    import m_pit_hub as mpit  # noqa: E402
    import m_track_specs as mts  # noqa: E402

    px_m = mpx.load_px_hub("2026-12-10", with_tech=True)
    pit_m = mpit.load_pit_mats("2026-12-10")
    i_end = int(np.searchsorted(px_m["dates"], cutoff, side="right"))
    dfs = mts.build_track_dfs(px_m, pit_m, i_end, cutoff)
    del px_m, pit_m
    gc.collect()

    out: dict[str, pd.DataFrame] = {}
    for tk, fn, cfg_k, hd_b, ex_b, hd_alt, ex_alt in [
        ("TB", mts.score_frozen_b, "TrackB", 25, "wave_ma10_h25", 10, "l52_trail"),
        ("TC", mts.score_frozen_c, "TrackC", 30, "thick_20_10_h30", 10, "l52_trail"),
    ]:
        raw_df = dfs[cfg_k]
        raw_df = raw_df[raw_df["date"].astype(str) <= cutoff].reset_index(drop=True)
        cfg = mts.DEFAULT_FROZEN_SPECS[cfg_k]
        m_pass, sc, tie = fn(raw_df, cfg)
        sub = raw_df.loc[m_pass].copy()
        sub["score"] = sc[m_pass]
        sub["tie"] = tie[m_pass]
        sub = _attach_hpf_elo_to_df(sub, mkt_map, cutoff)

        elo_ok = (sub["miss_streak"].to_numpy() < 2.0) & (~sub["defected_flag"].to_numpy(bool))
        t12_ok = sub["core_tier"].isin(["T1_双硬核核心", "T2_中军与新切活票"]).to_numpy(bool)
        hpf15 = sub["hpf_full"].to_numpy() < 15.0
        ge13t = sub["mkt_yi"].to_numpy() >= 13000.0
        b13_20 = (sub["mkt_yi"].to_numpy() >= 13000.0) & (sub["mkt_yi"].to_numpy() < 20000.0)

        def _mk(m_sub: np.ndarray, hd_v: int, ex_v: str) -> pd.DataFrame:
            s = sub.loc[m_sub]
            return pd.DataFrame({
                "sig_date": s["date"].astype(str).to_numpy(),
                "code6": s["code6"].astype(str).str.zfill(6).to_numpy(),
                "score": s["score"].to_numpy(np.float64),
                "tie": s["tie"].to_numpy(np.float64),
                "hold_d": np.int16(hd_v), "exit_mode": ex_v,
                "mkt_yi": s["mkt_yi"].to_numpy(np.float64),
            })

        all_m = np.ones(len(sub), dtype=bool)
        out[f"RD058_{tk}_BASE"] = _mk(all_m, hd_b, ex_b)
        out[f"RD058_{tk}_ERA13T"] = _mk(ge13t, hd_b, ex_b)
        out[f"RD058_{tk}_ELO_GUARD"] = _mk(elo_ok & t12_ok, hd_alt, ex_alt)
        out[f"RD058_{tk}_HPF15_ELO_13T"] = _mk(hpf15 & elo_ok & t12_ok & ge13t, hd_alt, ex_alt)
        out[f"RD058_{tk}_HPF15_ELO_13_20T"] = _mk(hpf15 & elo_ok & t12_ok & b13_20, 5, "fast_trail")
    return out


def build_rd061_tgb_l53_specs(
    df_all: pd.DataFrame, bun53: dict[str, Any], px: dict[str, Any],
    mkt_map: dict[str, float], cutoff: str = ev.FULL_END,
) -> dict[str, pd.DataFrame]:
    """Apply RD061 TGB theme cross-scores as filter/rerank directly onto L5.3 (L53_POL_HYB)."""
    import l52_tgb_bridge as brg  # noqa: E402
    import stage1_experiments as exp_lib  # noqa: E402

    scores = pd.read_parquet(RD061_DIR / "tgb_pit_theme_scores.parquet")
    mkt = pd.read_parquet(RD061_DIR / "mkt_daily_pit.parquet")
    cal = mkt["date"].astype(str).tolist()
    df_c = bun53["df"]
    tgb = brg.attach_tgb_theme_signals(df_c, scores, cal)
    b52 = bun53["b52"]
    sc53h = bun53["sc53_pol_hyb"]
    br = b52["br"]

    dk3 = tgb["day_n_kol"].to_numpy() >= 3
    m_th_fade = (tgb["tgb_any_fade_th"].to_numpy() == 1) & dk3
    m_reg_fade = (tgb["tgb_any_fade_reg"].to_numpy() == 1) & dk3
    m_th_att = (tgb["tgb_any_att_th"].to_numpy() == 1) & dk3
    m_raw_att = (tgb["tgb_any_att_raw"].to_numpy() == 1) & dk3
    m_th_div = (tgb["tgb_any_div_th"].to_numpy() == 1) & dk3

    def _apply(br_t: str, mode: str, dvec: np.ndarray | None, veto: np.ndarray | None) -> pd.DataFrame:
        m_br = (br != "ROT") & (br != "NONE") if br_t == "ALL" else ((br != "POL") & (br != "ROT") & (br != "NONE") if br_t == "NONPOL" else (br == br_t))
        sc_n = sc53h.copy()
        m_act = m_br & (sc53h >= 95.0)
        if mode == "rerank_only" and dvec is not None:
            sc_n = np.where(m_act, np.maximum(sc53h + dvec, 95.01), sc53h)
        elif mode == "veto" and veto is not None:
            sc_n = np.where(m_act & veto, -1e9, sc53h)
            sc_n = exp_lib.s4a._apply_npol_ge2(df_c, sc_n, br)
        elif mode == "passed_unclamp" and dvec is not None:
            sc_n = np.where(m_act, sc53h + dvec, sc53h)
            sc_n = exp_lib.s4a._apply_npol_ge2(df_c, sc_n, br)
        return scores_to_l53_cands(df_c, px, mkt_map, sc_n, br, b52["hd"], b52["tr"], b52["tie"], b52["veto"], cutoff)

    return {
        "TGB_TH_FADE_VETO_ALL": _apply("ALL", "veto", None, m_th_fade),
        "TGB_TH_FADE_VETO_NONPOL": _apply("NONPOL", "veto", None, m_th_fade),
        "TGB_TH_FADE_PEN6_ALL": _apply("ALL", "rerank_only", np.where(m_th_fade, -6.0, 0.0), None),
        "TGB_REG_FADE_VETO_ALL": _apply("ALL", "veto", None, m_reg_fade),
        "TGB_TH_ATT_PLUS4_ALL": _apply("ALL", "rerank_only", np.where(m_th_att, 4.0, 0.0), None),
        "TGB_TH_ATT_MINUS4_ALL": _apply("ALL", "rerank_only", np.where(m_th_att, -4.0, 0.0), None),
        "TGB_RAW_ATT_PLUS4_ALL": _apply("ALL", "rerank_only", np.where(m_raw_att, 4.0, 0.0), None),
        "TGB_TH_DIV_PLUS4_ALL": _apply("ALL", "rerank_only", np.where(m_th_div, 4.0, 0.0), None),
    }
def build_l50_fillers_specs(
    df_all: pd.DataFrame, px: dict[str, Any], mkt_map: dict[str, float], cutoff: str = ev.FULL_END,
) -> dict[str, pd.DataFrame]:
    """Build all Stage 4 orthogonal fillers (F1..F4) on unified 2021-2026-12-08 mother panel."""
    s4f = _load_mod("s4_fillers_w1c", L50_DIR / "stage4_orthogonal_fillers.py")
    p4_stats = s4f.fit_4peak_train_stats(df_all)
    i1_cut = int(np.searchsorted(px["dates"], cutoff, side="right")) - 1
    df_f, all_specs, _ = s4f.build_stage4_specs(df_all, px, i1_cut, p4_stats, cutoff)

    filler_keys = [
        ("F1_20CM_INST_D3_SW", 3, "close_n"),
        ("F1_20CM_INST_D4_UNCAP", 4, "close_n"),
        ("F1_20CM_INST_D3_SWITCH", 3, "close_n"),
        ("F2_TAPE_PROMPT_D5", 5, "close_n"),
        ("F2_TAPE_EWDD20_D5", 5, "close_n"),
        ("F3_GROWTH_ROT_PROMPT", 8, "l52_trail"),
        ("F3_GROWTH_ROT_REBUILT", 8, "l52_trail"),
        ("F3_L48_ROT_NOBAN11", 8, "l52_trail"),
        ("F4_LOW_BASE_ZT_STRICT", 10, "l52_trail"),
        ("F4_PEAK2_ZT", 10, "l52_trail"),
    ]
    ds = df_f["date"].astype(str).str[:10].to_numpy()
    c6 = df_f["code6"].astype(str).str.zfill(6).to_numpy()
    gap = df_f["t1_open_gap_pct"].to_numpy(np.float64)
    buy_ok = df_f["buyable_t1o"].to_numpy(np.int8) == 1
    mkt_v = pd.Series(ds).map(mkt_map).fillna(10000.0).to_numpy(np.float64)

    out: dict[str, pd.DataFrame] = {}
    for fk, hd_v, exm in filler_keys:
        sp = all_specs[fk]
        sc = np.asarray(sp["sc"], dtype=np.float64)
        veto = np.zeros(len(df_f), dtype=bool) if sp["veto"] is None else np.asarray(sp["veto"], dtype=bool)
        tie = np.zeros(len(df_f), dtype=np.float64) if sp["tie"] is None else np.nan_to_num(np.asarray(sp["tie"], dtype=np.float64), nan=0.0)
        m = np.isfinite(sc) & (sc >= 95.0) & buy_ok & (~veto) & (gap >= sp["slo"]) & (gap <= sp["shi"]) & (ds <= cutoff)
        out[fk] = pd.DataFrame({
            "sig_date": ds[m], "code6": c6[m], "score": sc[m], "tie": tie[m],
            "hold_d": np.int16(hd_v), "exit_mode": exm, "mkt_yi": mkt_v[m],
        })
    return out


def build_rd064_awh_l53_specs(
    bun53: dict[str, Any], px: dict[str, Any], mkt_map: dict[str, float], cutoff: str = ev.FULL_END,
) -> dict[str, pd.DataFrame]:
    """Evaluate RD064 anti-whitehorse midcap rerank (1.3T..2.0T & HPF) directly on L5.3."""
    import stage1_experiments as exp_lib  # noqa: E402

    df_c = bun53["df"]
    b52 = bun53["b52"]
    sc53h = bun53["sc53_pol_hyb"]
    br = b52["br"]

    awh = pd.read_parquet(
        RD064_DIR / "anti_whitehorse_score_pit_5y.parquet",
        columns=["date", "code6", "anti_whitehorse_youzi_score", "real_turn_20d", "dd120"],
        filters=[("date", "<=", cutoff)],
    )
    awh["date"] = awh["date"].astype(str).str[:10]
    awh["code6"] = awh["code6"].astype(str).str.zfill(6)
    awh = awh.drop_duplicates(["date", "code6"])

    idx_df = pd.DataFrame({
        "_row": np.arange(len(df_c), dtype=np.int32),
        "date": df_c["date"].astype(str).str[:10].to_numpy(),
        "code6": df_c["code6"].astype(str).str.zfill(6).to_numpy(),
    })
    m_awh = idx_df.merge(awh, on=["date", "code6"], how="left").sort_values("_row", kind="mergesort").reset_index(drop=True)
    m_awh = _attach_hpf_elo_to_df(m_awh, mkt_map, cutoff)

    awh_sc = pd.to_numeric(m_awh["anti_whitehorse_youzi_score"], errors="coerce").fillna(50.0).to_numpy(np.float64)
    hpf = m_awh["hpf_full"].to_numpy(np.float64)
    rt20 = pd.to_numeric(m_awh["real_turn_20d"], errors="coerce").fillna(df_c["real_turn_20d"].fillna(5.0)).to_numpy(np.float64)
    dd120 = pd.to_numeric(m_awh["dd120"], errors="coerce").fillna(df_c["dd120"].fillna(-15.0)).to_numpy(np.float64)
    mkt = m_awh["mkt_yi"].to_numpy(np.float64)

    u_awh = np.interp(awh_sc, [35.0, 52.0, 68.0, 82.0], [-0.8, 0.0, 0.6, 1.0])
    # Semi-annual hold_pct_float-based anti-whitehorse midcap preference
    u_hpf = 0.60 * np.interp(hpf, [1.0, 5.0, 15.0, 30.0], [1.0, 0.5, -0.3, -1.0]) + 0.25 * np.interp(rt20, [2.0, 6.0, 12.0, 20.0], [-0.2, 0.8, 0.4, -0.8]) + 0.15 * np.interp(dd120, [-0.40, -0.20, -0.05], [0.8, 0.2, -0.4])

    m_13_20 = (mkt >= 13000.0) & (mkt < 20000.0)
    m_ge13 = mkt >= 13000.0

    def _apply(br_t: str, mode: str, dvec: np.ndarray) -> pd.DataFrame:
        m_br = (br != "ROT") & (br != "NONE") if br_t == "ALL" else ((br != "POL") & (br != "ROT") & (br != "NONE"))
        m_act = m_br & (sc53h >= 95.0)
        if mode == "rerank_only":
            sc_n = np.where(m_act, np.maximum(sc53h + dvec, 95.01), sc53h)
        else:
            sc_n = np.where(m_act, sc53h + dvec, sc53h)
            sc_n = exp_lib.s4a._apply_npol_ge2(df_c, sc_n, br)
        return scores_to_l53_cands(df_c, px, mkt_map, sc_n, br, b52["hd"], b52["tr"], b52["tie"], b52["veto"], cutoff)

    return {
        "RD064_AWH_RE_W8_13_20T_ALL": _apply("ALL", "rerank_only", np.where(m_13_20, u_awh * 8.0, 0.0)),
        "RD064_AWH_RE_W8_13_20T_NONPOL": _apply("NONPOL", "rerank_only", np.where(m_13_20, u_awh * 8.0, 0.0)),
        "RD064_AWH_PA_W8_13_20T_ALL": _apply("ALL", "passed_unclamp", np.where(m_13_20, u_awh * 8.0, 0.0)),
        "RD064_AWH_RE_W4_13_20T_ALL": _apply("ALL", "rerank_only", np.where(m_13_20, u_awh * 4.0, 0.0)),
        "RD064_AWH_RE_W8_GE13T_ALL": _apply("ALL", "rerank_only", np.where(m_ge13, u_awh * 8.0, 0.0)),
        "RD064_HPF_RE_W8_13_20T_ALL": _apply("ALL", "rerank_only", np.where(m_13_20, u_hpf * 8.0, 0.0)),
    }
