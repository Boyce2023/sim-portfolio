# -*- coding: utf-8 -*-
"""astock_mac.emitter_sell — 卖单参数装配、V23.2 卖点深化、除权校准与 V25.3 三轨卖单微结构。"""
from __future__ import annotations

import datetime
import json
import math
from pathlib import Path
import sys
import urllib.request

from cn_trading_calendar import prev_cn_trading_day
import fast_shadow_4piece_today as sh21

from astock_mac.common import (
    fetch_tencent_pre_close as _fetch_tencent_pre_close,
    index_portfolio_positions as _index_portfolio_positions,
    load_json_tolerant,
    lookup_prev_close_pit as _lookup_prev_close_table1,
    lookup_prev_ret_pit as _lookup_prev_ret_safe,
    now_cst,
    to_qmt_code,
)
from astock_mac.emitter_config import (
    ABN12_ACTIVE_POS_PATH,
    CACHE_1TO2_PATH,
    CACHE_3TO4_PATH,
    DULI4B_ACTIVE_POS_PATH,
    DULI_KAYIDONG_ACTIVE_POS_PATH,
    FEATURE_TABLE1_PATH,
    IDX_5Y_CACHE_PATH,
    PROD_SIGNAL_PATH,
    RANGLU_20CM_STRATEGIES,
    RD049_IDX_CACHE_PATH,
    RETIRED_STRATEGIES,
    SIM_DIR,
    STRAT_ID_MAP,
    TIER2_ABN_STRATEGIES,
    TIER2_DULI4B_STRATEGIES,
    TOMORROW_SELL_PLAN_PATH,
    V232_SELL_BOOL_KEYS,
    V232_SELL_FLOAT_KEYS,
    V232_SELL_INT_KEYS,
    V232_SELL_KEYS_20CM,
    V232_SELL_KEYS_2TO3,
    V232_SELL_KEYS_3TO4,
    _em,
    default_sell_params,
)

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance imported!"


def _compute_3to4_risk7_safe(c6: str, trade_date: str, buy_date: str = "") -> tuple[int, str]:
    """Fast PIT+local computation of s_3to4 7-factor risk count; conservative fallback=1 on missing data."""
    c6 = str(c6 or "").split(".")[0].zfill(6)
    try:
        if not _em('FEATURE_TABLE1_PATH', FEATURE_TABLE1_PATH).exists():
            return 1, "default_conservative_fallback(missing_table1)"
        import pandas as pd
        import pyarrow.parquet as pq
        ts_td = pd.Timestamp(trade_date)
        if pd.isna(ts_td):
            return 1, "default_conservative_fallback(invalid_trade_date)"
        t_cut = (ts_td - pd.Timedelta(days=45)).strftime("%Y-%m-%d")
        cols = [
            "date", "code6", "mkt", "is_st", "streak", "is_zt", "ret",
            "amt_yi", "lhb_inst_net_yi", "reg_letter_10d", "zdjk_active", "halt_10d",
        ]
        tbl = pq.read_table(
            _em('FEATURE_TABLE1_PATH', FEATURE_TABLE1_PATH),
            columns=cols,
            filters=[("date", ">=", t_cut), ("date", "<", trade_date)],
        )
        df = tbl.to_pandas()
        if df.empty:
            return 1, "default_conservative_fallback(empty_table1_window)"
        d_prev = str(df["date"].max())
        gap_days = (pd.Timestamp(trade_date) - pd.Timestamp(d_prev)).days
        if gap_days > 10:
            return 1, f"default_conservative_fallback(stale_table1:{d_prev})"
        sub_c = df[df["code6"] == c6].sort_values("date")
        if sub_c.empty or str(sub_c.iloc[-1]["date"]) != d_prev:
            return 1, f"default_conservative_fallback(missing_{c6}_on_{d_prev})"

        row_prev = sub_c.iloc[-1]
        hits = []
        degraded: list[str] = []

        # f1: 主概念动态 Elo >= 135 (strictly date-aligned with d_prev)
        f1 = False
        try:
            if _em('CACHE_1TO2_PATH', CACHE_1TO2_PATH).exists():
                c1 = json.loads(_em('CACHE_1TO2_PATH', CACHE_1TO2_PATH).read_text(encoding="utf-8"))
                if str(c1.get("d1_date") or "") == d_prev:
                    tb_map = {tb["plate"]: float(tb["elo"]) for tb in (c1.get("theme_board") or []) if tb.get("plate") and tb.get("elo") is not None}
                    plate_nm = ""
                    if _em('CACHE_3TO4_PATH', CACHE_3TO4_PATH).exists():
                        c3 = json.loads(_em('CACHE_3TO4_PATH', CACHE_3TO4_PATH).read_text(encoding="utf-8"))
                        if str(c3.get("d3_date") or "") == d_prev:
                            for cand in (c3.get("candidates") or []):
                                if str(cand.get("code", "")).zfill(6) == c6:
                                    plate_nm = str(cand.get("plate") or "")
                                    break
                    if plate_nm and tb_map.get(plate_nm, 100.0) >= 135.0:
                        f1 = True
        except Exception as exc_f1:
            degraded.append(f"f1_elo_err:{type(exc_f1).__name__}")
            print(f"[WARN_3TO4_RISK7_F1] {c6} {d_prev}: {type(exc_f1).__name__}:{exc_f1}", file=sys.stderr)
        if f1:
            hits.append("f1_elo")

        # f2 & f4: 龙虎榜机构卖出>2000万 / 一日游买入 (aligned with fast_3to4_today RE_DAY_SURF_V41 & TRADE_ID dedup)
        f2, f4 = False, False
        try:
            inst_net_yi = row_prev.get("lhb_inst_net_yi")
            if pd.notna(inst_net_yi) and float(inst_net_yi) < -0.20:
                f2 = True
            lhb_buy_p = _em('SIM_DIR', SIM_DIR) / "backtest/2026-10-20-lhasa/lhb_buy.parquet"
            lhb_sell_p = _em('SIM_DIR', SIM_DIR) / "backtest/2026-10-20-lhasa/lhb_sell.parquet"
            if lhb_buy_p.exists() and lhb_sell_p.exists():
                import re
                import pyarrow.dataset as ds
                from collections import Counter, defaultdict
                re_surf = re.compile(
                    r"(?:杭州上塘路|宜昌沿江大道|宜昌珍珠路|国泰.*宜昌|佛山绿景路|佛山季华六路|佛山季华五路|"
                    r"佛山.*路|江阴.*营业部|东吴证券.*苏州|华泰证券.*苏州|国盛.*苏南|苏南分公司|开源.*西安西大街)"
                )
                re_cat_exp = re.compile(r"(?:10个交易日|30个交易日|严重异常)")
                cat_names = {"自然人", "中小投资者", "其他自然人", "机构投资者", "深股通投资者", "沪股通投资者", "机构", "沪股通", "深股通", "投资者分类"}
                lhb_cols = ["TRADE_DATE", "SECURITY_CODE", "OPERATEDEPT_NAME", "BUY", "SELL", "EXPLANATION", "TRADE_ID"]
                flt_lhb = (ds.field("TRADE_DATE") >= d_prev) & (ds.field("TRADE_DATE") <= f"{d_prev} 99") & (ds.field("SECURITY_CODE") == c6)
                b_df = ds.dataset(lhb_buy_p, format="parquet").scanner(columns=lhb_cols, filter=flt_lhb).to_table().to_pandas()
                s_df = ds.dataset(lhb_sell_p, format="parquet").scanner(columns=lhb_cols, filter=flt_lhb).to_table().to_pandas()
                b_by_tid, meta_tid, buy_counter = defaultdict(list), {}, Counter()
                for r in b_df.itertuples(index=False):
                    exp_s, dept_s = str(r.EXPLANATION or ""), str(r.OPERATEDEPT_NAME or "").strip()
                    if re_cat_exp.search(exp_s) or dept_s in cat_names:
                        continue
                    tid_s = str(r.TRADE_ID or "")
                    bf, sf = float(r.BUY or 0.0), float(r.SELL or 0.0)
                    buy_counter[(tid_s, dept_s, round(bf, 2), round(sf, 2))] += 1
                    b_by_tid[tid_s].append((dept_s, bf, sf))
                    cur = meta_tid.get(tid_s)
                    if cur is None:
                        meta_tid[tid_s] = ["连续" in exp_s, bf + sf]
                    else:
                        cur[1] += bf + sf
                merged_tid = defaultdict(list, {k: list(v) for k, v in b_by_tid.items()})
                for r in s_df.itertuples(index=False):
                    exp_s, dept_s = str(r.EXPLANATION or ""), str(r.OPERATEDEPT_NAME or "").strip()
                    if re_cat_exp.search(exp_s) or dept_s in cat_names:
                        continue
                    tid_s = str(r.TRADE_ID or "")
                    bf, sf = float(r.BUY or 0.0), float(r.SELL or 0.0)
                    key = (tid_s, dept_s, round(bf, 2), round(sf, 2))
                    if buy_counter[key] > 0:
                        buy_counter[key] -= 1
                        continue
                    merged_tid[tid_s].append((dept_s, bf, sf))
                    cur = meta_tid.get(tid_s)
                    if cur is None:
                        meta_tid[tid_s] = ["连续" in exp_s, bf + sf]
                    else:
                        cur[1] += bf + sf
                if meta_tid:
                    best_tid = min(meta_tid.items(), key=lambda kv: (1 if kv[1][0] else 0, -kv[1][1], kv[0]))[0]
                    chosen = merged_tid[best_tid]
                    b_only = b_by_tid.get(best_tid, [])
                    inst_sell = sum(s for nm, _, s in chosen if "机构专用" in nm)
                    inst_buy = sum(b for nm, b, _ in chosen if "机构专用" in nm)
                    if inst_sell > 2e7 or (inst_sell - inst_buy) > 2e7:
                        f2 = True
                    b_seats = [nm for nm, b, _ in (b_only or chosen) if b > 0]
                    if any(re_surf.search(nm) for nm in b_seats):
                        f4 = True
        except Exception as exc_lhb:
            degraded.append(f"f2f4_lhb_err:{type(exc_lhb).__name__}")
            print(f"[WARN_3TO4_RISK7_LHB] {c6} {d_prev}: {type(exc_lhb).__name__}:{exc_lhb}", file=sys.stderr)
        if f2:
            hits.append("f2_inst_sell")
        if f4:
            hits.append("f4_daysurf")

        # f3: 昨成交额 > 5日均量 3.5 倍
        f3 = False
        if len(sub_c) >= 3 and pd.notna(row_prev["amt_yi"]):
            amt_prev = float(row_prev["amt_yi"])
            ma5_raw = sub_c.iloc[-6:-1]["amt_yi"].mean()
            ma5_amt = float(ma5_raw) if pd.notna(ma5_raw) else 0.0
            if ma5_amt > 0.0 and amt_prev / ma5_amt > 3.5:
                f3 = True
        if f3:
            hits.append("f3_vol35x")

        # f5: 新增个股监管函 / 重点监控 / 停牌核查
        f5 = bool(
            int(row_prev.get("reg_letter_10d") or 0) > 0
            or int(row_prev.get("halt_10d") or 0) > 0
            or bool(row_prev.get("zdjk_active"))
        )
        if f5:
            hits.append("f5_reg")

        # f6: 沪深300昨跌 >= 2% 或 5日跌 >= 2.5%
        f6 = False
        try:
            csi_pts = []
            for cp in (_em('RD049_IDX_CACHE_PATH', RD049_IDX_CACHE_PATH), _em('IDX_5Y_CACHE_PATH', IDX_5Y_CACHE_PATH)):
                if cp.exists():
                    obj = json.loads(cp.read_text(encoding="utf-8"))
                    m300 = obj.get("sh000300") or {}
                    if isinstance(m300, dict) and m300:
                        csi_pts = sorted((str(k)[:10], float(v)) for k, v in m300.items() if str(k)[:10] <= d_prev)
                        if len(csi_pts) >= 6:
                            break
            if len(csi_pts) >= 6:
                c1d = csi_pts[-1][1] / csi_pts[-2][1] - 1.0
                c5d = csi_pts[-1][1] / csi_pts[-6][1] - 1.0
                if c1d <= -0.020 or c5d <= -0.025:
                    f6 = True
        except Exception as exc_f6:
            degraded.append(f"f6_csi300_err:{type(exc_f6).__name__}")
            print(f"[WARN_3TO4_RISK7_F6] {c6} {d_prev}: {type(exc_f6).__name__}:{exc_f6}", file=sys.stderr)
        if f6:
            hits.append("f6_csi300")

        # f7: 近10日4板+断板反包率 < 20%
        f7 = False
        df_10 = df[df["mkt"].isin(["SH10", "SZ10"]) & (~df["is_st"])].sort_values(["code6", "date"]).copy()
        if not df_10.empty:
            df_10["prev_streak"] = df_10.groupby("code6")["streak"].shift(1).fillna(0).astype(int)
            prev_brk = set()
            reb_hist = []
            for _, grp in df_10.groupby("date", sort=True):
                if prev_brk:
                    sub_r = grp[grp["code6"].isin(prev_brk)]
                    reb_hist.append((int((sub_r["ret"] > 0).sum()), len(prev_brk)))
                else:
                    reb_hist.append((0, 0))
                prev_brk = set(grp[(grp["prev_streak"] >= 4) & (~grp["is_zt"])]["code6"].tolist())
            w10 = reb_hist[-10:]
            reb_n, reb_d = sum(x[0] for x in w10), sum(x[1] for x in w10)
            if (reb_n / max(1, reb_d)) < 0.20:
                f7 = True
        if f7:
            hits.append("f7_reb_lt20")

        cnt = len(hits)
        deg_s = f",degraded={';'.join(degraded)}" if degraded else ""
        src_desc = f"computed_3to4_risk7(d_prev={d_prev},hit={cnt}/7:{','.join(hits) or 'none'}{deg_s})"
        return cnt, src_desc
    except Exception as exc:
        return 1, f"default_conservative_fallback(risk7_err:{type(exc).__name__})"


def _compute_2to3_status_safe(c6: str, trade_date: str, buy_date: str = "") -> tuple[bool, int, str]:
    """Compute (buy_day_sealed, hold_day, source) from Table 1; conservative fallback=(False, 1) on miss."""
    c6 = str(c6 or "").split(".")[0].zfill(6)
    try:
        if not _em('FEATURE_TABLE1_PATH', FEATURE_TABLE1_PATH).exists():
            return False, 1, "default_conservative_fallback(missing_table1)"
        import pandas as pd
        import pyarrow.parquet as pq
        ts_td = pd.Timestamp(trade_date)
        if pd.isna(ts_td):
            return False, 1, "default_conservative_fallback(invalid_trade_date)"
        t_cut = (ts_td - pd.Timedelta(days=30)).strftime("%Y-%m-%d")
        tbl = pq.read_table(
            _em('FEATURE_TABLE1_PATH', FEATURE_TABLE1_PATH),
            columns=["date", "code6", "is_zt"],
            filters=[("date", ">=", t_cut), ("date", "<", trade_date), ("code6", "==", c6)],
        )
        df = tbl.to_pandas().sort_values("date")
        if df.empty:
            return False, 1, f"default_conservative_fallback(missing_{c6}_bars)"
        d_prev = str(df.iloc[-1]["date"])
        if (pd.Timestamp(trade_date) - pd.Timestamp(d_prev)).days > 10:
            return False, 1, f"default_conservative_fallback(stale_bar:{d_prev})"
        b_dt = str(buy_date or "").strip()[:10]
        if b_dt and b_dt < trade_date:
            match_b = df[df["date"] == b_dt]
            if not match_b.empty:
                sealed = bool(match_b.iloc[-1]["is_zt"])
                hday = int((df["date"] > b_dt).sum()) + 1
                return sealed, max(1, hday), f"computed_from_pit_buy_date({b_dt}:sealed={sealed},hold_day={max(1, hday)})"
        sealed_prev = bool(df.iloc[-1]["is_zt"])
        return sealed_prev, 1, f"computed_from_pit_prev_bar({d_prev}:is_zt={sealed_prev})"
    except Exception as exc:
        return False, 1, f"default_conservative_fallback(2to3_err:{type(exc).__name__})"


def _coerce_sell_field(key: str, val):
    if key in ("SELL_OPEN_DELAY_SEC", "SELL_CHASE_STEP_SEC", "SELL_HARD_FLOOR_SEC"):
        if isinstance(val, bool):
            raise ValueError(f"{key} expects int, got bool")
        return int(val)
    if key == "SELL_LINKED_BO_WARN_PCT":
        if isinstance(val, bool):
            raise ValueError(f"{key} expects float, got bool")
        fv = float(val)
        if not math.isfinite(fv):
            raise ValueError(f"{key} non-finite float")
        return fv
    if key == "SELL_OPEN_INIT_LEVEL":
        return str(val).strip().lower()
    if key in V232_SELL_BOOL_KEYS:
        if isinstance(val, bool):
            return val
        if isinstance(val, str):
            return val.strip().lower() in ("1", "true", "yes", "y", "on")
        return bool(val)
    if key in V232_SELL_INT_KEYS:
        if isinstance(val, bool):
            raise ValueError(f"{key} expects int, got bool")
        return int(val)
    if key in V232_SELL_FLOAT_KEYS:
        if isinstance(val, bool):
            raise ValueError(f"{key} expects float, got bool")
        fv = float(val)
        if not math.isfinite(fv):
            raise ValueError(f"{key} non-finite float")
        return fv
    return val


def _apply_v232_sell_fields(
    sell: dict,
    strategy_id: str,
    code_qmt: str,
    trade_date: str,
    explicit_keys: set[str],
    buy_date: str = "",
    prev_ret_hint: float | None = None,
    sell_meta: dict | None = None,
    raw_plan: dict | None = None,
) -> dict[str, str]:
    """Populate & validate V23.2 isolated sell fields with explicit source tracking."""
    sid = STRAT_ID_MAP.get(str(strategy_id or "").strip(), str(strategy_id or "").strip())
    sources: dict[str, str] = {}
    all_v232 = V232_SELL_KEYS_3TO4 + V232_SELL_KEYS_20CM + V232_SELL_KEYS_2TO3
    for k in all_v232:
        sources[k] = "tomorrow_sell_plan" if k in explicit_keys else "default_inactive"

    if not code_qmt:
        return sources

    plan_dict = raw_plan if isinstance(raw_plan, dict) else {}
    plan_src = plan_dict.get("sell") if isinstance(plan_dict.get("sell"), dict) else plan_dict
    meta_dict = sell_meta if isinstance(sell_meta, dict) else {}

    if sid == "s_3to4":
        for k in V232_SELL_KEYS_3TO4:
            if k not in explicit_keys:
                sources[k] = "v232_3to4_rule_default"
        if "SELL_3TO4_RISK7_CNT" not in explicit_keys:
            r7, r7_src = _compute_3to4_risk7_safe(code_qmt, trade_date, buy_date=buy_date)
            sell["SELL_3TO4_RISK7_CNT"] = int(r7)
            sources["SELL_3TO4_RISK7_CNT"] = r7_src
        if "SELL_GUARD_FLOOR_PCT" not in explicit_keys:
            sell["SELL_GUARD_FLOOR_PCT"] = 8.0 if int(sell.get("SELL_3TO4_RISK7_CNT", 0)) >= 1 else 6.5
    elif sid in ("s_20cm", "s_20cm_l4_v11"):
        for k in V232_SELL_KEYS_20CM:
            if k not in explicit_keys:
                sources[k] = "v232_20cm_l4_v11_default"
    elif sid in ("s_20cm_l2_inst", "s_20cm_l1_lowopen"):
        if "SELL_V232_20CM_ENABLED" not in explicit_keys:
            is_l1_deep = False
            if sid == "s_20cm_l1_lowopen":
                ex_sp = (
                    plan_src.get("exit_spec")
                    or plan_dict.get("exit_spec")
                    or meta_dict.get("exit_spec")
                    or {}
                )
                if isinstance(ex_sp, dict) and bool(ex_sp.get("SELL_V232_20CM_ENABLED")):
                    is_l1_deep = True
                elif str(plan_src.get("exit_tree") or plan_dict.get("exit_tree") or meta_dict.get("exit_tree") or "") == "v11_4branch_keepzt_yield":
                    is_l1_deep = True
                elif bool(plan_src.get("is_l1_deep") or plan_dict.get("is_l1_deep") or meta_dict.get("is_l1_deep")):
                    is_l1_deep = True
                else:
                    op_h = plan_src.get("buy_open_ret", plan_src.get("open_ret", plan_dict.get("buy_open_ret", plan_dict.get("open_ret", meta_dict.get("open_ret")))))
                    if op_h is not None:
                        try:
                            op_hf = float(op_h)
                            if -0.10 <= op_hf <= -0.03:
                                is_l1_deep = True
                        except Exception as exc_op:
                            print(f"[WARN_L1_OPEN_RET] {code_qmt}: invalid open_ret={op_h!r} ({type(exc_op).__name__})", file=sys.stderr)
            if is_l1_deep:
                sell["SELL_V232_20CM_ENABLED"] = True
                for k in V232_SELL_KEYS_20CM:
                    if k not in explicit_keys:
                        sources[k] = "s_20cm_l1_lowopen_deep_v11_4branch"
            else:
                sell["SELL_V232_20CM_ENABLED"] = False
                sources["SELL_V232_20CM_ENABLED"] = f"{sid}_t1_simple2_default"
        # S6.0 L2_WEAK_OPEN_M30: s_20cm_l2_inst D0 non-ZT -> D1 open <= -3.0% immediate 09:30 cut
        if sid == "s_20cm_l2_inst" and ("SELL_0925_CUT_BELOW" not in explicit_keys):
            pr_l2 = prev_ret_hint if prev_ret_hint is not None else _em('_lookup_prev_ret_safe', _lookup_prev_ret_safe)(code_qmt, trade_date)
            pre_c_l2 = float(sell.get("SELL_PRE_CLOSE") or 0.0)
            if pre_c_l2 <= 0.0:
                pre_c_l2 = _em('_lookup_prev_close_table1', _lookup_prev_close_table1)(code_qmt, trade_date)
                if pre_c_l2 > 0.0:
                    sell["SELL_PRE_CLOSE"] = pre_c_l2
            if (pr_l2 is not None) and (float(pr_l2) < 0.195) and (pre_c_l2 > 0.0):
                sell["SELL_0925_CUT_BELOW"] = round(pre_c_l2 * 0.97, 2)
                sources["SELL_0925_CUT_BELOW"] = "s6_l2_weak_open_m30_d0_non_zt"
            elif (pr_l2 is not None) and (float(pr_l2) >= 0.195):
                sources["SELL_0925_CUT_BELOW"] = "s6_l2_weak_open_m30_inactive_zt_or_no_ret"
            else:
                miss_msg = f"s6_l2_weak_open_m30_missing_inputs(prev_ret={pr_l2},pre_close={pre_c_l2})"
                sources["SELL_0925_CUT_BELOW"] = miss_msg
                print(f"[WARN_L2_M30_DEGRADED] {code_qmt} {trade_date}: {miss_msg}", file=sys.stderr)
    elif sid == "s_abn12":
        for k_off in ("SELL_V232_3TO4_ENABLED", "SELL_V232_20CM_ENABLED", "SELL_V232_2TO3_ENABLED", "SELL_1030_VWAP_CUT", "SELL_1430_ZHA_BAN_RUN"):
            if k_off not in explicit_keys:
                sell[k_off] = False
        if "SELL_GUARD_START_HHMM" not in explicit_keys:
            sell["SELL_GUARD_START_HHMM"] = 0
        c6_ab = code_qmt.split(".")[0].zfill(6)
        abn_leg = str(plan_src.get("abn12_leg") or plan_dict.get("abn12_leg") or meta_dict.get("abn12_leg") or "").strip()
        hcap_raw = plan_src.get("hold_cap")
        if hcap_raw is None:
            hcap_raw = plan_dict.get("hold_cap")
        if hcap_raw is None:
            hcap_raw = meta_dict.get("hold_cap")
        b_dt_ab = str(buy_date or plan_src.get("buy_date") or plan_dict.get("buy_date") or meta_dict.get("buy_date") or "").strip()[:10]
        if (hcap_raw is None and not abn_leg) or not b_dt_ab:
            lk_obj = load_json_tolerant(_em('ABN12_ACTIVE_POS_PATH', ABN12_ACTIVE_POS_PATH))
            if isinstance(lk_obj, dict):
                for lp in (lk_obj.get("positions") or []):
                    if isinstance(lp, dict) and str(lp.get("code6") or "").zfill(6) == c6_ab:
                        if not abn_leg and lp.get("abn12_leg"):
                            abn_leg = str(lp.get("abn12_leg")).strip()
                        if hcap_raw is None and lp.get("hold_cap") is not None:
                            hcap_raw = lp.get("hold_cap")
                        if not b_dt_ab and lp.get("buy_date"):
                            b_dt_ab = str(lp.get("buy_date"))[:10]
                        break
        hold_cap = int(hcap_raw) if hcap_raw is not None else (2 if abn_leg == "C3_A14" else 1)
        hold_day = 1
        cal_s: list[str] = []
        cal_err = ""
        try:
            import s44_rules_engine as _eng
            cal_s = _eng.get_sfc_calendar()
            if b_dt_ab and b_dt_ab < trade_date[:10]:
                hold_day = sum(1 for d in cal_s if b_dt_ab < d < trade_date[:10]) + 1
        except Exception as exc_cal:
            cal_err = f"{type(exc_cal).__name__}:{exc_cal}"
            print(f"[WARN_ABN12_CAL] {code_qmt} {trade_date}: {cal_err}", file=sys.stderr)
        if isinstance(sell_meta, dict):
            sell_meta["abn12_leg"] = abn_leg or ("C3_A14" if hold_cap >= 2 else "S4_Pure")
            sell_meta["hold_cap"] = hold_cap
            sell_meta["hold_day"] = hold_day
            if b_dt_ab:
                sell_meta["buy_date"] = b_dt_ab
        is_plan_a_yield = str(meta_dict.get("yield_action") or "").startswith("YIELD_")
        if ("SELL_1455_MODE" not in explicit_keys) and (not is_plan_a_yield):
            if hold_cap >= 2 and hold_day < hold_cap:
                sell["SELL_1455_MODE"] = "NONE"
                sources["SELL_1455_MODE"] = f"s6_abn12_{abn_leg or 'C3_A14'}_hold_day_{hold_day}_of_{hold_cap}"
            else:
                sell["SELL_1455_MODE"] = "CLOSE_NOT_ZT"
                sources["SELL_1455_MODE"] = f"s6_abn12_{abn_leg or 'S4_Pure'}_expire_day_{hold_day}_of_{hold_cap}"
        if "SELL_PRE_LIMIT_TP_PX" not in explicit_keys and code_qmt:
            try:
                import s44_rules_engine as _eng
                cal_px = cal_s or _eng.get_sfc_calendar()
                prevs = [d for d in cal_px if d < trade_date[:10]]
                if prevs:
                    ab_px = float(_eng.compute_abn_spaces_with_reset(c6_ab, prevs[-1]).get("px_93_limit") or 0.0)
                    if ab_px > 0.0:
                        sell["SELL_PRE_LIMIT_TP_PX"] = round(ab_px, 2)
                        sources["SELL_PRE_LIMIT_TP_PX"] = "s6_abn12_causal_93pct_tp"
                    else:
                        sources["SELL_PRE_LIMIT_TP_PX"] = "s6_abn12_px93_nonpositive"
                        print(f"[WARN_ABN12_PX93] {code_qmt} {trade_date}: nonpositive px_93_limit={ab_px}", file=sys.stderr)
                else:
                    sources["SELL_PRE_LIMIT_TP_PX"] = f"s6_abn12_px93_no_prev_cal({trade_date})"
                    print(f"[WARN_ABN12_PX93] {code_qmt} {trade_date}: no prev trading day in SFC_PQ", file=sys.stderr)
            except Exception as exc_px93:
                err_tag = f"s6_abn12_px93_err({type(exc_px93).__name__}:{exc_px93})"
                sources["SELL_PRE_LIMIT_TP_PX"] = err_tag
                print(f"[WARN_ABN12_PX93] {code_qmt} {trade_date}: {err_tag}", file=sys.stderr)
    elif sid == "s_duli_4b":
        for k_off in ("SELL_V232_3TO4_ENABLED", "SELL_V232_20CM_ENABLED", "SELL_V232_2TO3_ENABLED", "SELL_1030_VWAP_CUT", "SELL_1430_ZHA_BAN_RUN"):
            if k_off not in explicit_keys:
                sell[k_off] = False
        if "SELL_GUARD_START_HHMM" not in explicit_keys:
            sell["SELL_GUARD_START_HHMM"] = 0
        if "SELL_0925_CUT_BELOW" not in explicit_keys:
            sell["SELL_0925_CUT_BELOW"] = 0.0
        if "SELL_0925_TP_ABOVE" not in explicit_keys:
            sell["SELL_0925_TP_ABOVE"] = 0.0
        if "SELL_PRE_LIMIT_TP_PX" not in explicit_keys:
            sell["SELL_PRE_LIMIT_TP_PX"] = 0.0
        is_plan_a_yield = str(meta_dict.get("yield_action") or "").startswith("YIELD_")
        if ("SELL_1455_MODE" not in explicit_keys) and (not is_plan_a_yield):
            sell["SELL_1455_MODE"] = "CLOSE_1345_NOT_ZT"
            sources["SELL_1455_MODE"] = "s6_duli4b_v3_1345_notzt"
    elif sid == "s_duli_kayidong":
        for k_off in ("SELL_V232_3TO4_ENABLED", "SELL_V232_20CM_ENABLED", "SELL_V232_2TO3_ENABLED", "SELL_1030_VWAP_CUT", "SELL_1430_ZHA_BAN_RUN"):
            if k_off not in explicit_keys:
                sell[k_off] = False
                sources[k_off] = "s61_duli_kayidong_rule_off"
        if "SELL_GUARD_START_HHMM" not in explicit_keys:
            sell["SELL_GUARD_START_HHMM"] = 0
            sources["SELL_GUARD_START_HHMM"] = "s61_duli_kayidong_rule_off"

        c6_kd = code_qmt.split(".")[0].zfill(6)
        b_dt_raw = str(buy_date or plan_src.get("buy_date") or plan_dict.get("buy_date") or meta_dict.get("buy_date") or "").strip()[:10]
        if not b_dt_raw:
            lk_kd = load_json_tolerant(_em('DULI_KAYIDONG_ACTIVE_POS_PATH', DULI_KAYIDONG_ACTIVE_POS_PATH))
            if isinstance(lk_kd, dict):
                for lp in (lk_kd.get("positions") or []):
                    if isinstance(lp, dict) and str(lp.get("code6") or lp.get("code") or "").split(".")[0].zfill(6) == c6_kd:
                        if lp.get("buy_date"):
                            b_dt_raw = str(lp.get("buy_date"))[:10]
                        break
                if not b_dt_raw:
                    held_l = {str(h).split(".")[0].zfill(6) for h in (lk_kd.get("held_codes") or []) if str(h).strip()}
                    if c6_kd in held_l and (lk_kd.get("buy_date") or lk_kd.get("trade_date")):
                        b_dt_raw = str(lk_kd.get("buy_date") or lk_kd.get("trade_date"))[:10]
        if not b_dt_raw:
            pf_p_kd = _em('SIM_DIR', SIM_DIR) / "portfolio_state.json"
            if pf_p_kd.exists():
                pf_idx_kd = _index_portfolio_positions(load_json_tolerant(pf_p_kd) or {})
                pinfo_kd = pf_idx_kd.get(c6_kd) or pf_idx_kd.get(code_qmt) or {}
                raw_ps = str(pinfo_kd.get("strategy_id") or pinfo_kd.get("strategy") or "").strip()
                if pinfo_kd and ((not raw_ps) or STRAT_ID_MAP.get(raw_ps, raw_ps) == "s_duli_kayidong"):
                    b_dt_raw = str(pinfo_kd.get("buy_date") or pinfo_kd.get("entry_date") or "").strip()[:10]

        b_dt_kd = ""
        if b_dt_raw:
            try:
                datetime.date.fromisoformat(b_dt_raw)
                b_dt_kd = b_dt_raw
            except ValueError:
                b_dt_kd = ""

        pre_c_kd = float(sell.get("SELL_PRE_CLOSE") or 0.0)
        if pre_c_kd <= 0.0:
            pre_c_kd = _em('_lookup_prev_close_table1', _lookup_prev_close_table1)(code_qmt, trade_date)
            if pre_c_kd > 0.0:
                sell["SELL_PRE_CLOSE"] = pre_c_kd

        sealed_hint = None
        for src_obj in (plan_src, plan_dict, meta_dict):
            if isinstance(src_obj, dict) and ("buy_day_sealed" in src_obj) and (src_obj["buy_day_sealed"] is not None):
                v_s = src_obj["buy_day_sealed"]
                sealed_hint = (v_s.strip().lower() in ("1", "true", "yes", "y", "on")) if isinstance(v_s, str) else bool(v_s)
                break

        is_plan_a_yield = str(meta_dict.get("yield_action") or "").startswith("YIELD_")
        kd_sell = None
        kd_err_msg = ""
        if b_dt_kd:
            try:
                import fast_duli_kayidong_today as _fkyd
                kd_sell = _fkyd.compute_kayidong_sell_params(
                    c6_kd,
                    b_dt_kd,
                    trade_date[:10],
                    pre_close=pre_c_kd,
                    buy_day_sealed=sealed_hint,
                )
            except Exception as exc_kd:
                kd_err_msg = f"{type(exc_kd).__name__}:{exc_kd}"
                print(f"[WARN_KAYIDONG_SELL_COMPUTE] {code_qmt} {trade_date} buy={b_dt_kd}: {kd_err_msg}", file=sys.stderr)

        if isinstance(kd_sell, dict):
            hday_kd = int(kd_sell["hold_day"])
            sealed_kd = bool(kd_sell["buy_day_sealed"])
            px95_kd = float(kd_sell["px_95_limit"])
            drv_kd = str(kd_sell.get("px_95_driver") or "10d95")
            if float(sell.get("SELL_PRE_CLOSE") or 0.0) <= 0.0 and float(kd_sell.get("SELL_PRE_CLOSE") or 0.0) > 0.0:
                sell["SELL_PRE_CLOSE"] = float(kd_sell["SELL_PRE_CLOSE"])
            if "SELL_ZT_PX" not in explicit_keys and float(sell.get("SELL_ZT_PX") or 0.0) <= 0.0 and float(kd_sell.get("SELL_ZT_PX") or 0.0) > 0.0:
                sell["SELL_ZT_PX"] = float(kd_sell["SELL_ZT_PX"])
            if "SELL_PRE_LIMIT_TP_PX" not in explicit_keys:
                sell["SELL_PRE_LIMIT_TP_PX"] = float(kd_sell["SELL_PRE_LIMIT_TP_PX"])
                sources["SELL_PRE_LIMIT_TP_PX"] = f"s61_kayidong_d{hday_kd}_px95({drv_kd})"
            if "SELL_0925_CUT_BELOW" not in explicit_keys:
                sell["SELL_0925_CUT_BELOW"] = float(kd_sell["SELL_0925_CUT_BELOW"])
                sources["SELL_0925_CUT_BELOW"] = f"s61_kayidong_d{hday_kd}_cut"
            if ("SELL_1455_MODE" not in explicit_keys) and (not is_plan_a_yield):
                sell["SELL_1455_MODE"] = str(kd_sell["SELL_1455_MODE"])
                sources["SELL_1455_MODE"] = f"s61_kayidong_d{hday_kd}_sealed_{sealed_kd}"
            if isinstance(sell_meta, dict):
                sell_meta["hold_day"] = hday_kd
                sell_meta["buy_date"] = str(kd_sell["buy_date"])
                sell_meta["buy_day_sealed"] = sealed_kd
                sell_meta["px_95_limit"] = px95_kd
            sources["hold_day"] = str(hday_kd)
            sources["buy_date"] = str(kd_sell["buy_date"])
            sources["buy_day_sealed"] = str(sealed_kd)
            sources["px_95_limit"] = f"{px95_kd:.2f}({drv_kd})"
        else:
            print(
                f"[WARN_KAYIDONG_MISSING_BUY_DATE] {code_qmt} {trade_date}: buy_date缺失或计算降级({kd_err_msg or 'missing'})，安全降级 hold_day=1 (-5%斩仓 + 95%止盈 + CLOSE_NOT_ZT)",
                file=sys.stderr,
            )
            px95_fb = 0.0
            drv_fb = "missing_buy_date_fallback"
            try:
                import fast_duli_kayidong_today as _fkyd
                import s44_rules_engine as _eng
                cal_fb = _eng.get_sfc_calendar()
                prev_fb = [d for d in cal_fb if d < trade_date[:10]]
                if prev_fb:
                    p95_info = _fkyd._compute_px95_asof(c6_kd, prev_fb[-1])
                    px95_fb = float(p95_info.get("px_95_limit") or 0.0)
                    drv_fb = str(p95_info.get("px_95_driver") or "asof")
                    if pre_c_kd <= 0.0 and float(p95_info.get("asof_close") or 0.0) > 0.0:
                        pre_c_kd = float(p95_info["asof_close"])
                        sell["SELL_PRE_CLOSE"] = pre_c_kd
                if "SELL_ZT_PX" not in explicit_keys and float(sell.get("SELL_ZT_PX") or 0.0) <= 0.0 and pre_c_kd > 0.0:
                    sell["SELL_ZT_PX"] = float(_fkyd.zt_px_half_up(pre_c_kd, "SH10", is_st=False))
            except Exception as exc_p95:
                print(f"[WARN_KAYIDONG_PX95_FALLBACK] {code_qmt} {trade_date}: {type(exc_p95).__name__}:{exc_p95}", file=sys.stderr)
            if "SELL_PRE_LIMIT_TP_PX" not in explicit_keys:
                sell["SELL_PRE_LIMIT_TP_PX"] = float(px95_fb)
                sources["SELL_PRE_LIMIT_TP_PX"] = f"s61_kayidong_missing_buy_date_px95({drv_fb})"
            if "SELL_0925_CUT_BELOW" not in explicit_keys:
                sell["SELL_0925_CUT_BELOW"] = round(pre_c_kd * 0.95, 2) if pre_c_kd > 0.0 else 0.0
                sources["SELL_0925_CUT_BELOW"] = "s61_kayidong_missing_buy_date_d1_cut5"
            if ("SELL_1455_MODE" not in explicit_keys) and (not is_plan_a_yield):
                sell["SELL_1455_MODE"] = "CLOSE_NOT_ZT"
                sources["SELL_1455_MODE"] = "s61_kayidong_missing_buy_date_d1_close_not_zt"
            if isinstance(sell_meta, dict):
                sell_meta["hold_day"] = 1
                sell_meta["buy_date"] = b_dt_kd
                sell_meta["buy_day_sealed"] = bool(sealed_hint) if sealed_hint is not None else None
                sell_meta["px_95_limit"] = float(px95_fb)
                sell_meta["kayidong_missing_buy_date"] = True
            sources["hold_day"] = "1(fallback_missing_buy_date)"
            sources["buy_date"] = b_dt_kd or "missing"
            sources["buy_day_sealed"] = str(sealed_hint) if sealed_hint is not None else "unknown_conservative"
            sources["px_95_limit"] = f"{px95_fb:.2f}({drv_fb})"
    elif sid == "s_2to3":
        for k in V232_SELL_KEYS_2TO3:
            if k not in explicit_keys:
                sources[k] = "v232_2to3_rule_default"
        if ("SELL_2TO3_BUY_DAY_SEALED" not in explicit_keys) or ("SELL_2TO3_HOLD_DAY" not in explicit_keys):
            sealed_v, hday_v, s23_src = _compute_2to3_status_safe(code_qmt, trade_date, buy_date=buy_date)
            if "SELL_2TO3_BUY_DAY_SEALED" not in explicit_keys:
                sell["SELL_2TO3_BUY_DAY_SEALED"] = bool(sealed_v)
                sources["SELL_2TO3_BUY_DAY_SEALED"] = s23_src
            if "SELL_2TO3_HOLD_DAY" not in explicit_keys:
                sell["SELL_2TO3_HOLD_DAY"] = int(hday_v)
                sources["SELL_2TO3_HOLD_DAY"] = s23_src
    return sources


def build_v232_buy_exit_ref(buy: dict, trade_date: str, pick_meta: dict | None = None) -> dict | None:
    """Build informational V23.2 exit reference for today's buy signal (T+1 reference, zero side-effect on sell)."""
    b_mode = buy.get("BUY_MODE", "NONE")
    b_code = str(buy.get("BUY_CODE") or "")
    raw_b = str((pick_meta or {}).get("strategy") or buy.get("BUY_STRATEGY") or "")
    b_strat = STRAT_ID_MAP.get(raw_b, raw_b)
    if b_mode == "NONE" or (not b_code) or b_strat in _em("RETIRED_STRATEGIES", RETIRED_STRATEGIES):
        return None
    if b_strat not in ("s_3to4", "s_2to3", "s_20cm", "s_20cm_l4_v11", "s_20cm_l2_inst", "s_20cm_l1_lowopen", "s_abn12", "s_duli_kayidong", "s_a2_tech_top2_yield"):
        return None
    ref: dict = {"strategy": b_strat, "code": b_code, "fields": {}, "sources": {}}
    if b_strat == "s_3to4":
        r7, r7_src = _compute_3to4_risk7_safe(b_code, trade_date)
        ref["fields"] = {
            "SELL_V232_3TO4_ENABLED": True,
            "SELL_3TO4_RISK7_CNT": int(r7),
            "SELL_3TO4_REOPEN_START_HHMM": 1000,
            "SELL_3TO4_REOPEN_CNT_MIN": 2,
            "SELL_GUARD_FLOOR_PCT": 8.0 if r7 >= 1 else 6.5,
        }
        ref["sources"] = {"SELL_3TO4_RISK7_CNT": r7_src}
    elif b_strat in ("s_20cm", "s_20cm_l4_v11"):
        ref["fields"] = {
            "SELL_V232_20CM_ENABLED": True,
            "SELL_20CM_TRAIL_START_HHMM": 1315,
            "SELL_20CM_TRAIL_ARM_PCT": 8.0,
            "SELL_20CM_TRAIL_DD_PP": 3.5,
        }
        ref["sources"] = {"SELL_V232_20CM_ENABLED": "v232_20cm_l4_v11_default"}
    elif b_strat in ("s_20cm_l2_inst", "s_20cm_l1_lowopen"):
        is_l1_deep = (b_strat == "s_20cm_l1_lowopen") and bool(((pick_meta or {}).get("exit_spec") or {}).get("SELL_V232_20CM_ENABLED", False))
        ref["fields"] = {
            "SELL_V232_20CM_ENABLED": is_l1_deep,
            "SELL_1455_MODE": "CLOSE_NOT_ZT",
        }
        if b_strat == "s_20cm_l2_inst":
            ref["fields"]["SELL_0925_CUT_BELOW_RULE"] = "S6.0 L2_M30: D0 non-ZT -> round(pre_close * 0.97, 2) at 09:30"
        ref["sources"] = {"SELL_V232_20CM_ENABLED": f"{b_strat}_exit_spec"}
    elif b_strat == "s_abn12":
        leg_abn = str((pick_meta or {}).get("abn12_leg") or "S4_Pure")
        hcap = int((pick_meta or {}).get("hold_cap") or (2 if leg_abn == "C3_A14" else 1))
        px93 = float((pick_meta or {}).get("px_93_limit") or 0.0)
        ref["fields"] = {
            "SELL_STRATEGY": "s_5ban",
            "SELL_PRE_LIMIT_TP_PX": round(px93, 2) if px93 > 0 else 0.0,
            "SELL_1455_MODE": "NONE" if hcap >= 2 else "CLOSE_NOT_ZT",
            "hold_cap": hcap,
            "abn12_leg": leg_abn,
            "yield_policy": "UNCOND_0925_PLAN_A",
        }
        ref["sources"] = {"SELL_PRE_LIMIT_TP_PX": "s6_abn12_v3_exit_spec"}
    elif b_strat == "s_duli_kayidong":
        px95 = float((pick_meta or {}).get("tier0_ref_95_line") or 0.0)
        if px95 <= 0.0 and b_code:
            try:
                import fast_duli_kayidong_today as _fkyd
                import s44_rules_engine as _eng
                cal_ref = _eng.get_sfc_calendar()
                prev_ref = [d for d in cal_ref if d < trade_date[:10]]
                if prev_ref:
                    px95 = float(_fkyd._compute_px95_asof(b_code.split(".")[0].zfill(6), prev_ref[-1]).get("px_95_limit") or 0.0)
            except Exception as exc_ref:
                print(f"[WARN_KAYIDONG_EXIT_REF] {b_code} {trade_date}: {type(exc_ref).__name__}:{exc_ref}", file=sys.stderr)
        ref["fields"] = {
            "SELL_STRATEGY": "s_duli_kayidong",
            "SELL_PRE_LIMIT_TP_PX": round(px95, 2) if px95 > 0.0 else 0.0,
            "SELL_0925_CUT_BELOW_RULE": "D1 open <= -5% cut",
            "SELL_1455_MODE_RULE": "D1 sealed->CLOSE_NOT_ZT else NONE; D2->CLOSE_FORCE",
        }
        ref["sources"] = {"SELL_PRE_LIMIT_TP_PX": "s61_duli_kayidong_95pct_tp"}
    elif b_strat == "s_a2_tech_top2_yield":
        src_s_ref = str((pick_meta or {}).get("source_strategy") or "").strip()
        ref["fields"] = {
            "SELL_STRATEGY": "s_5ban",
            "SELL_1455_MODE": "CLOSE_NOT_ZT",
            "source_strategy": src_s_ref,
            "yield_policy": "PLAN_A_WITH_KEEP_ZT",
        }
        ref["sources"] = {"SELL_1455_MODE": "s62_a2_tech_top2_yield_default"}
    elif b_strat == "s_2to3":
        ref["fields"] = {
            "SELL_V232_2TO3_ENABLED": True,
            "SELL_2TO3_BUY_DAY_SEALED": True,
            "SELL_2TO3_HOLD_DAY": 1,
            "SELL_2TO3_UNSEAL_HHMM": 1030,
            "SELL_2TO3_UNSEAL_BARS": 4,
            "SELL_2TO3_PM_HHMM": 1330,
            "SELL_2TO3_PM_BARS": 3,
            "SELL_2TO3_PM_MAX_PCT": -2.0,
        }
        ref["sources"] = {"SELL_V232_2TO3_ENABLED": "v232_2to3_rule_default(await_buy_day_close)"}
    return ref


def build_sell_params(
    trade_date: str,
    sell_plan_path: Path | None = None,
    snapshot: dict | None = None,
    portfolio_state_path: Path | None = None,
    prev_signal_path: Path | None = None,
) -> tuple[dict, dict]:
    sell_plan_path = Path(sell_plan_path) if sell_plan_path is not None else _em("TOMORROW_SELL_PLAN_PATH", TOMORROW_SELL_PLAN_PATH)
    sell = default_sell_params()
    explicit_keys: set[str] = set()
    buy_date = ""
    meta = {
        "has_sell_plan": False,
        "sell_plan_source": "",
        "sell_plan_note": "未配置 tomorrow_sell_plan.json，卖出参数留空",
        "v232_sell_strategy": "",
        "v232_sell_sources": {},
    }

    raw_plan = load_json_tolerant(sell_plan_path)
    if isinstance(raw_plan, dict):
        plan_date = str(
            raw_plan.get("plan_date")
            or raw_plan.get("trade_date")
            or raw_plan.get("sell_date")
            or raw_plan.get("target_date")
            or ""
        ).strip()[:10]
        if (not plan_date) or plan_date != trade_date[:10]:
            meta["sell_plan_note"] = (
                f"忽略无日期或过期 tomorrow_sell_plan.json (plan_date={plan_date or '空'} != {trade_date[:10]})"
            )
        else:
            raw_sell = raw_plan.get("sell")
            src: dict = raw_sell if isinstance(raw_sell, dict) else raw_plan
            buy_date = str(src.get("buy_date") or raw_plan.get("buy_date") or "").strip()
            for mk in ("abn12_leg", "hold_cap", "exit_spec", "exit_tree", "is_l1_deep", "open_ret", "buy_open_ret", "buy_day_sealed", "source_strategy"):
                if mk in src and src[mk] is not None:
                    meta[mk] = src[mk]
                elif mk in raw_plan and raw_plan[mk] is not None:
                    meta[mk] = raw_plan[mk]
            if buy_date:
                meta["buy_date"] = buy_date[:10]
            for k in list(sell.keys()):
                if k in src and src[k] is not None:
                    if isinstance(src[k], str) and not src[k].strip():
                        continue
                    sell[k] = _coerce_sell_field(k, src[k])
                    explicit_keys.add(k)
            if sell["SELL_CODE"]:
                sell["SELL_CODE"] = to_qmt_code(sell["SELL_CODE"])
            raw_sell_strat = str(sell.get("SELL_STRATEGY") or "").strip()
            norm_sell_strat = STRAT_ID_MAP.get(raw_sell_strat, raw_sell_strat) if raw_sell_strat else ""
            raw_plan_meta = raw_plan.get("sell_meta") if isinstance(raw_plan.get("sell_meta"), dict) else {}
            explicit_sub_raw = str(
                src.get("strategy")
                or raw_plan.get("strategy")
                or raw_plan_meta.get("strategy")
                or ""
            ).strip()
            norm_explicit_sub = STRAT_ID_MAP.get(explicit_sub_raw, explicit_sub_raw) if explicit_sub_raw else ""
            if norm_explicit_sub:
                if (not norm_sell_strat) or (
                    norm_sell_strat == "s_5ban" and (norm_explicit_sub in TIER2_ABN_STRATEGIES or norm_explicit_sub in ("manual_astock2_park", "s_a2_tech_top2_yield"))
                ) or (
                    norm_sell_strat == "s_20cm" and norm_explicit_sub in RANGLU_20CM_STRATEGIES
                ):
                    norm_sell_strat = norm_explicit_sub
            if norm_sell_strat in _em("RETIRED_STRATEGIES", RETIRED_STRATEGIES):
                retired_code = sell["SELL_CODE"]
                sell = default_sell_params()
                explicit_keys.clear()
                meta["has_sell_plan"] = False
                meta["sell_plan_source"] = str(sell_plan_path)
                meta["retired_sell_rejected"] = norm_sell_strat
                meta["sell_plan_note"] = f"策略 {norm_sell_strat} 已彻底退役，已剥离老卖树不再自动发单({retired_code or '无代码'}，请手工处理)"
            else:
                if norm_sell_strat in RANGLU_20CM_STRATEGIES:
                    meta["strategy"] = norm_sell_strat
                    meta["wire_sell_strategy"] = "s_20cm"
                    sell["SELL_STRATEGY"] = "s_20cm"
                elif norm_sell_strat in TIER2_ABN_STRATEGIES or norm_sell_strat in ("manual_astock2_park", "s_a2_tech_top2_yield"):
                    meta["strategy"] = norm_sell_strat
                    meta["wire_sell_strategy"] = "s_5ban"
                    sell["SELL_STRATEGY"] = "s_5ban"
                elif norm_sell_strat in TIER2_DULI4B_STRATEGIES:
                    meta["strategy"] = "s_duli_4b"
                    meta["wire_sell_strategy"] = "s_duli_4b"
                    sell["SELL_STRATEGY"] = "s_duli_4b"
                elif norm_sell_strat == "s_duli_kayidong":
                    meta["strategy"] = "s_duli_kayidong"
                    meta["wire_sell_strategy"] = "s_duli_kayidong"
                    sell["SELL_STRATEGY"] = "s_duli_kayidong"
                elif norm_sell_strat:
                    meta["strategy"] = norm_sell_strat
                    sell["SELL_STRATEGY"] = norm_sell_strat
                if isinstance(sell["SELL_BASKET"], list):
                    sell["SELL_BASKET"] = [to_qmt_code(x) for x in sell["SELL_BASKET"] if str(x or "").strip()]
                if isinstance(sell["SELL_BASKET_REF"], dict):
                    sell["SELL_BASKET_REF"] = {
                        to_qmt_code(k): v for k, v in sell["SELL_BASKET_REF"].items() if str(k or "").strip()
                    }
                if sell["SELL_CODE"] and float(sell.get("SELL_PRE_CLOSE") or 0.0) <= 0.0:
                    pre_c = _em('_fetch_tencent_pre_close', _fetch_tencent_pre_close)(sell["SELL_CODE"], trade_date=trade_date)
                    if pre_c > 0.0:
                        sell["SELL_PRE_CLOSE"] = pre_c
                # Pit #5: 隔夜除权除息自动重算阈值 (|live_pc/plan_pc - 1| > 0.5%)
                if sell["SELL_CODE"] and float(sell.get("SELL_PRE_CLOSE") or 0.0) > 0.0:
                    plan_pc_ed = float(sell["SELL_PRE_CLOSE"])
                    live_pc_ed = 0.0
                    c6_ed = sell["SELL_CODE"].split(".")[0].zfill(6)
                    if isinstance(snapshot, dict) and str(snapshot.get("date") or snapshot.get("updated_at") or "")[:10] == trade_date[:10]:
                        for p_ed in (snapshot.get("positions") or []):
                            if str(p_ed.get("code") or "").split(".")[0].zfill(6) == c6_ed:
                                live_pc_ed = float(p_ed.get("pre_close") or p_ed.get("last_close") or 0.0)
                                break
                    if live_pc_ed <= 0.0 and trade_date[:10] == now_cst().strftime("%Y-%m-%d"):
                        live_pc_ed = _em('_fetch_tencent_pre_close', _fetch_tencent_pre_close)(sell["SELL_CODE"], trade_date=trade_date)
                    if live_pc_ed > 0.0 and abs(live_pc_ed / plan_pc_ed - 1.0) > 0.005:
                        ratio_ed = live_pc_ed / plan_pc_ed
                        is_20_ed = c6_ed.startswith(("300", "301", "688", "689"))
                        sell["SELL_PRE_CLOSE"] = round(live_pc_ed, 2)
                        sell["SELL_ZT_PX"] = round(math.floor(live_pc_ed * (1.20 if is_20_ed else 1.10) * 100.0 + 0.5 + 1e-9) / 100.0, 2)
                        for k_ed in ("SELL_0925_CUT_BELOW", "SELL_0925_TP_ABOVE", "SELL_PRE_LIMIT_TP_PX"):
                            v_ed = float(sell.get(k_ed) or 0.0)
                            if 0.0 < v_ed < 9000.0:
                                sell[k_ed] = round(v_ed * ratio_ed, 2)
                        meta["ex_div_rescaled"] = {"plan_pre_close": plan_pc_ed, "live_pre_close": round(live_pc_ed, 2), "ratio": round(ratio_ed, 6)}
                        print(f"[EX_DIV_AUTO_RESCALE] {sell['SELL_CODE']} {trade_date}: plan_pc={plan_pc_ed:.2f}->live_pc={live_pc_ed:.2f} (ratio={ratio_ed:.4f})", file=sys.stderr)
                has_target = bool(sell["SELL_CODE"]) or bool(sell["SELL_BASKET"])
                meta["has_sell_plan"] = has_target
                meta["sell_plan_source"] = str(sell_plan_path)
                missing_sell_strat_note = ""
                if sell["SELL_CODE"] and "SELL_STRATEGY" not in explicit_keys:
                    warn_s = (
                        f"RED/WARN: tomorrow_sell_plan.json 含 SELL_CODE={sell['SELL_CODE']} 但缺 SELL_STRATEGY，"
                        f"已向后兼容默认 {sell['SELL_STRATEGY']}，请立即核对并补齐"
                    )
                    meta["missing_sell_strategy_warn"] = warn_s
                    missing_sell_strat_note = f"（{warn_s}）"
                    print(f"[WARN_MISSING_SELL_STRATEGY] {warn_s}", file=sys.stderr)
                meta["sell_plan_note"] = (
                    f"已加载明日卖点配置({sell['SELL_CODE'] or 'BASKET'}){missing_sell_strat_note}"
                    if has_target else "tomorrow_sell_plan.json 存在但无卖出标的"
                )

    # Auto-hydrate s_duli_kayidong or s_duli_4b sell guard from live snapshot + active_pos lock / portfolio_state.json if tomorrow_sell_plan.json is empty
    if (not sell["SELL_CODE"]) and (not sell["SELL_BASKET"]) and isinstance(snapshot, dict):
        pf_pos_auto: dict[str, dict] = {}
        pf_p_auto = _em('SIM_DIR', SIM_DIR) / "portfolio_state.json"
        if pf_p_auto.exists():
            pf_pos_auto = _index_portfolio_positions(load_json_tolerant(pf_p_auto) or {})
        snap_dt_auto = str(snapshot.get("date") or snapshot.get("updated_at") or "")[:10]

        dkd_lk = load_json_tolerant(_em('DULI_KAYIDONG_ACTIVE_POS_PATH', DULI_KAYIDONG_ACTIVE_POS_PATH))
        dkd_by_c6: dict[str, dict] = {}
        if isinstance(dkd_lk, dict):
            lk_td_fb = str(dkd_lk.get("buy_date") or dkd_lk.get("trade_date") or "")[:10]
            for hc in (dkd_lk.get("held_codes") or []):
                c_hc = str(hc or "").split(".")[0].zfill(6)
                if c_hc.isdigit():
                    dkd_by_c6[c_hc] = {"code6": c_hc, "buy_date": lk_td_fb}
            for x in (dkd_lk.get("positions") or []):
                if isinstance(x, dict) and (x.get("code6") or x.get("code")):
                    c_x = str(x.get("code6") or x.get("code") or "").split(".")[0].zfill(6)
                    if c_x.isdigit():
                        dkd_by_c6[c_x] = x
        for p in (snapshot.get("positions") or []):
            vol = int(p.get("volume") or 0)
            can_use = int(p.get("can_use") or 0)
            if vol <= 0 or (snap_dt_auto == trade_date[:10] and can_use <= 0):
                continue
            qcode = to_qmt_code(p.get("code") or "")
            c6 = qcode.split(".")[0].zfill(6)
            src_info = dkd_by_c6.get(c6)
            src_label = str(_em('DULI_KAYIDONG_ACTIVE_POS_PATH', DULI_KAYIDONG_ACTIVE_POS_PATH))
            if src_info is None:
                pinfo = pf_pos_auto.get(c6) or pf_pos_auto.get(qcode) or {}
                raw_ps = str(pinfo.get("strategy_id") or pinfo.get("strategy") or "").strip()
                if STRAT_ID_MAP.get(raw_ps, raw_ps) == "s_duli_kayidong":
                    src_info = pinfo
                    src_label = str(pf_p_auto)
            if src_info is not None:
                b_dt_lk = str(src_info.get("buy_date") or src_info.get("entry_date") or "")[:10]
                if (not b_dt_lk) or b_dt_lk < trade_date[:10]:
                    sell["SELL_CODE"] = qcode
                    sell["SELL_STRATEGY"] = "s_duli_kayidong"
                    pre_c = float(_em('_lookup_prev_close_table1', _lookup_prev_close_table1)(qcode, trade_date) or 0.0) or _em('_fetch_tencent_pre_close', _fetch_tencent_pre_close)(qcode, trade_date=trade_date)
                    if pre_c > 0.0:
                        sell["SELL_PRE_CLOSE"] = pre_c
                        sell["SELL_ZT_PX"] = round(math.floor(pre_c * 1.10 * 100.0 + 0.5 + 1e-9) / 100.0, 2)
                    buy_date = b_dt_lk
                    meta["has_sell_plan"] = True
                    meta["strategy"] = "s_duli_kayidong"
                    meta["wire_sell_strategy"] = "s_duli_kayidong"
                    if b_dt_lk:
                        meta["buy_date"] = b_dt_lk
                    if src_info.get("buy_day_sealed") is not None:
                        meta["buy_day_sealed"] = bool(src_info.get("buy_day_sealed"))
                    meta["sell_plan_source"] = src_label
                    meta["sell_plan_note"] = f"自动从独立卡异动活跃持仓锁加载卖点保护({qcode})"
                    break

    if (not sell["SELL_CODE"]) and (not sell["SELL_BASKET"]) and isinstance(snapshot, dict):
        abn_lk = load_json_tolerant(_em('ABN12_ACTIVE_POS_PATH', ABN12_ACTIVE_POS_PATH))
        abn_by_c6: dict[str, dict] = {}
        if isinstance(abn_lk, dict):
            lk_td_ab = str(abn_lk.get("trade_date") or abn_lk.get("buy_date") or "")[:10]
            for hc in (abn_lk.get("held_codes") or []):
                c_hc = str(hc or "").split(".")[0].zfill(6)
                if c_hc.isdigit():
                    abn_by_c6[c_hc] = {"code6": c_hc, "buy_date": lk_td_ab}
            for x in (abn_lk.get("positions") or []):
                if isinstance(x, dict) and (x.get("code6") or x.get("code")):
                    c_x = str(x.get("code6") or x.get("code") or "").split(".")[0].zfill(6)
                    if c_x.isdigit():
                        abn_by_c6[c_x] = x
        pf_pos_ab: dict[str, dict] = {}
        pf_p_ab = _em('SIM_DIR', SIM_DIR) / "portfolio_state.json"
        if pf_p_ab.exists():
            pf_pos_ab = _index_portfolio_positions(load_json_tolerant(pf_p_ab) or {})
        snap_dt_ab = str(snapshot.get("date") or snapshot.get("updated_at") or "")[:10]
        for p in (snapshot.get("positions") or []):
            vol = int(p.get("volume") or 0)
            can_use = int(p.get("can_use") or 0)
            if vol <= 0 or (snap_dt_ab == trade_date[:10] and can_use <= 0):
                continue
            qcode = to_qmt_code(p.get("code") or "")
            c6 = qcode.split(".")[0].zfill(6)
            src_info = abn_by_c6.get(c6)
            src_label = str(_em('ABN12_ACTIVE_POS_PATH', ABN12_ACTIVE_POS_PATH))
            if src_info is None:
                pinfo = pf_pos_ab.get(c6) or pf_pos_ab.get(qcode) or {}
                raw_ps = str(pinfo.get("strategy_id") or pinfo.get("strategy") or "").strip()
                if STRAT_ID_MAP.get(raw_ps, raw_ps) == "s_abn12":
                    src_info = pinfo
                    src_label = str(pf_p_ab)
            if src_info is not None:
                b_dt_lk = str(src_info.get("buy_date") or src_info.get("entry_date") or "")[:10]
                if (not b_dt_lk) or b_dt_lk < trade_date[:10]:
                    sell["SELL_CODE"] = qcode
                    sell["SELL_STRATEGY"] = "s_5ban"
                    pre_c = float(_em('_lookup_prev_close_table1', _lookup_prev_close_table1)(qcode, trade_date) or 0.0) or _em('_fetch_tencent_pre_close', _fetch_tencent_pre_close)(qcode, trade_date=trade_date)
                    if pre_c > 0.0:
                        sell["SELL_PRE_CLOSE"] = pre_c
                        lim_ab = 1.20 if c6.startswith(("300", "301", "688", "689")) else 1.10
                        sell["SELL_ZT_PX"] = round(math.floor(pre_c * lim_ab * 100.0 + 0.5 + 1e-9) / 100.0, 2)
                    buy_date = b_dt_lk
                    meta["has_sell_plan"] = True
                    meta["strategy"] = "s_abn12"
                    meta["wire_sell_strategy"] = "s_5ban"
                    if b_dt_lk:
                        meta["buy_date"] = b_dt_lk
                    if src_info.get("abn12_leg"):
                        meta["abn12_leg"] = str(src_info.get("abn12_leg")).strip()
                    if src_info.get("hold_cap") is not None:
                        meta["hold_cap"] = int(src_info.get("hold_cap"))
                    meta["sell_plan_source"] = src_label
                    meta["sell_plan_note"] = f"自动从控异动活跃持仓锁加载卖点保护({qcode})"
                    break

    if (not sell["SELL_CODE"]) and (not sell["SELL_BASKET"]) and isinstance(snapshot, dict):
        d4b_lk = load_json_tolerant(_em('DULI4B_ACTIVE_POS_PATH', DULI4B_ACTIVE_POS_PATH))
        lk_pos_list = (d4b_lk.get("positions") or []) if isinstance(d4b_lk, dict) else []
        lk_by_c6 = {str(x.get("code6") or "").zfill(6): x for x in lk_pos_list if isinstance(x, dict) and x.get("code6")}
        pf_pos_s4: dict[str, dict] = {}
        pf_p4 = _em('SIM_DIR', SIM_DIR) / "portfolio_state.json"
        if pf_p4.exists():
            pf_pos_s4 = _index_portfolio_positions(load_json_tolerant(pf_p4) or {})
        snap_dt_d4 = str(snapshot.get("date") or snapshot.get("updated_at") or "")[:10]
        for p in (snapshot.get("positions") or []):
            vol = int(p.get("volume") or 0)
            can_use = int(p.get("can_use") or 0)
            if vol <= 0 or (snap_dt_d4 == trade_date[:10] and can_use <= 0):
                continue
            qcode = to_qmt_code(p.get("code") or "")
            c6 = qcode.split(".")[0].zfill(6)
            src_info = lk_by_c6.get(c6)
            src_label = str(_em('DULI4B_ACTIVE_POS_PATH', DULI4B_ACTIVE_POS_PATH))
            if src_info is None:
                pinfo = pf_pos_s4.get(c6) or pf_pos_s4.get(qcode) or {}
                raw_ps = str(pinfo.get("strategy_id") or pinfo.get("strategy") or "").strip()
                if STRAT_ID_MAP.get(raw_ps, raw_ps) == "s_duli_4b":
                    src_info = pinfo
                    src_label = str(pf_p4)
            if src_info is not None:
                b_dt_lk = str(src_info.get("buy_date") or src_info.get("entry_date") or "")[:10]
                if (not b_dt_lk) or b_dt_lk < trade_date[:10]:
                    sell["SELL_CODE"] = qcode
                    sell["SELL_STRATEGY"] = "s_duli_4b"
                    pre_c = _em('_fetch_tencent_pre_close', _fetch_tencent_pre_close)(qcode, trade_date=trade_date)
                    if pre_c > 0.0:
                        sell["SELL_PRE_CLOSE"] = pre_c
                        sell["SELL_ZT_PX"] = round(math.floor(pre_c * 1.10 * 100.0 + 0.5 + 1e-9) / 100.0, 2)
                    buy_date = b_dt_lk
                    meta["has_sell_plan"] = True
                    meta["strategy"] = "s_duli_4b"
                    meta["wire_sell_strategy"] = "s_duli_4b"
                    meta["buy_date"] = b_dt_lk
                    meta["sell_plan_source"] = src_label
                    meta["sell_plan_note"] = f"自动从独立四板活跃持仓锁加载卖点保护({qcode} 13:45未封板清仓)"
                    break

    # Pit #5: 手工买入现役短线策略但漏写 tomorrow_sell_plan.json 时, 从 portfolio_state / 昨日信号自动补挂卖点守卫
    if (not sell["SELL_CODE"]) and (not sell["SELL_BASKET"]) and isinstance(snapshot, dict):
        pf_p_gen = portfolio_state_path if portfolio_state_path is not None else (_em('SIM_DIR', SIM_DIR) / "portfolio_state.json")
        pf_idx_gen = _index_portfolio_positions(load_json_tolerant(pf_p_gen) or {}) if pf_p_gen.exists() else {}
        prev_sig_p = Path(prev_signal_path) if prev_signal_path is not None else _em("PROD_SIGNAL_PATH", PROD_SIGNAL_PATH)
        prev_sig_obj = load_json_tolerant(prev_sig_p) if prev_sig_p.exists() else None
        prev_sig_td = str((prev_sig_obj or {}).get("trade_date") or "")[:10] if isinstance(prev_sig_obj, dict) else ""
        prev_sig_buy = ((prev_sig_obj or {}).get("buy") or {}) if isinstance(prev_sig_obj, dict) else {}
        prev_sig_pm = ((prev_sig_obj or {}).get("pick_meta") or {}) if isinstance(prev_sig_obj, dict) else {}
        prev_sig_sell = ((prev_sig_obj or {}).get("sell") or {}) if isinstance(prev_sig_obj, dict) else {}
        prev_sig_sm = ((prev_sig_obj or {}).get("sell_meta") or {}) if isinstance(prev_sig_obj, dict) else {}
        snap_dt_g = str(snapshot.get("date") or snapshot.get("updated_at") or "")[:10]
        _HYDRATE_STRATS = ("s_1to2", "s_2to3", "s_3to4", "s_4to5", "s_high", "s_5ban", "s_20cm_l4_v11", "s_20cm_l2_inst", "s_20cm_l1_lowopen", "s_duli_20cm", "s_a2_tech_top2_yield")
        for p_g in (snapshot.get("positions") or []):
            vol_g = int(p_g.get("volume") or 0)
            can_g = int(p_g.get("can_use") or 0)
            if vol_g < 100 or (snap_dt_g == trade_date[:10] and can_g <= 0):
                continue
            qcode_g = to_qmt_code(p_g.get("code") or "")
            c6_g = qcode_g.split(".")[0].zfill(6)
            pinfo_g = pf_idx_gen.get(c6_g) or pf_idx_gen.get(qcode_g) or {}
            raw_s_g = str(pinfo_g.get("strategy_id") or pinfo_g.get("strategy") or "").strip()
            src_strat_g = str(pinfo_g.get("source_strategy") or "").strip()
            b_dt_g = str(pinfo_g.get("buy_date") or pinfo_g.get("entry_date") or "").strip()[:10]
            src_lbl_g = str(pf_p_gen)
            if (not raw_s_g) and prev_sig_td and prev_sig_td < trade_date[:10] and to_qmt_code(prev_sig_buy.get("BUY_CODE") or "") == qcode_g:
                raw_s_g = str(prev_sig_pm.get("strategy") or prev_sig_buy.get("BUY_STRATEGY") or "").strip()
                src_strat_g = str(prev_sig_pm.get("source_strategy") or "").strip()
                b_dt_g = prev_sig_td
                src_lbl_g = str(prev_sig_p)
            elif (not raw_s_g) and prev_sig_td and prev_sig_td < trade_date[:10] and to_qmt_code(prev_sig_sell.get("SELL_CODE") or "") == qcode_g:
                raw_s_g = str(prev_sig_sm.get("strategy") or prev_sig_sell.get("SELL_STRATEGY") or "").strip()
                src_strat_g = str(prev_sig_sm.get("source_strategy") or "").strip()
                b_dt_g = str(prev_sig_sm.get("buy_date") or prev_sig_td).strip()[:10]
                src_lbl_g = str(prev_sig_p)
            sid_g = STRAT_ID_MAP.get(raw_s_g, raw_s_g) if raw_s_g else ""
            if sid_g in _HYDRATE_STRATS and ((not b_dt_g) or b_dt_g < trade_date[:10]):
                wire_g = "s_20cm" if sid_g in RANGLU_20CM_STRATEGIES else ("s_5ban" if sid_g == "s_a2_tech_top2_yield" else sid_g)
                sell["SELL_CODE"] = qcode_g
                sell["SELL_STRATEGY"] = wire_g
                pc_g = float(p_g.get("pre_close") or p_g.get("last_close") or 0.0) or _em('_lookup_prev_close_table1', _lookup_prev_close_table1)(qcode_g, trade_date) or _em('_fetch_tencent_pre_close', _fetch_tencent_pre_close)(qcode_g, trade_date=trade_date)
                if pc_g > 0.0:
                    sell["SELL_PRE_CLOSE"] = round(pc_g, 2)
                    lim_g = 1.20 if c6_g.startswith(("300", "301", "688", "689")) else 1.10
                    sell["SELL_ZT_PX"] = round(math.floor(pc_g * lim_g * 100.0 + 0.5 + 1e-9) / 100.0, 2)
                if sid_g == "s_1to2":
                    sell["SELL_1030_VWAP_CUT"] = True
                    sell["SELL_1430_ZHA_BAN_RUN"] = True
                    sell["SELL_1455_MODE"] = "CLOSE_NOT_ZT"
                elif sid_g in ("s_2to3", "s_3to4", "s_4to5", "s_high"):
                    sell["SELL_1455_MODE"] = "KEEP_TRUE_YANG"
                    if sid_g == "s_high":
                        sell["SELL_1455_YANG_SUBMODE"] = "PURE_YANG"
                else:
                    sell["SELL_1455_MODE"] = "CLOSE_NOT_ZT"
                buy_date = b_dt_g
                meta["has_sell_plan"] = True
                meta["strategy"] = sid_g
                meta["wire_sell_strategy"] = wire_g
                if src_strat_g:
                    meta["source_strategy"] = src_strat_g
                meta["auto_hydrated_manual_active"] = True
                if b_dt_g:
                    meta["buy_date"] = b_dt_g
                meta["sell_plan_source"] = src_lbl_g
                meta["sell_plan_note"] = f"Pit#5自动补挂现役短线持仓卖点守卫({qcode_g}/{sid_g}, 来源={Path(src_lbl_g).name})"
                print(f"[AUTO_HYDRATE_ACTIVE_POS] {qcode_g} ({sid_g}) auto-hydrated from {src_lbl_g}", file=sys.stderr)
                break

    prev_ret_plan = None
    if isinstance(raw_plan, dict):
        _src_pr = raw_plan.get("sell") if isinstance(raw_plan.get("sell"), dict) else raw_plan
        _pr_val = _src_pr.get("prev_ret", raw_plan.get("prev_ret"))
        if _pr_val is not None:
            try:
                prev_ret_plan = float(_pr_val)
            except Exception:
                prev_ret_plan = None
    eff_sell_strat = str(meta.get("strategy") or sell.get("SELL_STRATEGY") or "")
    v232_sources = _apply_v232_sell_fields(
        sell,
        strategy_id=eff_sell_strat,
        code_qmt=str(sell.get("SELL_CODE") or ""),
        trade_date=trade_date,
        explicit_keys=explicit_keys,
        buy_date=buy_date,
        prev_ret_hint=prev_ret_plan,
        sell_meta=meta,
        raw_plan=raw_plan if meta.get("has_sell_plan") else None,
    )
    meta["v232_sell_strategy"] = eff_sell_strat if sell.get("SELL_CODE") else ""
    meta["v232_sell_sources"] = v232_sources

    # 强制核对快照全部可卖实盘持仓是否已纳入卖出守卫，漏配直接红灯告警
    meta["sell_guard_missing_codes"] = []
    if isinstance(snapshot, dict):
        snap_dt = str(snapshot.get("date") or snapshot.get("updated_at") or "")[:10]
        cov_c6: set[str] = set()
        if sell.get("SELL_CODE"):
            cov_c6.add(str(sell["SELL_CODE"]).split(".")[0].zfill(6))
        for bc in (sell.get("SELL_BASKET") or []):
            cov_c6.add(str(bc).split(".")[0].zfill(6))
        missing_pos = []
        for p in (snapshot.get("positions") or []):
            vol = int(p.get("volume") or 0)
            can_use = int(p.get("can_use") or 0)
            if vol <= 0 or (snap_dt == trade_date and can_use <= 0):
                continue
            c6 = str(p.get("code") or "").split(".")[0].zfill(6)
            if c6 not in cov_c6:
                meta["sell_guard_missing_codes"].append(c6)
                missing_pos.append(f"{p.get('code', c6)}({can_use}/{vol}股)")
        if missing_pos:
            warn_msg = f"⛔[SELL_GUARD_MISSING] 实盘在持 {', '.join(missing_pos)} 未配 {trade_date} tomorrow_sell_plan.json，QMT将无卖点保护！"
            meta["sell_plan_note"] += f"；{warn_msg}"
            print(warn_msg, file=sys.stderr)

    return sell, meta


def apply_v253_sell_execution_profile(
    buy: dict,
    sell: dict,
    pick_meta: dict,
    sell_meta: dict,
    trade_date: str,
    open_ret_hint: float | None = None,
) -> tuple[dict, dict]:
    """V25.4 三轨制卖单微结构配置: 统一3s起手+bid1上行拐头卖, 按纯清仓(60s)/常规换仓(15s)/迫板换仓与弱板预埋(0s)分档。"""
    if (not sell.get("SELL_CODE")) and (not sell.get("SELL_BASKET")):
        return sell, sell_meta
    b_mode = str(buy.get("BUY_MODE") or "NONE")
    raw_bs = str((pick_meta or {}).get("strategy") or buy.get("BUY_STRATEGY") or "").strip()
    b_strat = STRAT_ID_MAP.get(raw_bs, raw_bs) if raw_bs else ""
    raw_ss = str((sell_meta or {}).get("strategy") or sell.get("SELL_STRATEGY") or "").strip()
    s_strat = STRAT_ID_MAP.get(raw_ss, raw_ss) if raw_ss else ""
    if s_strat == "s_a2_tech_top2_yield":
        raw_src_s = str((sell_meta or {}).get("source_strategy") or "").strip()
        if raw_src_s:
            s_strat = STRAT_ID_MAP.get(raw_src_s, raw_src_s)

    op_ret = open_ret_hint
    if op_ret is None and isinstance(sell_meta, dict) and sell_meta.get("open_ret") is not None:
        try:
            op_ret = float(sell_meta["open_ret"])
        except (ValueError, TypeError) as exc_or:
            print(f"[WARN_V253_OPEN_RET] {sell.get('SELL_CODE')}: {exc_or}", file=sys.stderr)
            op_ret = None

    _lb_raw = sell.get("SELL_LINKED_BO_WARN_PCT")
    _lb_val = float(_lb_raw) if _lb_raw is not None else -1.0
    if b_mode == "BREAKOUT" and _lb_val >= 0.0:
        sell["SELL_OPEN_DELAY_SEC"] = 3
        sell["SELL_OPEN_UPTREND_MAX_SEC"] = 0
        sell["SELL_OPEN_INIT_LEVEL"] = "bid2"
        sell["SELL_CHASE_STEP_SEC"] = 6
        sell["SELL_HARD_FLOOR_SEC"] = 12
        sell_meta["v253_sell_profile"] = "C_BREAKOUT_LINKED_TOUCH0_BID2" if _lb_val == 0.0 else "C_BREAKOUT_LINKED_BID2"
        return sell, sell_meta

    if b_mode in ("OPEN_DIRECT", "BASKET"):
        buy_near_zt = False
        _b_op_pct = None
        if isinstance(pick_meta, dict):
            for _bk in ("open_pct", "open_ret", "buy_open_pct"):
                if pick_meta.get(_bk) is not None:
                    try:
                        _b_op_pct = float(pick_meta[_bk])
                        if abs(_b_op_pct) > 0.35:
                            _b_op_pct = _b_op_pct / 100.0
                        break
                    except (TypeError, ValueError) as exc_bo:
                        print(f"[WARN_V254_BUY_OPEN_PCT] {buy.get('BUY_CODE')}: {exc_bo}", file=sys.stderr)
        _b_ref = float(buy.get("BUY_OPEN_REF_PX") or 0.0)
        _b_lim = float(buy.get("BUY_LIMIT_PX") or 0.0)
        if _b_op_pct is not None and _b_op_pct >= 0.07:
            buy_near_zt = True
        elif _b_ref > 0.0 and _b_lim > 0.0 and ((_b_lim - _b_ref) / _b_ref) <= 0.03:
            buy_near_zt = True

        cut_px = float(sell.get("SELL_0925_CUT_BELOW") or 0.0)
        low_open_cut = bool(0.0 < cut_px < 9000.0 and op_ret is not None and op_ret < 0.0)
        weak_high_board = bool(s_strat in ("s_4to5", "s_3to4") and op_ret is not None and op_ret < 0.0)
        sell["SELL_LINKED_BO_WARN_PCT"] = -1.0
        if buy_near_zt or low_open_cut or weak_high_board:
            init_lvl = "bid3" if b_strat in ("s_5ban", "s_4to5", "s_3to4") else "bid2"
            delay_s = 0 if low_open_cut else 3
            sell["SELL_OPEN_DELAY_SEC"] = delay_s
            sell["SELL_OPEN_UPTREND_MAX_SEC"] = 0
            sell["SELL_OPEN_INIT_LEVEL"] = init_lvl
            sell["SELL_CHASE_STEP_SEC"] = 6
            sell["SELL_HARD_FLOOR_SEC"] = 12
            sell_meta["v253_sell_profile"] = f"B1_URGENT_NEARZT_{init_lvl}_D{delay_s}"
        else:
            sell["SELL_OPEN_DELAY_SEC"] = 3
            sell["SELL_OPEN_UPTREND_MAX_SEC"] = 15
            sell["SELL_OPEN_INIT_LEVEL"] = "bid1"
            sell["SELL_CHASE_STEP_SEC"] = 6
            sell["SELL_HARD_FLOOR_SEC"] = 18
            sell_meta["v253_sell_profile"] = "B2_SWAP_3S_UPTREND_CAP15"
        return sell, sell_meta

    # 场景 A0: 高危低开弱板强预埋例外(防跌停锁死), 零续持
    if s_strat in ("s_4to5", "s_3to4") and (op_ret is None or op_ret < 0.0):
        sell["SELL_OPEN_DELAY_SEC"] = 0
        sell["SELL_OPEN_UPTREND_MAX_SEC"] = 0
        sell["SELL_OPEN_INIT_LEVEL"] = "prebury"
        sell["SELL_CHASE_STEP_SEC"] = 6
        sell["SELL_HARD_FLOOR_SEC"] = 12
        sell_meta["v253_sell_profile"] = "A0_PREBURY_WEAK_BOARD"
        return sell, sell_meta
    if s_strat == "s_abn12" and op_ret is not None and op_ret < -0.01:
        sell["SELL_OPEN_DELAY_SEC"] = 0
        sell["SELL_OPEN_UPTREND_MAX_SEC"] = 0
        sell["SELL_OPEN_INIT_LEVEL"] = "prebury"
        sell["SELL_CHASE_STEP_SEC"] = 6
        sell["SELL_HARD_FLOOR_SEC"] = 12
        sell_meta["v253_sell_profile"] = "A0_ABN12_WEAK_PREBURY"
        return sell, sell_meta
    if s_strat == "s_duli_kayidong" and op_ret is not None and op_ret <= -0.05:
        sell["SELL_OPEN_DELAY_SEC"] = 0
        sell["SELL_OPEN_UPTREND_MAX_SEC"] = 0
        sell["SELL_OPEN_INIT_LEVEL"] = "prebury"
        sell["SELL_CHASE_STEP_SEC"] = 6
        sell["SELL_HARD_FLOOR_SEC"] = 12
        sell_meta["v253_sell_profile"] = "A0_KAYIDONG_WEAK_PREBURY"
        return sell, sell_meta

    # 场景 A1: 全部常规早盘卖出统一 3s起手+bid1上行拐头卖 (纯清仓上限60s; 有非联动BREAKOUT买单上限15s)
    is_bo_swap = (b_mode == "BREAKOUT")
    sell["SELL_OPEN_DELAY_SEC"] = 3
    sell["SELL_OPEN_UPTREND_MAX_SEC"] = 15 if is_bo_swap else 60
    sell["SELL_OPEN_INIT_LEVEL"] = "bid1"
    sell["SELL_CHASE_STEP_SEC"] = 6
    sell["SELL_HARD_FLOOR_SEC"] = 18 if is_bo_swap else 30
    sell_meta["v253_sell_profile"] = "A1_BO_SWAP_3S_UPTREND_CAP15" if is_bo_swap else "A1_PURE_3S_UPTREND_CAP60"
    return sell, sell_meta
