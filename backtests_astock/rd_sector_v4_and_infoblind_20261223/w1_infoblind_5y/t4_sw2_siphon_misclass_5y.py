#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""t4_sw2_siphon_misclass_5y.py — Blind Spot 4: SW2 >= 4B siphon misclassification (20cm_l4_v11 & 20cm_l1_lowopen)."""
from __future__ import annotations

import datetime as dt_mod
import pickle
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common_w1 as cw  # noqa: E402
import t1_e02_synonyms_5y as t1  # noqa: E402

# Map common SW2 names to mainop keywords to test whether the 4B+ leader's mainop matches its SW2
SW2_MAINOP_KW: dict[str, tuple[str, ...]] = {
    "房地产开发": ("房地产", "地产", "商品房", "住宅", "物业", "开发", "园区"),
    "房地产服务": ("物业", "房产", "中介", "招商", "园区", "租赁"),
    "电力": ("发电", "电力", "火电", "水电", "核电", "风电", "光伏", "售电", "供电", "热电"),
    "化学制药": ("制药", "原料药", "制剂", "药", "医药", "胶囊", "注射"),
    "中药": ("中药", "中成药", "药", "饮片", "颗粒", "制药"),
    "医疗器械": ("器械", "耗材", "诊断", "医疗", "医用", "试剂", "影像", "设备"),
    "生物制品": ("生物", "疫苗", "血制品", "抗体", "重组", "蛋白", "药"),
    "半导体": ("半导体", "芯片", "集成电路", "晶圆", "封装", "测试", "硅片", "电子"),
    "软件开发": ("软件", "信息", "IT", "系统", "云计算", "SaaS", "技术服务", "平台"),
    "IT服务": ("软件", "信息", "IT", "服务", "运维", "集成", "数据", "云"),
    "计算机设备": ("服务器", "计算机", "终端", "设备", "硬件", "存储", "网络", "信息"),
    "通信设备": ("通信", "光模块", "光通信", "基站", "光纤", "射频", "交换机", "网络", "天线"),
    "光学光电子": ("光学", "镜头", "面板", "显示", "LED", "LCD", "OLED", "光电", "模组"),
    "消费电子": ("消费电子", "声学", "模组", "结构件", "充电", "终端", "电子", "散热", "耳机"),
    "元件": ("PCB", "电路板", "电容", "电阻", "电感", "元件", "电子", "基板", "铜箔"),
    "自动化设备": ("自动化", "机器人", "工业", "装备", "智能", "控制", "伺服", "PLC", "设备"),
    "专用设备": ("设备", "机械", "装备", "制造", "仪器", "自动化"),
    "通用设备": ("设备", "机械", "泵", "阀", "轴承", "压缩机", "减速", "铸", "锻", "模具"),
    "电机": ("电机", "马达", "电驱", "定子", "转子", "伺服", "微特电机"),
    "汽车零部件": ("汽车", "汽配", "零部件", "底盘", "转向", "制动", "热管理", "座椅", "内饰", "轮胎", "电机"),
    "电池": ("电池", "锂电", "正极", "负极", "电解液", "隔膜", "储能", "电芯", "PACK"),
    "光伏设备": ("光伏", "硅片", "电池片", "组件", "逆变器", "太阳能", "胶膜"),
    "电网设备": ("电网", "变压器", "开关", "特高压", "配电", "电缆", "电表", "电气", "电力"),
    "航空装备": ("航空", "航发", "无人机", "飞机", "导弹", "军工", "雷达", "国防"),
    "军工电子": ("雷达", "军工", "电子", "微波", "射频", "集成电路", "通信", "国防"),
    "航天装备": ("航天", "卫星", "火箭", "北斗", "遥感", "导弹"),
    "化学制品": ("化工", "化学", "树脂", "涂料", "助剂", "材料", "硅", "氟", "精细"),
    "化学原料": ("化工", "氯碱", "纯碱", "酸", "碱", "原料", "化学", "气体", "化肥"),
    "塑料": ("塑料", "树脂", "膜", "管", "粒子", "改性", "高分子", "EVA"),
    "工业金属": ("铜", "铝", "铅", "锌", "锡", "镍", "金属", "冶炼", "加工", "矿"),
    "小金属": ("稀土", "钨", "钼", "钴", "锂", "锗", "镓", "锑", "钛", "镁", "矿", "金属"),
    "贵金属": ("黄金", "金", "白银", "银", "贵金属", "矿", "冶炼"),
    "煤炭开采": ("煤炭", "原煤", "动力煤", "焦煤", "采煤", "焦炭", "煤"),
    "纺织制造": ("纺织", "纱线", "面料", "印染", "棉", "纤维", "布"),
    "服装家纺": ("服装", "服饰", "家纺", "鞋", "羽绒", "床上", "纺织"),
    "食品加工": ("食品", "肉", "乳", "调味", "水产", "速冻", "休闲", "零食", "粮"),
    "白色家电": ("空调", "冰箱", "洗衣机", "家电", "电器", "压缩机"),
    "小家电": ("小家电", "吸尘器", "厨电", "家电", "电器", "电机"),
    "一般零售": ("零售", "百货", "超市", "商超", "商品销售", "商业", "连锁"),
    "互联网电商": ("电商", "互联网", "零售", "营销", "软件", "平台", "贸易"),
    "传媒": ("传媒", "影视", "广告", "出版", "图书", "游戏", "营销", "文化", "内容"),
    "出版": ("出版", "图书", "教材", "期刊", "印刷", "发行"),
    "游戏": ("游戏", "手游", "网游", "互动娱乐", "电竞"),
    "基础建设": ("工程", "施工", "建筑", "基建", "路桥", "市政", "水利"),
    "装修装饰": ("装饰", "装修", "幕墙", "工程", "设计", "建筑"),
    "建筑材料": ("水泥", "玻璃", "建材", "管材", "防水", "陶瓷", "混凝土", "石膏"),
    "物流": ("物流", "快递", "货运", "仓储", "供应链", "运输"),
    "航运港口": ("航运", "港口", "海运", "集装箱", "装卸", "船", "货运"),
    "环境治理": ("环保", "污水", "水处理", "垃圾", "固废", "危废", "环境", "环卫", "监测"),
}


def load_sw2_pit() -> dict[str, list[tuple[str, str, str]]]:
    sw = pd.read_parquet(cw.SW_PIT_PQ, columns=["code", "sw2", "start_date", "end_date"])
    sw["c6"] = sw["code"].astype(str).str[:6].str.zfill(6)
    sw["sd"] = sw["start_date"].astype(str).str[:10]
    sw["ed"] = sw["end_date"].fillna("9999-12-31").astype(str).str[:10]
    by_c: dict[str, list[tuple[str, str, str]]] = defaultdict(list)
    for r in sw.itertuples(index=False):
        by_c[r.c6].append((r.sd, r.ed, str(r.sw2)))
    return by_c


def get_sw2_at(c6: str, dt: str, sw_map: dict[str, list[tuple[str, str, str]]]) -> str:
    for sd, ed, nm in sw_map.get(c6, ()):
        if sd <= dt <= ed:
            return nm
    return ""


def get_active_kpl_plates(c6: str, sig_date: str, kpl_evs: dict[str, list[tuple[int, str]]], lookback_days: int = 180) -> set[str]:
    epoch = dt_mod.date(1970, 1, 1).toordinal()
    u_sd = dt_mod.date.fromisoformat(sig_date).toordinal() - epoch
    lo_u = u_sd - lookback_days
    return {pn for u, pn in kpl_evs.get(c6, ()) if lo_u <= u <= u_sd}


def main() -> None:
    ssot = cw.load_ssot()
    hs300 = ssot["hs300_map"]
    w3_pkl = cw.SIM / "backtests_astock/rd_s62_comprehensive_score_and_gate_audit_20261217/w3_hard_gates_20cm/_cache_w3_20cm_gates.pkl"
    with open(w3_pkl, "rb") as f:
        w3 = pickle.load(f)

    df_l4 = w3["df_l4"].copy()
    df_l1 = w3["df_l1"].copy()
    for d in (df_l4, df_l1):
        d["code6"] = d["code6"].astype(str).str.zfill(6)
        d["sig_date"] = d["sig_date"].astype(str).str[:10]
        d["buy_date"] = d["buy_date"].astype(str).str[:10]

    sub_l4 = df_l4[df_l4["sw2_max_stk"] >= 4].copy()
    sub_l1 = df_l1[df_l1["sw2_max_stk"] >= 4].copy()
    print(f"w3 sw2_max_stk>=4 rows: L4={len(sub_l4)} | L1={len(sub_l1)}")

    need_sds = sorted(set(sub_l4["sig_date"]) | set(sub_l1["sig_date"]))
    print(f"Loading SFC streaks ONLY for {len(need_sds)} sig_dates (explicit columns)...")
    sfc = pq.read_table(
        cw.SFC_PQ,
        columns=["date", "code6", "name", "streak", "is_zt"],
        filters=[("date", "in", need_sds), ("streak", ">=", 4)],
    ).to_pandas()
    sfc["date"] = sfc["date"].astype(str).str[:10]
    sfc["code6"] = sfc["code6"].astype(str).str.zfill(6)
    print(f"Loaded SFC streak>=4 rows: {len(sfc)}")

    sw_map = load_sw2_pit()
    sfc["sw2"] = [get_sw2_at(c, d, sw_map) for c, d in zip(sfc["code6"], sfc["date"])]
    # Build (sig_date, sw2) -> list of 4B+ leaders (code6, name, streak)
    leaders_by_ds: dict[tuple[str, str], list[tuple[str, str, int]]] = defaultdict(list)
    for r in sfc.itertuples(index=False):
        if r.sw2:
            leaders_by_ds[(r.date, r.sw2)].append((r.code6, str(r.name), int(r.streak)))

    print("Loading KPL 5Y plates + CB mainop for target & leader codes...")
    _, kpl = t1.load_kpl_history()
    kpl_evs = t1.build_stock_kpl_events(kpl)
    all_codes = set(sub_l4["code6"]) | set(sub_l1["code6"]) | set(sfc["code6"])
    mp_by_c, _ = t1.load_cb_for_codes(all_codes)

    def check_leader_cb_matches_sw2(lc6: str, sd: str, sw2_nm: str) -> tuple[bool | None, str]:
        grp = mp_by_c.get(lc6)
        if grp is None or grp.empty:
            return None, "NO_CB"
        sub = grp[grp["pdate"] <= sd]
        if sub.empty:
            return None, "NO_CB"
        g2 = sub[sub["pdate"] == sub["pdate"].max()]
        g3 = g2[g2["rdate"] == g2["rdate"].max()]
        if (g3["is_prod"] == 1).any():
            g3 = g3[g3["is_prod"] == 1]
        # Top product item(s) with revenue_pct >= 0.25 or top1
        g3 = g3.sort_values("revenue_pct", ascending=False)
        top_nm = str(g3.iloc[0]["item_name"])
        top_pct = float(g3.iloc[0]["revenue_pct"]) if pd.notna(g3.iloc[0]["revenue_pct"]) else 0.0
        # Build keywords for sw2
        kws = SW2_MAINOP_KW.get(sw2_nm)
        if not kws:
            stem = sw2_nm.replace("Ⅱ", "").replace("II", "")
            kws = (stem[:2], stem) if len(stem) >= 2 else (stem,)
        # Match if ANY product with rev_pct >= 0.20 (or top1) matches sw2 keywords
        hit = False
        for r in g3.itertuples(index=False):
            pct = float(r.revenue_pct) if pd.notna(r.revenue_pct) else 0.0
            if pct >= 0.20 or str(r.item_name) == top_nm:
                if any(kw in str(r.item_name) for kw in kws):
                    hit = True
                    break
        return hit, f"{top_nm}({top_pct*100:.0f}%)"

    def analyze_leg(df_full: pd.DataFrame, leg_name: str, non_sw2_gates: list[str], score_thr: float | None) -> pd.DataFrame:
        sub = df_full[df_full["sw2_max_stk"] >= 4].copy()
        # Flag whether SW2 was the SOLE blocking hard gate
        non_ok = pd.Series(True, index=sub.index)
        for gc in non_sw2_gates:
            if gc in sub.columns:
                non_ok &= sub[gc].fillna(False).astype(bool)
        if score_thr is not None and "score" in sub.columns:
            sc_ok = pd.to_numeric(sub["score"], errors="coerce") >= score_thr
        else:
            sc_ok = pd.Series(True, index=sub.index)
        sub["sole_sw2_blocked"] = (non_ok & sc_ok).astype(int)
        sub["non_sw2_ok"] = non_ok.astype(int)

        rows = []
        for r in sub.itertuples(index=False):
            sd, c6 = r.sig_date, r.code6
            raw_sw = getattr(r, "sw2", "")
            sw2_nm = "" if (raw_sw is None or (isinstance(raw_sw, float) and np.isnan(raw_sw)) or str(raw_sw) == "nan") else str(raw_sw)
            if not sw2_nm:
                sw2_nm = get_sw2_at(c6, sd, sw_map)
            lds = leaders_by_ds.get((sd, sw2_nm), [])
            # Exclude self just in case
            lds_other = [x for x in lds if x[0] != c6]
            lds_use = lds_other if lds_other else lds
            t_prim, _, _ = t1.get_primary_plate_pit(c6, sd, kpl_evs, str(getattr(r, "plate", "") or ""))
            t_set = get_active_kpl_plates(c6, sd, kpl_evs, 180)

            if not lds_use:
                # Try to find if sw2_nm differs from PIT lookup (debug)
                rows.append({
                    "leg": leg_name, "buy_date": r.buy_date, "exit_date": str(r.exit_date)[:10],
                    "sig_date": sd, "window": cw.assign_window(r.buy_date),
                    "code6": c6, "name": str(r.name), "sw2": sw2_nm, "sw2_max_stk": int(r.sw2_max_stk),
                    "target_kpl_prim": t_prim, "leader_codes": "", "leader_names": "", "leader_kpl_prims": "",
                    "leader_top_mainop": "", "leader_found": 0,
                    "kpl_prim_mismatch": np.nan, "kpl_any_overlap": np.nan, "leader_cb_sw2_match": np.nan,
                    "misclass_kpl_no_overlap": np.nan, "misclass_cb_sw2": np.nan,
                    "sole_sw2_blocked": int(r.sole_sw2_blocked), "non_sw2_ok": int(r.non_sw2_ok),
                    "score": float(r.score) if pd.notna(r.score) else np.nan,
                    "net_ret": float(r.net_ret) if pd.notna(r.net_ret) else np.nan,
                })
                continue

            lds_use.sort(key=lambda x: -x[2])
            l_codes = [x[0] for x in lds_use]
            l_names = [f"{x[1]}({x[2]}B)" for x in lds_use]
            l_prims = []
            l_any_ov = False
            l_prim_match = False
            l_cb_matches = []
            l_cb_descs = []
            for lc, ln, lstk in lds_use:
                lp, _, _ = t1.get_primary_plate_pit(lc, sd, kpl_evs, "")
                l_prims.append(lp)
                l_set = get_active_kpl_plates(lc, sd, kpl_evs, 180)
                if lp and t_prim and lp == t_prim:
                    l_prim_match = True
                if t_set & l_set:
                    l_any_ov = True
                cbm, cbd = check_leader_cb_matches_sw2(lc, sd, sw2_nm)
                l_cb_matches.append(cbm)
                l_cb_descs.append(cbd)

            # Leader CB matches SW2 if ANY 4B+ leader matches SW2; False if ALL known leaders mismatch SW2
            known_cb = [x for x in l_cb_matches if x is not None]
            cb_sw2_ok = (any(known_cb) if known_cb else None)
            rows.append({
                "leg": leg_name, "buy_date": r.buy_date, "exit_date": str(r.exit_date)[:10],
                "sig_date": sd, "window": cw.assign_window(r.buy_date),
                "code6": c6, "name": str(r.name), "sw2": sw2_nm, "sw2_max_stk": int(r.sw2_max_stk),
                "target_kpl_prim": t_prim, "leader_codes": ",".join(l_codes),
                "leader_names": ",".join(l_names), "leader_kpl_prims": ",".join(l_prims),
                "leader_top_mainop": ",".join(l_cb_descs), "leader_found": 1,
                "kpl_prim_mismatch": int(not l_prim_match),
                "kpl_any_overlap": int(l_any_ov),
                "leader_cb_sw2_match": (int(cb_sw2_ok) if cb_sw2_ok is not None else np.nan),
                "misclass_kpl_no_overlap": int(not l_any_ov),
                "misclass_cb_sw2": (int(not cb_sw2_ok) if cb_sw2_ok is not None else 0),
                "sole_sw2_blocked": int(r.sole_sw2_blocked), "non_sw2_ok": int(r.non_sw2_ok),
                "score": float(r.score) if pd.notna(r.score) else np.nan,
                "net_ret": float(r.net_ret) if pd.notna(r.net_ret) else np.nan,
            })
        return pd.DataFrame(rows)

    l4_non_sw2 = ["gate_f061", "gate_halt16", "gate_ice3", "gate_ov", "gate_b2", "gate_a1", "gate_a2", "gate_halt10", "gate_a3", "gate_a4", "gate_tox", "gate_open"]
    l1_non_sw2 = ["gate_ov", "gate_a1", "gate_a2", "gate_halt10", "gate_a3", "gate_a4", "gate_tox"]
    res_l4 = analyze_leg(df_l4, "20cm_l4_v11", l4_non_sw2, 70.0)
    res_l1 = analyze_leg(df_l1, "20cm_l1_lowopen", l1_non_sw2, None)
    # Check L1 threshold col in df_l1
    if "gates_ok_w3a" in df_l1.columns:
        print("L1 gates_ok_w3a count:", int(df_l1["gates_ok_w3a"].sum()), "score range:", df_l1["score"].min(), df_l1["score"].max())
    # Also check L4 Rank-1 sole SW2 blocked (no Rank-1 already passing on that day)
    l4_ok_days = set(df_l4[df_l4["gates_ok_w3a"].fillna(False).astype(bool) & (pd.to_numeric(df_l4["score"], errors="coerce") >= 70.0)]["buy_date"])
    res_l4["day_empty_wo_sw2"] = (~res_l4["buy_date"].isin(l4_ok_days)).astype(int)

    all_res = pd.concat([res_l4, res_l1], ignore_index=True)
    all_res.to_csv(cw.OUT_DIR / "t4_sw2_siphon_detail.csv", index=False)

    print("\n=== LEADER MATCH COVERAGE & 000573 CHECK ===")
    for leg, d in [("20cm_l4_v11", res_l4), ("20cm_l1_lowopen", res_l1)]:
        fnd = d[d["leader_found"] == 1]
        print(f"  {leg}: total={len(d)} | leader_found={len(fnd)} | sole_sw2_blocked={d['sole_sw2_blocked'].sum()} | kpl_prim_mismatch={int(fnd['kpl_prim_mismatch'].sum())} | kpl_no_overlap={int(fnd['misclass_kpl_no_overlap'].sum())} | leader_cb_sw2_mismatch={int((fnd['leader_cb_sw2_match']==0).sum())}")
    c573 = all_res[all_res["leader_codes"].astype(str).str.contains("000573", na=False)]
    print(f"\n000573 (粤宏远A) leader cases: {len(c573)}")
    if len(c573):
        print(c573[["leg", "buy_date", "code6", "name", "sw2", "target_kpl_prim", "leader_names", "leader_kpl_prims", "leader_top_mainop", "sole_sw2_blocked", "net_ret"]].to_string(index=False))

    # D15 evaluation
    d15_rows = []
    for leg, d in [("20cm_l4_v11", res_l4), ("20cm_l1_lowopen", res_l1)]:
        for scope_nm, sc_mk in [("ALL_SW2_GE4", d["leader_found"] == 1), ("SOLE_SW2_BLOCKED", (d["leader_found"] == 1) & (d["sole_sw2_blocked"] == 1))]:
            ds = d[sc_mk]
            if ds.empty:
                continue
            for tag, mk in [
                ("TOTAL", pd.Series(True, index=ds.index)),
                ("KPL_PRIM_MATCH", ds["kpl_prim_mismatch"] == 0),
                ("KPL_PRIM_MISMATCH", ds["kpl_prim_mismatch"] == 1),
                ("KPL_ANY_OVERLAP", ds["kpl_any_overlap"] == 1),
                ("KPL_NO_OVERLAP", ds["kpl_any_overlap"] == 0),
                ("LEADER_CB_SW2_MATCH", ds["leader_cb_sw2_match"] == 1),
                ("LEADER_CB_SW2_MISMATCH", ds["leader_cb_sw2_match"] == 0),
                ("MISCLASS_EITHER_NO_OV_OR_CB", (ds["kpl_any_overlap"] == 0) | (ds["leader_cb_sw2_match"] == 0)),
            ]:
                grp = ds[mk]
                for wn, lo, hi in cw.WINDOWS:
                    m = cw.calc_d15_metrics(grp, hs300, score_col="score", win_lo=lo, win_hi=hi)
                    d15_rows.append({"leg": leg, "scope": scope_nm, "bucket": tag, "window": wn, **m})
        if leg == "20cm_l4_v11":
            # Also check specifically sole SW2 blocked on otherwise-EMPTY days!
            ds_emp = d[(d["leader_found"] == 1) & (d["sole_sw2_blocked"] == 1) & (d["day_empty_wo_sw2"] == 1)]
            for tag, mk in [
                ("TOTAL", pd.Series(True, index=ds_emp.index)),
                ("KPL_NO_OVERLAP", ds_emp["kpl_any_overlap"] == 0),
                ("LEADER_CB_SW2_MISMATCH", ds_emp["leader_cb_sw2_match"] == 0),
                ("MISCLASS_EITHER", (ds_emp["kpl_any_overlap"] == 0) | (ds_emp["leader_cb_sw2_match"] == 0)),
                ("TRUE_SIPHON_BOTH_OK", (ds_emp["kpl_any_overlap"] == 1) & (ds_emp["leader_cb_sw2_match"] != 0)),
            ]:
                grp = ds_emp[mk]
                for wn, lo, hi in cw.WINDOWS:
                    m = cw.calc_d15_metrics(grp, hs300, score_col="score", win_lo=lo, win_hi=hi)
                    d15_rows.append({"leg": leg, "scope": "SOLE_SW2_EMPTY_DAY", "bucket": tag, "window": wn, **m})

    df_d15 = pd.DataFrame(d15_rows)
    df_d15.to_csv(cw.OUT_DIR / "t4_sw2_siphon_d15.csv", index=False)

    print("\n=== L4 SOLE_SW2_BLOCKED & SOLE_SW2_EMPTY_DAY D15 ===")
    show = df_d15[(df_d15["leg"] == "20cm_l4_v11") & (df_d15["scope"].isin(["SOLE_SW2_BLOCKED", "SOLE_SW2_EMPTY_DAY", "ALL_SW2_GE4"]))]
    print(show[(show["n"] > 0) & (show["bucket"].isin(["TOTAL", "KPL_NO_OVERLAP", "KPL_ANY_OVERLAP", "LEADER_CB_SW2_MISMATCH", "LEADER_CB_SW2_MATCH", "MISCLASS_EITHER_NO_OV_OR_CB", "MISCLASS_EITHER", "TRUE_SIPHON_BOTH_OK"]))][
        ["scope", "bucket", "window", "n", "wr_pct", "mean_pct", "med_pct", "ss_comp_pct", "ss_mdd_pct", "ss_excess_hs300_pct"]
    ].to_string(index=False))

    print("\n=== L4 SOLE_SW2_BLOCKED INDIVIDUAL TRADES ===")
    l4_sb = res_l4[res_l4["sole_sw2_blocked"] == 1].sort_values("buy_date")
    print(l4_sb[["buy_date", "code6", "name", "sw2", "target_kpl_prim", "leader_names", "leader_kpl_prims", "leader_top_mainop", "kpl_any_overlap", "leader_cb_sw2_match", "day_empty_wo_sw2", "net_ret"]].to_string(index=False))

    print("\n=== L1 SOLE_SW2_BLOCKED D15 ===")
    show1 = df_d15[(df_d15["leg"] == "20cm_l1_lowopen") & (df_d15["scope"] == "SOLE_SW2_BLOCKED")]
    print(show1[show1["n"] > 0][["bucket", "window", "n", "wr_pct", "mean_pct", "med_pct", "ss_comp_pct", "ss_excess_hs300_pct"]].to_string(index=False))


if __name__ == "__main__":
    main()
