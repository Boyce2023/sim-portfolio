#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Stage 1: Parallel 8-worker individual DNA distillation for all 30 Taoguba KOLs."""
from __future__ import annotations
import json, re, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

assert "yfinance" not in sys.modules, "D12 VIOLATION"
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import stage1_dossier as ds  # noqa: E402

SIM = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio")
ROSTER_FP = SIM / "data/tgb_kol_roster.json"
HEADLESS = Path("/Users/huaichuaibeimeng/.claude/nexus/scripts/claude-headless")

ALREADY_COVERED = """已覆盖(严禁重复提出):
- S4.4现役8策略: 1to2(首板换手/封板时间/开盘甜区/题材家数)、2to3(换手/低开甜区/非一字)、3to4(高开甜区/RD049大盘红绿灯/风险7因子)、4to5(双异动余量>=12%)、独立五板(95%异动止盈)、超跌撬板、高标首阴、反攻20cm。
- 已测/在测F001..F015: F001大盘成交额缩放、F002首板前深跌洗盘、F003张家界试盘阳、F004刚破异动0-2% vs >5%、F005同题材天地板/一字跌停传染、F006高板尾盘14:30偷鸡封板、F007逆指数/顺指数×次日指数开盘、F008连续2日爆量承接、F009突破20日最高连板高度、F010双主线热题材叠加、F011同题材独苗孤立板/被卡小弟、F012同题材领跌核心昨大面今深水、F013近5日破异动标的次日反馈率、F014跌停>=20家出清拐点/普反防分歧、F015昨分歧+今0-3%弱转强。
- 可用SFC/T2列: open/high/low/close/ret/open_ret/intraday_ret/amt_yi/turn_pct/float_mv_yi/lock_top10_pct/real_free_mcap_yi/ret_5d/10d/20d/60d/dd_from_20d_high/dist_ma5/20/60/turn_20d_mean/amt_20d_mean/is_zt/is_yizi/is_dt/streak/zt_cnt_20d/60d/seal_ratio/first_seal_hhmm/reopen_cnt/lhb_inst/youzi/quant/lasa/north/rzye_yi/rzjme_yi/rz_amt_share/reg_risk_10d/zdjk_active/tox_90d/fund_cnt/top50_pm_cnt + T2题材强弱/涨跌停宽度/大票中军净家数。"""


def distill_one(idx: int, item: dict, dossier: str) -> tuple[int, str, Path, dict | None]:
    kol, uid, tier = item["kol"], str(item["uid"]), item["tier"]
    safe = re.sub(r"[^\w\u4e00-\u9fff]+", "_", kol)
    out_fp = HERE / f"kol_{idx:02d}_{safe}.json"
    if out_fp.exists() and out_fp.stat().st_size > 200:
        return idx, kol, out_fp, json.loads(out_fp.read_text(encoding="utf-8"))
    effort = "high" if tier in ("core_attack", "defense_regime") or kol in ("朱雀路作手", "偶特慢慢") else "medium"
    prompt = f"""你是买方A股策略蒸馏分析师。请严格基于下面这位【单一游资】自己的真实发文、跟帖与PIT盈亏证据，逐人独立拆解他的独门交易DNA，严禁套模板或与其他游资混为一谈！只输出单个严格合法JSON对象，无多余文字。
{ALREADY_COVERED}

{dossier}

输出严格JSON结构:
{{
  "kol": "{kol}", "uid": "{uid}", "tier": "{tier}",
  "unique_persona_summary": "一句话点出此人与其余29人最本质的风格差异",
  "unique_entry_add_logic": [{{"rule": "具体买点/加仓逻辑", "evidence": "具体日期/股票/原话证据"}}],
  "unique_veto_avoid_logic": [{{"rule": "具体否决/避坑/拉黑逻辑", "evidence": "具体日期/股票/原话证据"}}],
  "unique_exit_logic": [{{"rule": "具体卖点/止盈止损逻辑", "evidence": "具体证据或标明未披露"}}],
  "unique_regime_sector_logic": [{{"rule": "此人判断大盘量能/情绪周期/板块切换的独特方法", "evidence": "具体证据"}}],
  "new_quantifiable_factors": [
    {{
      "target_seat": "astock或astock2",
      "factor_name": "简明因子名(绝不与S4.4和F001..F015重复)",
      "expected_dir": "POS或REV",
      "time_class": "A_盘前T-1或B_0925竞价",
      "formula_pit": "用具体SFC/T2列写清楚可代码化的严格PIT公式",
      "rationale_and_evidence": "为什么这是此人独有信号及对应大赚/避坑证据"
    }}
  ],
  "astock2_midterm_clues": ["若此人涉及趋势中军/二波/板块轮动/机构抱团/主线持续性线索则列出，无则空数组"]
}}"""
    for attempt in range(2):
        try:
            r = subprocess.run([str(HEADLESS), "--model", "hydrogen", "--effort", effort, "-t", "95"], input=prompt, capture_output=True, text=True, timeout=110)
            m = re.search(r"\{[\s\S]*\}", (r.stdout or "").strip())
            if not m:
                continue
            obj = json.loads(m.group(0))
            out_fp.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
            return idx, kol, out_fp, obj
        except Exception as exc:
            if attempt == 1:
                print(f"  [WARN] kol_{idx:02d} {kol} failed: {exc}", flush=True)
    return idx, kol, out_fp, None


def main() -> int:
    t0 = time.time()
    roster = json.loads(ROSTER_FP.read_text(encoding="utf-8"))
    oc, vw, mk, fr = ds.load_all_sources()
    dossiers = [(i + 1, r, ds.build_kol_dossier(r["kol"], str(r["uid"]), r["tier"], oc, vw, mk, fr)) for i, r in enumerate(roster)]
    print(f"[STAGE1] Distilling {len(dossiers)} KOLs with 8 parallel workers...", flush=True)
    results = {}
    with ThreadPoolExecutor(max_workers=8) as ex:
        futs = [ex.submit(distill_one, i, r, d) for i, r, d in dossiers]
        for fut in as_completed(futs):
            idx, kol, fp, obj = fut.result()
            results[idx] = (kol, fp, obj)
            print(f"  done {len(results)}/30: kol_{idx:02d} {kol} ok={obj is not None} n_factors={len(obj.get('new_quantifiable_factors', [])) if obj else 0} ({time.time()-t0:.1f}s)", flush=True)
    # Build consolidated summary MD
    md = ["# 淘股吧 30 位游资逐人独立策略 DNA 档案总汇（2026-12-10）\n"]
    a1_f, a2_f = [], []
    for idx in sorted(results):
        kol, fp, obj = results[idx]
        if not obj:
            md.append(f"## {idx:02d}. {kol}（解析失败）\n"); continue
        md.append(f"## {idx:02d}. {kol}（`{obj.get('tier','')}` | `{fp.name}`）\n- 核心差异：{obj.get('unique_persona_summary','')}")
        for k, lbl in (("unique_entry_add_logic", "入场/加仓"), ("unique_veto_avoid_logic", "否决/避坑"), ("unique_exit_logic", "卖点"), ("unique_regime_sector_logic", "大盘/板块")):
            items = obj.get(k) or []
            if items:
                md.append(f"- {lbl}：" + "；".join(f"{x.get('rule','')}（{str(x.get('evidence',''))[:60]}）" for x in items[:3]))
        for f in (obj.get("new_quantifiable_factors") or []):
            rec = {**f, "kol": kol, "tier": obj.get("tier", "")}
            (a1_f if str(f.get("target_seat", "")).startswith("astock2") is False else a2_f).append(rec)
            md.append(f"  * 新因子[{f.get('target_seat')}/{f.get('expected_dir')}] **{f.get('factor_name')}**：`{f.get('formula_pit')}`")
        md.append("")
    (HERE / "ALL_30_KOL_INDIVIDUAL_DNA.md").write_text("\n".join(md), encoding="utf-8")
    (HERE / "candidate_factors_raw.json").write_text(json.dumps({"astock": a1_f, "astock2": a2_f}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[STAGE1 DONE] ok={sum(1 for _,_,o in results.values() if o)}/30 astock_raw={len(a1_f)} astock2_raw={len(a2_f)} ({time.time()-t0:.1f}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
