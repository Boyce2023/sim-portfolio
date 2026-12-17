#encoding:gbk
"""
中金财富大 QMT 免费历史 1分钟线 / tick 年限探针 (qmt_1m_probe_v1)
===============================================================
硬安全原则:
  - 零交易代码: 全文不含任何下单/撤单函数, 仅测试行情历史读取年限
  - 一次性运行: init() 内跑完 6 个样本年份即结束, 结果写回 Mac 共享目录 qmt_bridge
"""
from datetime import datetime
import json
import os

BRIDGE_DIR = r"\\tsclient\qmt_bridge"
TEST_CODE = "000001.SZ"
TEST_DATES = [
    ("2021", "20210615092500", "20210615150500"),
    ("2022", "20220615092500", "20220615150500"),
    ("2023", "20230615092500", "20230615150500"),
    ("2024", "20240614092500", "20240614150500"),
    ("2025", "20250616092500", "20250616150500"),
    ("2026", "20261201092500", "20261201150500"),
]


def _log(msg):
    print("[{0}][1M_PROBE] {1}".format(datetime.now().strftime("%H:%M:%S"), msg))


def _summarize_obj(obj):
    if obj is None:
        return {"rows": 0, "type": "None"}
    try:
        if isinstance(obj, dict):
            if TEST_CODE in obj:
                sub = obj[TEST_CODE]
                return _summarize_obj(sub)
            return {"rows": len(obj), "type": "dict", "keys": list(obj.keys())[:5]}
        if hasattr(obj, "shape"):
            n = int(obj.shape[0])
            cols = list(obj.columns)[:6] if hasattr(obj, "columns") else []
            first_idx = str(obj.index[0]) if (n > 0 and hasattr(obj, "index")) else ""
            last_idx = str(obj.index[-1]) if (n > 0 and hasattr(obj, "index")) else ""
            return {"rows": n, "type": type(obj).__name__, "cols": cols, "first": first_idx, "last": last_idx}
        return {"rows": len(obj), "type": type(obj).__name__, "sample": str(obj[:1])[:120]}
    except Exception as e:
        return {"rows": -1, "type": type(obj).__name__, "err": str(e)}


def _probe_via_ctx(ContextInfo, period):
    res = {}
    dl_fn = getattr(ContextInfo, "download_history_data", None)
    gm_fn = getattr(ContextInfo, "get_market_data_ex", None)
    res["has_download"] = callable(dl_fn)
    res["has_get_market_data_ex"] = callable(gm_fn)
    if not callable(gm_fn):
        return res
    for yr, s_dt, e_dt in TEST_DATES:
        item = {}
        if callable(dl_fn):
            try:
                dl_fn(TEST_CODE, period, s_dt[:8], e_dt[:8])
                item["dl_ok"] = True
            except Exception as e:
                item["dl_err"] = str(e)
        try:
            data = gm_fn([], [TEST_CODE], period=period, start_time=s_dt, end_time=e_dt, count=-1, dividend_type="none", fill_data=False)
            item["data"] = _summarize_obj(data)
        except Exception as e:
            item["err"] = str(e)
        res[yr] = item
    return res


def _probe_via_xtdata(period):
    try:
        from xtquant import xtdata
    except Exception as e:
        return {"import_err": str(e)}
    res = {"import_ok": True}
    for yr, s_dt, e_dt in TEST_DATES:
        item = {}
        try:
            xtdata.download_history_data(TEST_CODE, period=period, start_time=s_dt[:8], end_time=e_dt[:8])
            item["dl_ok"] = True
        except Exception as e:
            item["dl_err"] = str(e)
        try:
            data = xtdata.get_market_data_ex([], [TEST_CODE], period=period, start_time=s_dt, end_time=e_dt, count=-1, dividend_type="none", fill_data=False)
            item["data"] = _summarize_obj(data)
        except Exception as e:
            item["err"] = str(e)
        res[yr] = item
    return res


def init(ContextInfo):
    _log("开始探测中金大QMT免费历史 1m 与 tick 可回溯年限...")
    out = {
        "ran_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "test_code": TEST_CODE,
        "ctx_1m": _probe_via_ctx(ContextInfo, "1m"),
        "ctx_tick": _probe_via_ctx(ContextInfo, "tick"),
        "xtdata_1m": _probe_via_xtdata("1m"),
        "xtdata_tick": _probe_via_xtdata("tick"),
    }
    try:
        out_path = os.path.join(BRIDGE_DIR, "qmt_1m_probe_result.json")
        with open(out_path, "wb") as f:
            f.write(json.dumps(out, ensure_ascii=False, indent=2).encode("utf-8"))
        _log("探测完成! 结果已写入 {0}".format(out_path))
    except Exception as e:
        _log("写入共享目录失败: {0}".format(e))


def handlebar(ContextInfo):
    pass
