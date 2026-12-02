#encoding:gbk
"""
中金财富大 QMT 免费 1分钟线 / tick 逐年探针 v2 (零超时版)
======================================================
- 零交易代码; 每秒只测1个年份并实时落盘到 Mac qmt_bridge, 彻底避免 init() 超时
"""
from datetime import datetime
import json
import os

BRIDGE_DIR = r"\\tsclient\qmt_bridge"
TEST_CODE = "000001.SZ"
TASKS = [
    ("1m", "2026", "20261201092500", "20261201150500"),
    ("1m", "2025", "20250616092500", "20250616150500"),
    ("1m", "2024", "20240614092500", "20240614150500"),
    ("1m", "2023", "20230615092500", "20230615150500"),
    ("1m", "2022", "20220615092500", "20220615150500"),
    ("1m", "2021", "20210615092500", "20210615150500"),
    ("tick", "2026", "20261201092500", "20261201150500"),
    ("tick", "2025", "20251201092500", "20251201150500"),
    ("tick", "2024", "20241202092500", "20241202150500"),
]

_ST = {"idx": 0, "done": False, "results": []}


def _log(msg):
    print("[{0}][1M_PROBE_V2] {1}".format(datetime.now().strftime("%H:%M:%S"), msg))


def _save():
    out = {
        "updated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "test_code": TEST_CODE,
        "done": _ST["done"],
        "progress": "{0}/{1}".format(_ST["idx"], len(TASKS)),
        "results": _ST["results"],
    }
    try:
        with open(os.path.join(BRIDGE_DIR, "qmt_1m_probe_result.json"), "wb") as f:
            f.write(json.dumps(out, ensure_ascii=False, indent=2).encode("utf-8"))
    except Exception as e:
        _log("写盘失败: {0}".format(e))


def _summ(obj):
    if obj is None:
        return {"rows": 0}
    try:
        if isinstance(obj, dict) and TEST_CODE in obj:
            return _summ(obj[TEST_CODE])
        if hasattr(obj, "shape"):
            n = int(obj.shape[0])
            f0 = str(obj.index[0]) if (n > 0 and hasattr(obj, "index")) else ""
            f1 = str(obj.index[-1]) if (n > 0 and hasattr(obj, "index")) else ""
            return {"rows": n, "first": f0, "last": f1}
        return {"rows": len(obj), "type": type(obj).__name__}
    except Exception as e:
        return {"rows": -1, "err": str(e)}


def init(ContextInfo):
    _ST["idx"] = 0
    _ST["done"] = False
    _ST["results"] = []
    _log("启动逐年探针 v2 (共{0}项, 零阻塞防超时)".format(len(TASKS)))
    _save()
    ContextInfo.run_time("on_timer", "1nSecond", datetime.now().strftime("%Y-%m-%d 00:00:00"))


def on_timer(ContextInfo):
    if _ST["done"]:
        return
    if _ST["idx"] >= len(TASKS):
        _ST["done"] = True
        _save()
        _log("全部{0}项探测完成!".format(len(TASKS)))
        return
    period, yr, s_dt, e_dt = TASKS[_ST["idx"]]
    _ST["idx"] += 1
    item = {"period": period, "year": yr, "date": s_dt[:8]}
    try:
        from xtquant import xtdata
        try:
            xtdata.download_history_data(TEST_CODE, period=period, start_time=s_dt[:8], end_time=e_dt[:8])
            item["xt_dl"] = "ok"
        except Exception as e:
            item["xt_dl_err"] = str(e)
        try:
            d = xtdata.get_market_data_ex([], [TEST_CODE], period=period, start_time=s_dt, end_time=e_dt, count=-1, dividend_type="none", fill_data=False)
            item["xt_data"] = _summ(d)
        except Exception as e:
            item["xt_err"] = str(e)
    except Exception as e:
        item["xt_import_err"] = str(e)
        gm = getattr(ContextInfo, "get_market_data_ex", None)
        if callable(gm):
            try:
                d2 = gm([], [TEST_CODE], period=period, start_time=s_dt, end_time=e_dt, count=-1, dividend_type="none", fill_data=False)
                item["ctx_data"] = _summ(d2)
            except Exception as e2:
                item["ctx_err"] = str(e2)
    _ST["results"].append(item)
    _save()
    _log("完成 {0} {1} -> {2}".format(period, yr, json.dumps(item, ensure_ascii=False)))


def handlebar(ContextInfo):
    pass
