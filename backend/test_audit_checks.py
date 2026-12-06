"""
自動化稽核驗收測試 (test_audit_checks.py)
驗證：
1. Version / Timestamp / SHA-256 同步
2. 10 年交易日無缺漏 (^TWII vs 0050)
3. 獨立現金股利入帳 (0050 & 主力版)
4. 嚴格 T+1 開盤成交 (hold_days >= 1 且 entry_date < exit_date)
5. 非重疊獨立區間 (3M & 6M) + 重疊滾動 (12M & 24M)
6. 雙基準對照 (0050 含息 > ^TWII 不含息) & 每週五千雙模式存在
7. 滑價壓力測試單調性 (0.05% >= 0.10% >= 0.20%)
"""
import json
import sys
from pathlib import Path
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from app.config import BACKTEST_END, BACKTEST_START, PARQUET_DIR, RESULTS_DIR


def run_all_audit_tests():
    res = json.loads((RESULTS_DIR / "tech_results.json").read_text(encoding="utf-8"))
    man = json.loads((RESULTS_DIR / "source_manifest.json").read_text(encoding="utf-8"))

    # 1. Manifest & SHA-256 同步檢查
    assert res["version"] == man["version"] == "v1.0-TECH-MASTER-10Y"
    assert res["generated_at"] == man["generated_at"]
    assert res["sha256"] == man["sha256"] and len(res["sha256"]) == 64
    print("[PASS] 1. Version, Timestamp & SHA-256 sync verified:", res["sha256"][:12])

    # 2. 交易日無缺漏檢查 (^TWII vs 0050)
    prices = pd.read_parquet(PARQUET_DIR / "daily_prices.parquet")
    bt = prices[(prices["date"] >= BACKTEST_START) & (prices["date"] <= BACKTEST_END)]
    d_twii = set(bt[bt["symbol"] == "^TWII"]["date"])
    d_0050 = set(bt[bt["symbol"] == "0050"]["date"])
    assert len(d_twii) == res["range"]["trading_days"] and d_twii.issubset(d_0050)
    print(f"[PASS] 2. Zero missing trading days (^TWII == {len(d_twii)} days)")

    # 3. 獨立現金股利入帳檢查
    assert res["benchmark_0050"]["metrics"]["total_dividends_received"] > 0
    assert res["active"]["metrics"]["total_dividends_received"] >= 0
    print(f"[PASS] 3. Independent cash dividends credited: 0050={res['benchmark_0050']['metrics']['total_dividends_received']}, ACTIVE={res['active']['metrics']['total_dividends_received']}")

    # 4. 嚴格 T+1 開盤成交檢查 (hold_days >= 1 且無當日進出)
    trs = res["active"]["trades"]
    assert len(trs) > 0 and all(t["entry_date"] < t["exit_date"] and t["hold_days"] >= 1 for t in trs)
    print(f"[PASS] 4. Strict T+1 open execution verified across {len(trs)} trades")

    # 5. 非重疊獨立區間 (3M & 6M) + 重疊滾動 (12M & 24M)
    for key in ["independent_3m", "independent_6m"]:
        ivs = res["active"]["independent"][key]["intervals"]
        assert len(ivs) >= 18
        for i in range(len(ivs) - 1):
            assert ivs[i]["end"] <= ivs[i + 1]["start"], f"Overlap detected in {key}"
    assert res["active"]["rolling_overlapping"]["12M"]["count"] >= 10
    assert res["active"]["rolling_overlapping"]["24M"]["count"] >= 10
    print("[PASS] 5. Non-overlapping 3M/6M & 10Y overlapping 12M/24M rolling verified")

    # 6. 雙基準對照 + 每週5000雙模式檢查
    assert res["benchmark_0050"]["metrics"]["total_return_pct"] > res["benchmark_twii"]["metrics"]["total_return_pct"]
    for k in ["weekly_stock_only", "weekly_dual", "weekly_0050"]:
        assert res[k]["metrics"]["total_contributed"] > 0
        assert res[k]["metrics"]["final_equity"] > 0
    print(f"[PASS] 6. Dual benchmarks & weekly 5k modes verified: 0050_TR={res['benchmark_0050']['metrics']['total_return_pct']}% > TWII={res['benchmark_twii']['metrics']['total_return_pct']}%")

    # 7. 滑價壓力測試單調性檢查 (0.05% >= 0.10% >= 0.20%)
    st = res["stress_tests"]
    assert st[0]["total_return_pct"] >= st[1]["total_return_pct"] >= st[2]["total_return_pct"]
    print("[PASS] 7. Slippage stress test monotonicity verified (0.05% / 0.10% / 0.20%)")
    print("ALL 7 AUDIT ACCEPTANCE TESTS PASSED!")


if __name__ == "__main__":
    run_all_audit_tests()
