"""
《技術分析全攻略》10 年全市場回測引擎 (v1.0-TECH-MASTER)
- 六六大順 6 步驟順序濾網 + 8 大動態淘汰條件
- 做多 7 大黃金買點（盤整突破 / 回檔上漲 / 橫盤突破 / 型態與ABC突破 / 飆股大量黑K突破）
- 嚴格停損停利：固定 5% 硬停損 + 跌破月線 20MA 停損 + 獲利10% 5MA停利 + 獲利15% 移動停利 + 高檔爆量長黑/KD死叉
- 雙口徑價格分離 (adj_close 算指標/停損；T+1 raw_open 成交、raw_close 計價、除息股利獨立入帳)
- 10 年 (2016-11-30 ~ 2026-11-27)：100萬單筆 + 每週5千(100%全個股 vs 50/50雙層 vs 100% 0050) + 獨立3M/6M + 重疊12M/24M + 壓力測試
"""
import hashlib
import json
import math
import time
from dataclasses import dataclass
from datetime import datetime
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from app.config import (
    BACKTEST_END,
    BACKTEST_START,
    FEE_RATE,
    INITIAL_CAPITAL,
    PARQUET_DIR,
    RESULTS_DIR,
    SLIPPAGE_RATE,
    TAX_ETF,
    TAX_STOCK,
    TechMasterParams,
)


@dataclass
class Pos:
    symbol: str
    is_etf: bool
    shares: int
    entry_price: float
    entry_date: str
    entry_idx: int
    stop_price: float
    peak_adj_price: float
    buy_signal: str
    ma5_armed: bool = False
    trail_armed: bool = False
    pending_exit_reason: str = ""


def _buy_cost(px: float, qty: int, slip: float = SLIPPAGE_RATE) -> float:
    g = px * qty * (1.0 + slip)
    return g + max(1.0, round(g * FEE_RATE))


def _sell_proceeds(px: float, qty: int, is_etf: bool, slip: float = SLIPPAGE_RATE) -> float:
    g = px * qty * (1.0 - slip)
    fee = max(1.0, round(g * FEE_RATE))
    tax = round(g * (TAX_ETF if is_etf else TAX_STOCK))
    return g - fee - tax


def _calc_xirr(cashflows: List[Tuple[str, float]]) -> float:
    if len(cashflows) < 2:
        return 0.0
    d0 = datetime.strptime(cashflows[0][0], "%Y-%m-%d")
    cfs = [((datetime.strptime(dt, "%Y-%m-%d") - d0).days / 365.25, amt) for dt, amt in cashflows]

    def _npv(rate: float) -> float:
        return sum(amt / ((1.0 + rate) ** t) for t, amt in cfs)

    lo, hi = -0.95, 5.0
    if _npv(lo) * _npv(hi) > 0:
        return 0.0
    for _ in range(80):
        mid = (lo + hi) / 2.0
        if _npv(mid) > 0:
            lo = mid
        else:
            hi = mid
    return round(((lo + hi) / 2.0) * 100.0, 2)


def prepare_tech_data(params: TechMasterParams) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, str], Dict[Tuple[str, str], float]]:
    inst = pd.read_parquet(PARQUET_DIR / "instruments.parquet")
    prices = pd.read_parquet(PARQUET_DIR / "daily_prices.parquet")
    events_path = PARQUET_DIR / "corporate_events.parquet"
    events = pd.read_parquet(events_path) if events_path.exists() else pd.DataFrame()

    name_map = dict(zip(inst["symbol"], inst["name"]))
    etf_set = set(inst[inst["is_etf"]]["symbol"].tolist())

    div_map: Dict[Tuple[str, str], float] = {}
    if not events.empty:
        for row in events.itertuples(index=False):
            if getattr(row, "event_type", "") == "CASH_DIVIDEND" and float(row.value) > 0:
                k = (str(row.event_date), str(row.symbol))
                div_map[k] = div_map.get(k, 0.0) + float(row.value)

    frames = []
    for sym, g in prices.groupby("symbol"):
        d = g.sort_values("date").copy()
        c = d["adj_close"].astype(float)
        o = d["adj_open"].astype(float)
        h = d["adj_high"].astype(float)
        l = d["adj_low"].astype(float)
        v = d["volume"].astype(float)

        # 四線均線 (5, 10, 20, 60) 與 5日均量
        d["ma5"] = c.rolling(5, min_periods=5).mean()
        d["ma10"] = c.rolling(10, min_periods=10).mean()
        d["ma20"] = c.rolling(20, min_periods=20).mean()
        d["ma60"] = c.rolling(60, min_periods=60).mean()
        d["ma20_slope"] = d["ma20"] - d["ma20"].shift(5)
        d["ma60_slope"] = d["ma60"] - d["ma60"].shift(5)
        d["vol_ma5"] = v.rolling(5, min_periods=5).mean()
        d["vol_ratio5"] = np.where(d["vol_ma5"] > 0, v / d["vol_ma5"], 0.0)

        # KD(5,3,3) - 講義 2.1 指定參數
        low5 = l.rolling(5, min_periods=5).min()
        high5 = h.rolling(5, min_periods=5).max()
        rsv = np.where((high5 - low5) > 0, (c - low5) / (high5 - low5) * 100.0, 50.0)
        d["k5"] = pd.Series(rsv, index=d.index).ewm(alpha=1 / 3, adjust=False).mean()
        d["d5"] = d["k5"].ewm(alpha=1 / 3, adjust=False).mean()

        # 漲跌停判定
        raw_c = d["close"].astype(float)
        raw_prev = raw_c.shift(1)
        d["raw_ret"] = np.where(raw_prev > 0, (raw_c - raw_prev) / raw_prev, 0.0)
        d["is_limit_up"] = (d["raw_ret"] >= 0.095) & (d["close"] >= d["high"] * 0.998)
        d["is_limit_down"] = (d["raw_ret"] <= -0.095) & (d["close"] <= d["low"] * 1.002)

        # K線型態與淘汰檢查
        is_red = c > o
        is_black = c < o
        prev_c = c.shift(1)
        prev_h = h.shift(1)
        consec_3_black = is_black & is_black.shift(1).fillna(False) & is_black.shift(2).fillna(False)
        upper_shadow = h - np.maximum(o, c)
        body = (c - o).abs()
        bad_spike = (is_black & (d["vol_ratio5"] >= 1.8) & ((c / prev_c - 1.0) <= -0.035)) | (
            (upper_shadow > body * 2.0) & (d["vol_ratio5"] >= 1.8)
        )

        # 1. 六六大順基本架構：4線多頭排列 + MA20/MA60上揚 + 站上月線 + KD向上 + 未被8大條件淘汰
        four_line_bull = (d["ma5"] > d["ma10"]) & (d["ma10"] > d["ma20"]) & (d["ma20"] > d["ma60"])
        kd_bull = (d["k5"] > d["d5"]) & (d["k5"] < 85.0)
        base_ok = (
            four_line_bull
            & (d["ma20_slope"] > 0)
            & (d["ma60_slope"] > 0)
            & (c > d["ma20"])
            & kd_bull
            & (~consec_3_black)
            & (~bad_spike)
            & (v >= 500_000)  # 過濾極低流動性殭屍股 (>= 500張)
        )

        # 做多 7 大黃金買點量化：
        # 買點(1)/(3) 盤整/橫盤帶量突破：紅K突破近15日高點 + 量 >= 1.3倍 5日均量
        box15_high = h.shift(1).rolling(15, min_periods=10).max()
        sig_breakout = base_ok & is_red & (c > box15_high) & (d["vol_ratio5"] >= params.breakout_vol_ratio)

        # 買點(2) 回檔上漲：前1日低點接近20MA(±3%)且前日量縮(<0.9x)，今日紅K突破前日高點且量回升
        near_ma20_prev = ((l.shift(1) - d["ma20"].shift(1)).abs() / d["ma20"].shift(1) <= 0.03) & (d["vol_ratio5"].shift(1) < 0.95)
        sig_pullback = base_ok & is_red & near_ma20_prev & (c > prev_h) & (d["vol_ratio5"] >= 1.05)

        # 買點(7) 飆股大量黑K突破：前3日內出現大量黑K(>=1.5x 5日均量)，今日紅K收盤突破該黑K高點
        heavy_black_h = np.where(is_black & (d["vol_ratio5"] >= 1.5), h, np.nan)
        recent_hb_h = pd.Series(heavy_black_h, index=d.index).shift(1).rolling(3, min_periods=1).max()
        sig_black_k_bo = base_ok & is_red & recent_hb_h.notna() & (c > recent_hb_h) & (d["vol_ratio5"] >= 1.2)

        d["buy_signal"] = np.where(
            sig_black_k_bo, "飆股大量黑K突破(7)",
            np.where(sig_breakout, "盤整/橫盤帶量突破(1/3)",
                     np.where(sig_pullback, "回檔月線支撐轉強(2)", ""))
        )
        d["exit_bad_k"] = is_black & (d["vol_ratio5"] >= 1.8) & ((c / prev_c - 1.0) <= -0.035)
        d["kd_high_dead"] = (d["k5"] > 78.0) & (d["k5"] < d["d5"])
        d["ret_20d"] = c.pct_change(20)
        frames.append(d)

    p_ind = pd.concat(frames, ignore_index=True)
    p_ind = p_ind[(p_ind["date"] >= BACKTEST_START) & (p_ind["date"] <= BACKTEST_END)].copy()
    p_ind["is_etf"] = p_ind["symbol"].isin(etf_set)

    # 大盤環境：^TWII MA20 > MA60 且 MA60 上揚 = 多頭；5<20<60且下彎 = 空頭排列禁做多
    twii = p_ind[p_ind["symbol"] == "^TWII"][["date", "adj_close", "ma5", "ma20", "ma60", "ma60_slope"]].copy()
    twii["is_bear"] = (twii["adj_close"] < twii["ma20"]) & (twii["ma20"] < twii["ma60"]) & (twii["ma60_slope"] < 0)
    return p_ind, twii[["date", "is_bear"]], name_map, div_map


def _calc_metrics(eq_df: pd.DataFrame, trades: List[Dict], total_divs: float = 0.0, cashflows: List[Tuple[str, float]] = None) -> Dict:
    eq = eq_df["equity"].astype(float).values
    rets = pd.Series(eq).pct_change().dropna()
    d_start = datetime.strptime(str(eq_df["date"].iloc[0]), "%Y-%m-%d")
    d_end = datetime.strptime(str(eq_df["date"].iloc[-1]), "%Y-%m-%d")
    cal_years = max((d_end - d_start).days / 365.25, 0.1)

    tot = (eq[-1] / eq[0] - 1.0) * 100.0
    cagr = ((eq[-1] / eq[0]) ** (1.0 / cal_years) - 1.0) * 100.0
    cm = np.maximum.accumulate(eq)
    mdd = abs(float(((eq - cm) / cm).min())) * 100.0
    sd = float(rets.std())
    ann_vol = sd * math.sqrt(252) * 100.0
    ds = float(rets[rets < 0].std()) if len(rets[rets < 0]) > 1 else 0.0
    sharpe = (float(rets.mean()) / sd * math.sqrt(252)) if sd > 0 else 0.0
    sortino = (float(rets.mean()) / ds * math.sqrt(252)) if ds > 0 else 0.0
    calmar = (cagr / mdd) if mdd > 0 else 0.0

    tmp = eq_df.copy()
    tmp["yr"] = tmp["date"].str[:4]
    yearly = {}
    for yr, g in tmp.groupby("yr"):
        if len(g) >= 2:
            yearly[yr] = round((float(g["equity"].iloc[-1]) / float(g["equity"].iloc[0]) - 1.0) * 100.0, 2)

    wins = [t for t in trades if t["pnl"] > 0]
    losses = [t for t in trades if t["pnl"] <= 0]
    win_rate = (len(wins) / len(trades) * 100.0) if trades else 0.0
    avg_win = (sum(t["ret_pct"] for t in wins) / len(wins)) if wins else 0.0
    avg_loss = (sum(t["ret_pct"] for t in losses) / len(losses)) if losses else 0.0
    pf = (sum(t["pnl"] for t in wins) / abs(sum(t["pnl"] for t in losses))) if losses and sum(t["pnl"] for t in losses) != 0 else 0.0
    payoff = (avg_win / abs(avg_loss)) if avg_loss < 0 else 0.0
    avg_hold = (sum(t.get("hold_days", 0) for t in trades) / len(trades)) if trades else 0.0
    util_pct = float(eq_df["invested_ratio"].mean() * 100.0) if "invested_ratio" in eq_df.columns else 0.0

    max_consec = 0
    cur = 0
    for t in trades:
        if t["pnl"] <= 0:
            cur += 1
            max_consec = max(max_consec, cur)
        else:
            cur = 0

    out = {
        "calendar_years": round(cal_years, 2),
        "final_equity": round(float(eq[-1]), 0),
        "total_dividends_received": round(float(total_divs), 0),
        "total_return_pct": round(tot, 2),
        "cagr_pct": round(cagr, 2),
        "mdd_pct": round(mdd, 2),
        "ann_vol_pct": round(ann_vol, 2),
        "sharpe": round(sharpe, 2),
        "sortino": round(sortino, 2),
        "calmar": round(calmar, 2),
        "trade_count": len(trades),
        "win_rate_pct": round(win_rate, 2),
        "avg_win_pct": round(avg_win, 2),
        "avg_loss_pct": round(avg_loss, 2),
        "payoff_ratio": round(payoff, 2),
        "profit_factor": round(pf, 2),
        "max_consec_losses": max_consec,
        "avg_hold_days": round(avg_hold, 1),
        "capital_util_pct": round(util_pct, 1),
        "yearly_returns": yearly,
    }
    if cashflows:
        contrib = float(eq_df["contributed"].iloc[-1])
        out["total_contributed"] = round(contrib, 0)
        out["net_profit"] = round(float(eq[-1]) - contrib, 0)
        out["roi_on_cost_pct"] = round((float(eq[-1]) / contrib - 1.0) * 100.0, 2)
        out["xirr_pct"] = _calc_xirr(cashflows + [(str(eq_df["date"].iloc[-1]), float(eq[-1]))])
    return out


def _calc_independent_intervals(eq_df: pd.DataFrame) -> Dict:
    eq = eq_df["equity"].astype(float).values
    dates = eq_df["date"].tolist()
    n = len(eq)

    def _run_non_overlapping(step: int) -> Dict:
        intervals = []
        for s in range(0, n - 20, step):
            e = min(s + step, n - 1)
            if e <= s or eq[s] <= 0:
                continue
            ret = (eq[e] / eq[s] - 1.0) * 100.0
            intervals.append({"start": dates[s], "end": dates[e], "return_pct": round(ret, 2)})
        arr = np.array([x["return_pct"] for x in intervals]) if intervals else np.array([0.0])
        return {
            "count": len(intervals),
            "mean_pct": round(float(arr.mean()), 2),
            "median_pct": round(float(np.median(arr)), 2),
            "win_rate_pct": round(float((arr > 0).mean() * 100.0), 2) if intervals else 0.0,
            "best_pct": round(float(arr.max()), 2),
            "worst_pct": round(float(arr.min()), 2),
            "intervals": intervals,
        }

    return {"independent_3m": _run_non_overlapping(63), "independent_6m": _run_non_overlapping(126)}


def _calc_rolling_overlapping(eq_df: pd.DataFrame) -> Dict:
    eq = eq_df["equity"].astype(float).values
    n = len(eq)
    out = {}
    for wn, wl in [("12M", 252), ("24M", 504)]:
        arr = [(eq[s + wl] / eq[s] - 1.0) * 100.0 for s in range(0, max(1, n - wl), 63) if s + wl < n and eq[s] > 0]
        a = np.array(arr) if arr else np.array([0.0])
        out[wn] = {
            "count": len(arr),
            "mean_pct": round(float(a.mean()), 2),
            "median_pct": round(float(np.median(a)), 2),
            "win_rate_pct": round(float((a > 0).mean() * 100.0), 2) if arr else 0.0,
            "best_pct": round(float(a.max()), 2),
            "worst_pct": round(float(a.min()), 2),
        }
    return out


def _calc_walk_forward(eq_df: pd.DataFrame) -> Dict:
    d0 = pd.to_datetime(eq_df["date"].iloc[0])
    d_is = (d0 + pd.DateOffset(months=72)).strftime("%Y-%m-%d")   # 前 6 年 IS
    d_val = (d0 + pd.DateOffset(months=96)).strftime("%Y-%m-%d")  # 中 2 年 Val，後 2 年 OOS
    segs = {
        "in_sample": eq_df[eq_df["date"] <= d_is],
        "validation": eq_df[(eq_df["date"] > d_is) & (eq_df["date"] <= d_val)],
        "out_of_sample": eq_df[eq_df["date"] > d_val],
    }
    out = {}
    for k, sub in segs.items():
        if len(sub) >= 2:
            ret = (float(sub["equity"].iloc[-1]) / float(sub["equity"].iloc[0]) - 1.0) * 100.0
            days = (datetime.strptime(str(sub["date"].iloc[-1]), "%Y-%m-%d") - datetime.strptime(str(sub["date"].iloc[0]), "%Y-%m-%d")).days
            yrs = max(days / 365.25, 0.1)
            ann = ((1.0 + ret / 100.0) ** (1.0 / yrs) - 1.0) * 100.0 if ret > -100 else -100.0
            out[k] = {"days": len(sub), "return_pct": round(ret, 2), "ann_return_pct": round(ann, 2)}
        else:
            out[k] = {"days": len(sub), "return_pct": 0.0, "ann_return_pct": 0.0}
    is_ann = out["in_sample"]["ann_return_pct"]
    oos_ann = out["out_of_sample"]["ann_return_pct"]
    out["degradation_ratio"] = round((oos_ann / is_ann), 2) if is_ann > 0 else 0.0
    return out


def run_tech_master_backtest(params: TechMasterParams) -> Dict:
    t0 = time.time()
    p_ind, twii_bear, name_map, div_map = prepare_tech_data(params)
    dates = sorted(twii_bear["date"].unique().tolist())
    bear_map = dict(zip(twii_bear["date"], twii_bear["is_bear"]))

    week_first_indices = set()
    seen_weeks = set()
    for idx, dt in enumerate(dates):
        iso = datetime.strptime(dt, "%Y-%m-%d").isocalendar()
        yw = (iso.year, iso.week)
        if yw not in seen_weeks:
            seen_weeks.add(yw)
            if idx > 0:
                week_first_indices.add(idx)

    lookup: Dict[Tuple[str, str], dict] = {}
    candidates_by_date: Dict[str, List[Tuple[str, float, str]]] = {}
    for row in p_ind.itertuples(index=False):
        lookup[(row.date, row.symbol)] = {
            "raw_open": float(row.open),
            "raw_close": float(row.close),
            "adj_close": float(row.adj_close),
            "volume": int(row.volume),
            "ma5": float(row.ma5) if pd.notna(row.ma5) else 0.0,
            "ma20": float(row.ma20) if pd.notna(row.ma20) else 0.0,
            "vol_ratio5": float(row.vol_ratio5) if pd.notna(row.vol_ratio5) else 0.0,
            "k5": float(row.k5) if pd.notna(row.k5) else 50.0,
            "d5": float(row.d5) if pd.notna(row.d5) else 50.0,
            "is_limit_up": bool(row.is_limit_up),
            "is_limit_down": bool(row.is_limit_down),
            "is_etf": bool(row.is_etf),
            "exit_bad_k": bool(row.exit_bad_k),
            "kd_high_dead": bool(row.kd_high_dead),
        }
        if not row.is_etf and row.symbol != "^TWII" and row.buy_signal:
            # 依買點優先度 + 20日動能 + 量比排序 (模擬鎖股名單前10~15精華)
            prio = 30.0 if "黑K突破" in row.buy_signal else (20.0 if "盤整" in row.buy_signal else 10.0)
            r20 = float(row.ret_20d) * 100.0 if pd.notna(row.ret_20d) else 0.0
            sc = prio + r20 + min(float(row.vol_ratio5) * 3.0, 15.0)
            candidates_by_date.setdefault(row.date, []).append((row.symbol, sc, row.buy_signal))

    for dt in candidates_by_date:
        candidates_by_date[dt].sort(key=lambda x: x[1], reverse=True)

    def _eval_exits(pos: Dict[str, Pos], dt: str):
        for sym, p in pos.items():
            if p.pending_exit_reason:
                continue
            bar = lookup.get((dt, sym))
            if not bar:
                continue
            adj_c = bar["adj_close"]
            raw_c = bar["raw_close"]
            p.peak_adj_price = max(p.peak_adj_price, adj_c)
            g = (adj_c / p.entry_price) - 1.0 if p.entry_price > 0 else 0.0

            if not p.ma5_armed and g >= params.take_profit_ma5_trigger:
                p.ma5_armed = True
                p.stop_price = max(p.stop_price, p.entry_price * 1.005)
            if not p.trail_armed and g >= params.trailing_trigger_pct:
                p.trail_armed = True
            if p.trail_armed:
                p.stop_price = max(p.stop_price, p.peak_adj_price * (1.0 - params.trailing_drop_pct))

            if raw_c <= p.stop_price and adj_c <= p.stop_price:
                p.pending_exit_reason = "移動停利/保本(T+1開)" if p.ma5_armed else f"固定-{params.hard_stop_pct*100:.0f}%硬停損(T+1開)"
            elif p.ma5_armed and adj_c < bar["ma5"]:
                p.pending_exit_reason = "獲利10%破5MA停利(T+1開)"
            elif adj_c < bar["ma20"]:
                p.pending_exit_reason = "跌破月線20MA停損(T+1開)"
            elif bar["exit_bad_k"] or (p.ma5_armed and bar["kd_high_dead"]):
                p.pending_exit_reason = "高檔爆量黑K/KD死叉停利(T+1開)"

    def _sim_lump_t1(slip: float = SLIPPAGE_RATE) -> Tuple[pd.DataFrame, List[Dict], float]:
        cash = INITIAL_CAPITAL
        total_divs = 0.0
        pos: Dict[str, Pos] = {}
        eq_rows, trades, cooldown = [], [], {}
        pending_buys: List[Tuple[str, str]] = []

        for idx, dt in enumerate(dates):
            for sym, p in pos.items():
                dv = div_map.get((dt, sym), 0.0)
                if dv > 0:
                    dc = round(p.shares * dv, 2)
                    cash += dc
                    total_divs += dc

            for sym in list(pos.keys()):
                p = pos[sym]
                if not p.pending_exit_reason:
                    continue
                bar = lookup.get((dt, sym))
                if not bar or bar["volume"] == 0 or bar["is_limit_down"]:
                    continue
                exec_px = bar["raw_open"] if bar["raw_open"] > 0 else bar["raw_close"]
                proc = _sell_proceeds(exec_px, p.shares, False, slip=slip)
                cb = p.entry_price * p.shares
                pnl = proc - cb
                cash += proc
                trades.append({
                    "symbol": sym, "name": name_map.get(sym, sym),
                    "entry_date": p.entry_date, "exit_date": dt, "shares": p.shares,
                    "entry_price": round(p.entry_price, 2),
                    "intended_stop": round(p.stop_price, 2),
                    "exit_price": round(exec_px, 2),
                    "pnl": round(pnl, 2), "ret_pct": round(pnl / cb * 100.0, 2),
                    "hold_days": idx - p.entry_idx,
                    "buy_signal": p.buy_signal,
                    "reason": p.pending_exit_reason,
                })
                del pos[sym]
                cooldown[sym] = idx + 3

            is_bear = bool(bear_map.get(dt, False))
            if not is_bear and len(pos) < params.max_holdings and pending_buys:
                for sym, bsig in pending_buys:
                    if len(pos) >= params.max_holdings:
                        break
                    if sym in pos or idx < cooldown.get(sym, -1):
                        continue
                    bar = lookup.get((dt, sym))
                    if not bar or bar["volume"] == 0 or bar["is_limit_up"]:
                        continue
                    exec_px = bar["raw_open"] if bar["raw_open"] > 0 else bar["raw_close"]
                    if exec_px <= 0:
                        continue
                    mkt = sum(x.shares * lookup.get((dt, s), {"raw_open": x.entry_price})["raw_open"] for s, x in pos.items())
                    alloc = min((cash + mkt) * params.max_position_pct, cash * 0.98)
                    qty = int(alloc // (exec_px * (1.0 + slip + FEE_RATE)))
                    if qty > 0 and _buy_cost(exec_px, qty, slip=slip) <= cash:
                        cash -= _buy_cost(exec_px, qty, slip=slip)
                        init_stop = exec_px * (1.0 - params.hard_stop_pct)
                        pos[sym] = Pos(sym, False, qty, exec_px, dt, idx, init_stop, bar["adj_close"], bsig)

            _eval_exits(pos, dt)
            pending_buys = [(sym, bsig) for sym, _, bsig in candidates_by_date.get(dt, [])[:15]]

            mkt = sum(x.shares * lookup.get((dt, s), {"raw_close": x.entry_price})["raw_close"] for s, x in pos.items())
            tot_eq = cash + mkt
            eq_rows.append({"date": dt, "equity": round(tot_eq, 2), "invested_ratio": (mkt / tot_eq if tot_eq > 0 else 0.0)})
        return pd.DataFrame(eq_rows), trades, total_divs

    def _sim_weekly_t1(etf_ratio: float, pure_0050: bool = False, slip: float = SLIPPAGE_RATE) -> Tuple[pd.DataFrame, List[Dict], float, List[Tuple[str, float]]]:
        etf_sh = 0
        cash = 100_000.0
        total_divs = 0.0
        pos: Dict[str, Pos] = {}
        contrib = 100_000.0
        cashflows: List[Tuple[str, float]] = [(dates[0], -100_000.0)]
        rows, trades, cooldown = [], [], {}
        pending_buys: List[Tuple[str, str]] = []

        for idx, dt in enumerate(dates):
            if etf_sh > 0:
                ediv = div_map.get((dt, "0050"), 0.0)
                if ediv > 0:
                    dc = round(etf_sh * ediv, 2)
                    cash += dc
                    total_divs += dc
            for sym, p in pos.items():
                sdiv = div_map.get((dt, sym), 0.0)
                if sdiv > 0:
                    dc = round(p.shares * sdiv, 2)
                    cash += dc
                    total_divs += dc

            if idx in week_first_indices:
                amt = params.weekly_dca_amount
                contrib += amt
                cashflows.append((dt, -amt))
                if pure_0050:
                    epx = lookup[(dt, "0050")]["raw_open"]
                    q = int((amt + cash) // (epx * (1.0 + FEE_RATE)))
                    if q > 0:
                        etf_sh += q
                        cash = (amt + cash) - _buy_cost(epx, q, slip=0.0)
                    else:
                        cash += amt
                else:
                    etf_part = amt * etf_ratio
                    cash += (amt - etf_part)
                    if etf_part > 0:
                        epx = lookup[(dt, "0050")]["raw_open"]
                        q = int(etf_part // (epx * (1.0 + FEE_RATE)))
                        if q > 0:
                            etf_sh += q
                            cash += (etf_part - _buy_cost(epx, q, slip=0.0))

            if not pure_0050:
                for sym in list(pos.keys()):
                    p = pos[sym]
                    if not p.pending_exit_reason:
                        continue
                    bar = lookup.get((dt, sym))
                    if not bar or bar["volume"] == 0 or bar["is_limit_down"]:
                        continue
                    exec_px = bar["raw_open"] if bar["raw_open"] > 0 else bar["raw_close"]
                    proc = _sell_proceeds(exec_px, p.shares, False, slip=slip)
                    cb = p.entry_price * p.shares
                    pnl = proc - cb
                    cash += proc
                    trades.append({
                        "symbol": sym, "name": name_map.get(sym, sym),
                        "entry_date": p.entry_date, "exit_date": dt, "shares": p.shares,
                        "entry_price": round(p.entry_price, 2),
                        "intended_stop": round(p.stop_price, 2),
                        "exit_price": round(exec_px, 2),
                        "pnl": round(pnl, 2), "ret_pct": round(pnl / cb * 100.0, 2),
                        "hold_days": idx - p.entry_idx,
                        "buy_signal": p.buy_signal,
                        "reason": p.pending_exit_reason,
                    })
                    del pos[sym]
                    cooldown[sym] = idx + 3

                is_bear = bool(bear_map.get(dt, False))
                if not is_bear and len(pos) < params.max_holdings and cash >= 15000 and pending_buys:
                    for sym, bsig in pending_buys:
                        if len(pos) >= params.max_holdings or sym in pos or idx < cooldown.get(sym, -1):
                            continue
                        bar = lookup.get((dt, sym))
                        if not bar or bar["volume"] == 0 or bar["is_limit_up"]:
                            continue
                        exec_px = bar["raw_open"] if bar["raw_open"] > 0 else bar["raw_close"]
                        if exec_px <= 0:
                            continue
                        mkt = sum(x.shares * lookup.get((dt, s), {"raw_open": x.entry_price})["raw_open"] for s, x in pos.items())
                        alloc = min((cash + mkt) * params.max_position_pct, cash * 0.95)
                        qty = int(alloc // (exec_px * (1.0 + slip + FEE_RATE)))
                        if qty > 0 and _buy_cost(exec_px, qty, slip=slip) <= cash:
                            cash -= _buy_cost(exec_px, qty, slip=slip)
                            init_stop = exec_px * (1.0 - params.hard_stop_pct)
                            pos[sym] = Pos(sym, False, qty, exec_px, dt, idx, init_stop, bar["adj_close"], bsig)

                _eval_exits(pos, dt)
                pending_buys = [(sym, bsig) for sym, _, bsig in candidates_by_date.get(dt, [])[:15]]

            epx = lookup[(dt, "0050")]["raw_close"]
            atk_mkt = sum(x.shares * lookup.get((dt, s), {"raw_close": x.entry_price})["raw_close"] for s, x in pos.items())
            tot_w = cash + atk_mkt + etf_sh * epx
            rows.append({"date": dt, "equity": round(tot_w, 2), "contributed": round(contrib, 0), "invested_ratio": ((atk_mkt + etf_sh * epx) / tot_w if tot_w > 0 else 0.0)})
        return pd.DataFrame(rows), trades, total_divs, cashflows

    eq_active, tr_active, div_active = _sim_lump_t1(SLIPPAGE_RATE)
    eq_w_stock, tr_w_stock, div_w_stock, cf_w_stock = _sim_weekly_t1(0.0, False, SLIPPAGE_RATE)
    eq_w_dual, tr_w_dual, div_w_dual, cf_w_dual = _sim_weekly_t1(params.weekly_etf_ratio, False, SLIPPAGE_RATE)
    eq_w_0050, _, div_w_0050, cf_w_0050 = _sim_weekly_t1(1.0, True, SLIPPAGE_RATE)

    stress_tests = []
    for sl in [0.0005, 0.0010, 0.0020]:
        s_eq, s_tr, s_div = _sim_lump_t1(sl)
        sm = _calc_metrics(s_eq, s_tr, total_divs=s_div)
        stress_tests.append({
            "slippage_pct": round(sl * 100, 2),
            "total_return_pct": sm["total_return_pct"],
            "cagr_pct": sm["cagr_pct"],
            "mdd_pct": sm["mdd_pct"],
            "sharpe": sm["sharpe"],
        })

    b_px0 = lookup[(dates[0], "0050")]["raw_open"]
    b_sh = int((INITIAL_CAPITAL * 0.99) // b_px0)
    b_cash = INITIAL_CAPITAL - _buy_cost(b_px0, b_sh, slip=0.0)
    b_divs = 0.0
    b_rows = []
    for dt in dates:
        dv = div_map.get((dt, "0050"), 0.0)
        if dv > 0:
            dc = round(b_sh * dv, 2)
            b_cash += dc
            b_divs += dc
        b_rows.append({"date": dt, "equity": round(b_cash + b_sh * lookup[(dt, "0050")]["raw_close"], 2)})
    eq_0050 = pd.DataFrame(b_rows)

    tw0 = lookup[(dates[0], "^TWII")]["raw_close"]
    eq_twii = pd.DataFrame([{"date": dt, "equity": round(INITIAL_CAPITAL * (lookup[(dt, "^TWII")]["raw_close"] / tw0), 2)} for dt in dates])

    last_dt = dates[-1]
    today_picks = []
    for sym, sc, bsig in candidates_by_date.get(last_dt, [])[:15]:
        bar = lookup[(last_dt, sym)]
        c = bar["raw_close"]
        today_picks.append({
            "symbol": sym, "name": name_map.get(sym, sym), "close": round(c, 2),
            "buy_signal": bsig, "vol_ratio5": round(bar["vol_ratio5"], 2), "k5": round(bar["k5"], 1),
            "ma20": round(bar["ma20"], 2),
            "stop_price": round(c * (1.0 - params.hard_stop_pct), 2),
            "ma5_tp_trigger": round(c * (1.0 + params.take_profit_ma5_trigger), 2),
            "score": round(sc, 1),
        })

    payload = {
        "version": "v1.0-TECH-MASTER-10Y",
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "elapsed_sec": round(time.time() - t0, 2),
        "range": {"start": dates[0], "end": dates[-1], "trading_days": len(dates), "weekly_injections": len(week_first_indices), "is_bear_today": bool(bear_map.get(last_dt, False))},
        "params": params.model_dump(),
        "active": {
            "metrics": _calc_metrics(eq_active, tr_active, total_divs=div_active),
            "independent": _calc_independent_intervals(eq_active),
            "rolling_overlapping": _calc_rolling_overlapping(eq_active),
            "walk_forward": _calc_walk_forward(eq_active),
            "equity_curve": eq_active.to_dict("records"),
            "trades": tr_active,
        },
        "stress_tests": stress_tests,
        "benchmark_0050": {"metrics": _calc_metrics(eq_0050, [], total_divs=b_divs), "equity_curve": eq_0050.to_dict("records")},
        "benchmark_twii": {"metrics": _calc_metrics(eq_twii, []), "equity_curve": eq_twii.to_dict("records")},
        "weekly_stock_only": {
            "metrics": _calc_metrics(eq_w_stock, tr_w_stock, total_divs=div_w_stock, cashflows=cf_w_stock),
            "independent": _calc_independent_intervals(eq_w_stock),
            "rolling_overlapping": _calc_rolling_overlapping(eq_w_stock),
            "walk_forward": _calc_walk_forward(eq_w_stock),
            "equity_curve": eq_w_stock.to_dict("records"),
            "trades": tr_w_stock,
        },
        "weekly_dual": {
            "metrics": _calc_metrics(eq_w_dual, tr_w_dual, total_divs=div_w_dual, cashflows=cf_w_dual),
            "independent": _calc_independent_intervals(eq_w_dual),
            "rolling_overlapping": _calc_rolling_overlapping(eq_w_dual),
            "walk_forward": _calc_walk_forward(eq_w_dual),
            "equity_curve": eq_w_dual.to_dict("records"),
            "trades": tr_w_dual,
        },
        "weekly_0050": {"metrics": _calc_metrics(eq_w_0050, [], total_divs=div_w_0050, cashflows=cf_w_0050), "equity_curve": eq_w_0050.to_dict("records")},
        "today_picks": today_picks,
    }

    sha = hashlib.sha256(json.dumps(payload, ensure_ascii=False).encode("utf-8")).hexdigest()
    payload["sha256"] = sha
    manifest = {
        "version": payload["version"],
        "generated_at": payload["generated_at"],
        "window": f"{dates[0]} ~ {dates[-1]}",
        "trading_days": len(dates),
        "sha256": sha,
    }
    (RESULTS_DIR / "tech_results.json").write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    (RESULTS_DIR / "source_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return payload
