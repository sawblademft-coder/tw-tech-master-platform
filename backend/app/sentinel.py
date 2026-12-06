"""
盤中 -5% 硬停損與 +10% 啟動 5MA 停利 / +15% 移動停利 LINE 監控哨兵
- 讀取使用者登記之持股與成本價
- 抓取盤中即時報價 (Yahoo Finance 即時 quote)
- 跌破 -5.0% 固定硬停損 -> 立即觸發 LINE 緊急認賠通知
- 漲破 +10.0% -> 通知啟動「破 5MA 停利」防守機制
- 漲破 +15.0% -> 通知啟動「高點回撤 8% 移動停利」
"""
import json
import urllib.parse
from datetime import datetime
from typing import Dict, List

import requests

from app.config import LINE_CONFIG_FILE, WATCHLIST_FILE, TechMasterParams


def load_holdings() -> List[Dict]:
    if WATCHLIST_FILE.exists():
        return json.loads(WATCHLIST_FILE.read_text(encoding="utf-8"))
    return []


def save_holdings(items: List[Dict]) -> None:
    WATCHLIST_FILE.write_text(json.dumps(items, ensure_ascii=False, indent=2), encoding="utf-8")


def load_line_config() -> Dict:
    if LINE_CONFIG_FILE.exists():
        return json.loads(LINE_CONFIG_FILE.read_text(encoding="utf-8"))
    return {"channel_access_token": "", "user_id": ""}


def save_line_config(cfg: Dict) -> None:
    LINE_CONFIG_FILE.write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")


def fetch_realtime_price(symbol: str) -> float:
    for suffix in [".TW", ".TWO"]:
        url = f"https://query1.finance.yahoo.com/v8/finance/chart/{urllib.parse.quote(symbol + suffix)}?range=1d&interval=1m"
        try:
            r = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=6)
            if r.status_code == 200:
                res = r.json().get("chart", {}).get("result")
                if res:
                    meta = res[0].get("meta", {})
                    px = meta.get("regularMarketPrice")
                    if px:
                        return float(px)
        except Exception:
            continue
    return 0.0


def push_line_message(text: str) -> Dict:
    cfg = load_line_config()
    token = cfg.get("channel_access_token", "").strip()
    uid = cfg.get("user_id", "").strip()
    if not token or not uid:
        return {"sent": False, "reason": "尚未設定 LINE Token 或 User ID"}
    try:
        r = requests.post(
            "https://api.line.me/v2/bot/message/push",
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {token}",
            },
            json={"to": uid, "messages": [{"type": "text", "text": text}]},
            timeout=10,
        )
        return {"sent": r.status_code == 200, "status_code": r.status_code, "resp": r.text}
    except Exception as e:
        return {"sent": False, "reason": str(e)}


def check_intraday_holdings(params: TechMasterParams, notify_line: bool = True) -> Dict:
    holdings = load_holdings()
    alerts = []
    checked = []

    for h in holdings:
        sym = h["symbol"]
        entry = float(h["entry_price"])
        stop_px = round(entry * (1.0 - params.hard_stop_pct), 2)
        ma5_tp_px = round(entry * (1.0 + params.take_profit_ma5_trigger), 2)
        trail_px = round(entry * (1.0 + params.trailing_trigger_pct), 2)
        live_px = fetch_realtime_price(sym)
        pnl_pct = round((live_px / entry - 1.0) * 100.0, 2) if (live_px > 0 and entry > 0) else None

        status = "安全持有（守 20MA / -5% 停損）"
        if live_px > 0 and live_px <= stop_px:
            status = "🚨 觸及 -5% 硬停損，請立即認賠賣出"
            alerts.append(
                f"🚨【盤中 -5% 硬停損警示】{sym}\n"
                f"現價：{live_px}｜成本：{entry} ({pnl_pct}%)\n"
                f"已跌破 -5% 停損線 {stop_px}，請立即執行認賠賣出！"
            )
        elif live_px > 0 and live_px >= trail_px:
            status = "🏆 已達 +15% 門檻，啟動移動停利"
            alerts.append(
                f"🏆【移動停利提醒】{sym}\n"
                f"現價：{live_px}｜成本：{entry} (+{pnl_pct}%)\n"
                f"已達 +{params.trailing_trigger_pct*100:.0f}% 門檻，請改用高點回撤 {params.trailing_drop_pct*100:.0f}% 或破 5MA 停利！"
            )
        elif live_px > 0 and live_px >= ma5_tp_px:
            status = "🛡️ 已達 +10% 門檻，改守 5MA 停利"
            alerts.append(
                f"🛡️【5MA 停利啟動提醒】{sym}\n"
                f"現價：{live_px}｜成本：{entry} (+{pnl_pct}%)\n"
                f"已達 +{params.take_profit_ma5_trigger*100:.0f}% 門檻，跌破 5MA 即執行停利！"
            )

        checked.append({
            **h,
            "live_price": live_px,
            "pnl_pct": pnl_pct,
            "stop_price": stop_px,
            "ma5_tp_price": ma5_tp_px,
            "trailing_price": trail_px,
            "status": status,
        })

    line_res = None
    if notify_line and alerts:
        msg = f"⏰ 技術全攻略哨兵掃描 ({datetime.now().strftime('%H:%M')})\n\n" + "\n\n".join(alerts)
        line_res = push_line_message(msg)

    return {
        "checked_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "holdings": checked,
        "alerts_count": len(alerts),
        "line_result": line_res,
    }
