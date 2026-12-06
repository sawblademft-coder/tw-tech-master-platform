import json
from pathlib import Path
from typing import Optional
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from app.config import DEFAULT_PARAMS, RESULTS_DIR, TechMasterParams
from app.engines.core import run_tech_master_backtest
from app.sentinel import (
    check_intraday_holdings,
    load_holdings,
    load_line_config,
    push_line_message,
    save_holdings,
    save_line_config,
)

app = FastAPI(title="台股技術分析全攻略：六六大順實戰回測與哨兵平台 v1.0", version="1.0.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

CURRENT_PARAMS = DEFAULT_PARAMS
FRONTEND_DIR = Path(__file__).resolve().parent.parent.parent / "frontend"
if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")


class HoldingIn(BaseModel):
    symbol: str
    name: str = ""
    entry_price: float
    shares: int = 100


class LineConfigIn(BaseModel):
    channel_access_token: str
    user_id: str


@app.get("/", response_class=HTMLResponse)
def index():
    html = FRONTEND_DIR / "dashboard.html"
    if html.exists():
        return FileResponse(html)
    return HTMLResponse("<h1>Not ready</h1>")


@app.get("/api/health")
def health():
    return {"status": "ok", "version": "1.0.0"}


@app.get("/api/params")
def get_params():
    return CURRENT_PARAMS.model_dump()


@app.post("/api/run")
def run_backtest(params: Optional[TechMasterParams] = None):
    global CURRENT_PARAMS
    if params is not None:
        CURRENT_PARAMS = params
    return run_tech_master_backtest(CURRENT_PARAMS)


@app.get("/api/results")
def get_results():
    f = RESULTS_DIR / "tech_results.json"
    if not f.exists():
        raise HTTPException(status_code=404, detail="尚未執行回測")
    return json.loads(f.read_text(encoding="utf-8"))


@app.get("/api/sentinel/holdings")
def api_get_holdings():
    return check_intraday_holdings(CURRENT_PARAMS, notify_line=False)


@app.post("/api/sentinel/holdings")
def api_add_holding(item: HoldingIn):
    items = [x for x in load_holdings() if x["symbol"] != item.symbol.strip()]
    items.append({
        "symbol": item.symbol.strip(),
        "name": item.name.strip() or item.symbol.strip(),
        "entry_price": item.entry_price,
        "shares": item.shares,
    })
    save_holdings(items)
    return {"status": "saved", "count": len(items)}


@app.delete("/api/sentinel/holdings/{symbol}")
def api_del_holding(symbol: str):
    items = [x for x in load_holdings() if x["symbol"] != symbol]
    save_holdings(items)
    return {"status": "deleted", "count": len(items)}


@app.get("/api/sentinel/line-config")
def api_get_line():
    cfg = load_line_config()
    return {"has_token": bool(cfg.get("channel_access_token")), "user_id": cfg.get("user_id", "")}


@app.post("/api/sentinel/line-config")
def api_save_line(cfg: LineConfigIn):
    save_line_config(cfg.model_dump())
    return {"status": "saved"}


@app.post("/api/sentinel/check-now")
def api_check_now():
    return check_intraday_holdings(CURRENT_PARAMS, notify_line=True)


@app.post("/api/sentinel/test-line")
def api_test_line():
    return push_line_message("✅ 技術分析全攻略哨兵：LINE 測試通知連線成功！")
