from pathlib import Path
from pydantic import BaseModel

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data_store"
PARQUET_DIR = DATA_DIR / "parquet"
RESULTS_DIR = DATA_DIR / "results"
WATCHLIST_FILE = DATA_DIR / "sentinel_holdings.json"
LINE_CONFIG_FILE = DATA_DIR / "line_config.json"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

BACKTEST_START = "2016-11-30"
BACKTEST_END = "2026-11-27"
INITIAL_CAPITAL = 1_000_000.0

FEE_RATE = 0.001425 * 0.6  # 6折手續費 0.0855%
TAX_STOCK = 0.003          # 股票證交稅 0.3%
TAX_ETF = 0.001            # ETF證交稅 0.1%
SLIPPAGE_RATE = 0.0005     # 預期滑價 0.05%


class TechMasterParams(BaseModel):
    max_holdings: int = 4             # 講義 1.2: 持股保持在 2~5 檔
    max_position_pct: float = 0.25    # 資金平均分配
    hard_stop_pct: float = 0.05       # 講義 5.2: 固定 5% 停損
    take_profit_ma5_trigger: float = 0.10   # 講義 7.1: 獲利 10% 啟動 5 日均線停利法
    trailing_trigger_pct: float = 0.15      # 講義 7.1: 獲利 15% 以上啟動波段移動停利
    trailing_drop_pct: float = 0.08
    breakout_vol_ratio: float = 1.30        # 講義 3.1: 大於 5 日均量 1.3 倍以上
    weekly_dca_amount: float = 5000.0
    weekly_etf_ratio: float = 0.50


DEFAULT_PARAMS = TechMasterParams()
