from dataclasses import dataclass
from pathlib import Path

@dataclass(frozen=True)
class Settings:
    base_url: str = "https://www.okx.com"
    timeframes: tuple = ("5m", "15m", "1H", "4H", "1D")
    quote_currency: str = "USDT"
    candle_limit: int = 300
    timeout: int = 20
    workers: int = 6
    feature_count: int = 3000
    model_layers: int = 50
    model_width: int = 16
    learning_rate: float = 0.0002
    min_train_samples: int = 30
    min_signal_score: float = 0.64
    signal_quality_min_score: float = 60.0
    min_quote_volume_24h: float = 30000.0
    max_signal_spread_pct: float = 0.005
    watch_min_signal_score: float = 0.66
    watch_min_quality_score: float = 62.0
    max_open_signals: int = 50
    fee_rate: float = 0.001
    slippage_rate: float = 0.0005
    initial_equity: float = 1000.0
    trailing_start_progress: float = 0.30
    trailing_initial_lock: float = 0.01
    trailing_step_progress: float = 0.05
    trailing_step_lock: float = 0.05
    pattern_window: int = 20
    mutation_batch_size: int = 50
    state_dir: Path = Path("state")
    paper_only: bool = True

SETTINGS = Settings()
