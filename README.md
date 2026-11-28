# Aicrypto

A paper-only OKX Spot USDT market research and signal-learning engine.

## Configuration
- All live OKX Spot instruments quoted in USDT.
- Five timeframes: 5m, 15m, 1H, 4H, 1D.
- 3,000 initial deterministic feature specifications.
- 50-hidden-layer NumPy model architecture.
- Candle-pattern discovery over the latest 20 completed candles.
- Learning labels are admitted only after paper signals close.
- Candidate mutations and discovered patterns require out-of-sample validation before promotion.

## Run locally
```bash
python -m pip install -r requirements.txt
python -m aicrypto
```

## GitHub Actions
The workflow performs bounded scan cycles and persists the state snapshot. GitHub Actions is not a guaranteed 24/7 host; quotas, concurrency and dispatch limits apply. It deliberately avoids an uncontrolled self-dispatch loop.

## Safety
Paper trading only. The implementation uses public OKX market-data endpoints and contains no live order placement.
