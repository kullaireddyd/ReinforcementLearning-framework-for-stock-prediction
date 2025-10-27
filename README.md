# RL_Project

Lightweight RL trading project using Stable-Baselines3. Trains DQN / A2C / PPO on a custom stock trading environment and saves results per-stock.

## Features
- Train DQN, A2C, PPO
- Per-stock results folder with plots and JSON
- Fixed-seed reproducibility hooks (numpy / random / torch / tf)
- Save trained models and evaluation plots

## Requirements
- Python 3.8+ (Windows)
- pip packages:
  - stable-baselines3
  - gym (or gymnasium compatible with custom env)
  - torch (or tensorflow if using TF models)
  - numpy
  - pandas
  - matplotlib
  - yfinance (if data loader uses it)

Install:
```bash
python -m pip install stable-baselines3 torch gym numpy pandas matplotlib yfinance
```

## Project layout
- data/              - data loader utilities
- envs/              - StockTradingEnv and DiscreteStockTradingEnv
- models/            - training code (train_models.py)
- evaluation/        - evaluate.py + results directory
- main.py            - pipeline: load → train → evaluate for list of stocks
- README.md

## How to run
1. Edit the stock list in `main.py` (variable `stock_symbols`) to the symbols you want, e.g.:
   ```python
   stock_symbols = ["IBM", "ADBE", "CAT", "EA", "MSFT"]
   ```
2. Optional: adjust `initial_balance`, `window_size`, `total_timesteps`.
3. Run from project root (Windows):
   ```powershell
   python main.py
   ```

The script processes each stock sequentially. For each stock a folder is created at:
`evaluation/results/<SYMBOL>/`
Inside you will find subfolders (per algorithm) containing plots and JSON result files. Trained models are saved under `./models/` when enabled.

## Reproducibility notes
- A fixed seed (SEED variable in `main.py`) seeds python, numpy, and — if available — torch/tensorflow.
- Full bitwise determinism may still be affected by nondeterministic GPU kernels or library internals. For stricter determinism, run on CPU and ensure libraries are in deterministic mode.

## Where results are saved
- Per-stock: `evaluation/results/<SYMBOL>/`
- Per-algo inside the stock folder: `evaluation/results/<SYMBOL>/<ALGO>/`
- Model checkpoints (if enabled): `./models/`

## Common fixes
- If training/evaluation yields different results run-to-run:
  - Ensure SEED in `main.py` is fixed.
  - Seed environments (already attempted in `main.py`).
  - Run on CPU or enable deterministic library options.
- If data loader fails, check `data/data_loader.py` and API keys or data source availability.

## Contact / Next steps
- To change where models/plots are saved, update `base_results_dir` in `main.py`.

