import os
import random
import numpy as np

from data.data_loader import load_data
from envs.trading_env import StockTradingEnv, DiscreteStockTradingEnv
from models.train_models import train_all_models
from evaluation.evaluate import evaluate_models

# --------------------------
# Reproducibility / Configuration
# --------------------------
SEED = 42
os.environ['PYTHONHASHSEED'] = str(SEED)
random.seed(SEED)
np.random.seed(SEED)

# PyTorch deterministic options
try:
    import torch
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
except Exception:
    pass

# TensorFlow deterministic options
try:
    import tensorflow as tf
    tf.random.set_seed(SEED)
    os.environ['TF_DETERMINISTIC_OPS'] = '1'
except Exception:
    pass

# --------------------------
# Configuration
# --------------------------
# 
stock_symbols = ["IBM", "ADBE", "CAT", "EA", "MSFT", "AMD", "MSI", "BAC", "NKE",
             "AMAT","AAPL", "NVDA", "ORCL", "RTX", "SBUX", "SHW", "SO", "WM", "DUK"]

initial_balance = 10000
window_size = 10
total_timesteps = 50000

# Base results folder
base_results_dir = os.path.join(os.path.dirname(__file__), "evaluation", "results")
os.makedirs(base_results_dir, exist_ok=True)

for stock_symbol in stock_symbols:
    try:
        print(f"\n====================\nStarting pipeline for {stock_symbol}\n====================")

        # Create folder for this stock
        symbol_results_dir = os.path.join(base_results_dir, stock_symbol)
        os.makedirs(symbol_results_dir, exist_ok=True)

        # Load data
        train_df, eval_df = load_data(stock_symbol)

        # Create environments
        train_env_cont = StockTradingEnv(train_df, window_size=window_size, initial_balance=initial_balance)
        eval_env_cont = StockTradingEnv(eval_df, window_size=window_size, initial_balance=initial_balance)

        train_env_dqn = DiscreteStockTradingEnv(train_env_cont)
        eval_env_dqn = DiscreteStockTradingEnv(eval_env_cont)

        # Seed environments
        for env in [train_env_cont, eval_env_cont, train_env_dqn, eval_env_dqn]:
            try:
                env.reset(seed=SEED)
            except Exception:
                try:
                    env.seed(SEED)
                except Exception:
                    pass
            try:
                env.action_space.seed(SEED)
            except Exception:
                pass

        # Train all models
        trained_models = train_all_models(
            train_env_cont=train_env_cont,
            train_env_dqn=train_env_dqn,
            total_timesteps=total_timesteps,
            save_models=True
        )

        # Evaluate models individually
        for algo_name, model in trained_models.items():
            if algo_name == 'DQN':
                eval_env_algo = eval_env_dqn
            else:
                eval_env_algo = eval_env_cont

            algo_results_dir = os.path.join(symbol_results_dir, algo_name)
            os.makedirs(algo_results_dir, exist_ok=True)

            evaluate_models(
                models={algo_name: model},
                eval_env=eval_env_algo,
                initial_balance=initial_balance,
                results_dir=algo_results_dir
            )

        print(f"Completed pipeline for {stock_symbol}")

    except Exception as e:
        print(f"Error processing {stock_symbol}: {e}")
        continue

print("\nAll stocks processed successfully!")
