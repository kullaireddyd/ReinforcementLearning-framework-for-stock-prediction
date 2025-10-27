from utils.metrics import sharpe_ratio
import matplotlib.pyplot as plt
import numpy as np
import os
import json
from datetime import datetime

def evaluate_models(models, eval_env, initial_balance, results_dir=None, max_steps=None):
    """
    Evaluate multiple RL models (DQN, PPO, A2C) on a stock trading environment.

    Args:
        models (dict): {'model_name': model_instance}
        eval_env (gym.Env): evaluation environment
        initial_balance (float): starting balance of env
        results_dir (str, optional): directory to save results and plots
        max_steps (int, optional): max steps to run evaluation
    """
    results = {}

    # setup results directory
    base_dir = os.path.dirname(__file__)
    if results_dir is None:
        results_dir = os.path.join(base_dir, "results")
    else:
        if not os.path.isabs(results_dir):
            results_dir = os.path.join(base_dir, results_dir)
    os.makedirs(results_dir, exist_ok=True)

    for name, model in models.items():
        # reset a fresh copy of environment
        if hasattr(eval_env, 'unwrapped'):
            env_copy = eval_env.unwrapped
        else:
            env_copy = eval_env

        obs, _ = env_copy.reset()
        terminated, truncated = False, False
        net_worths = []
        step_count = 0
        if max_steps is None:
            max_steps = getattr(env_copy, 'n_steps', 5000)

        while not (terminated or truncated) and step_count < max_steps:
            # handle vectorized envs
            if hasattr(env_copy, 'num_envs') and env_copy.num_envs > 1:
                action, _ = model.predict(obs, deterministic=True)
                action = action[0]
            else:
                action, _ = model.predict(obs, deterministic=True)

            obs, reward, terminated, truncated, _ = env_copy.step(action)
            net_worths.append(env_copy.net_worth)
            step_count += 1

        # compute profit
        profit = (env_copy.net_worth / initial_balance - 1) * 100
        # compute relative returns for sharpe
        returns = np.diff(net_worths) / net_worths[:-1]
        sharpe = sharpe_ratio(returns)

        # store results
        results[name] = {
            'net_worth': float(env_copy.net_worth),
            'profit': float(profit),
            'sharpe': float(sharpe) if np.isfinite(sharpe) else None,
            'algo_type': type(model).__name__
        }

        print(f"\n--- {name} Results ---")
        print(f"Final Net Worth: {env_copy.net_worth:.2f}")
        print(f"Profit/Loss: {profit:.2f}%")
        print(f"Sharpe Ratio: {sharpe:.2f}")

        # plot net worth
        plt.figure(figsize=(8, 3))
        plt.plot(net_worths, label=f'{name} Net Worth')
        plt.title(f'{name} Performance')
        plt.xlabel('Steps')
        plt.ylabel('Net Worth')
        plt.legend()
        # save plot
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        safe_name = name.replace(" ", "_")
        plot_path = os.path.join(results_dir, f"{safe_name}_net_worth_{timestamp}.png")
        plt.savefig(plot_path, bbox_inches='tight')
        plt.close()
        print(f"Saved plot: {plot_path}")

        # save individual model results JSON
        json_path = os.path.join(results_dir, f"{safe_name}_results_{timestamp}.json")
        with open(json_path, "w") as f:
            json.dump({name: results[name]}, f, indent=2)
        print(f"Saved results: {json_path}")

    # save summary of all results
    summary_path = os.path.join(results_dir, f"summary_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json")
    with open(summary_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved summary: {summary_path}")

    # print summary
    print("\n=== Summary ===")
    for name, r in results.items():
        sharpe_val = r['sharpe'] if r['sharpe'] is not None else float('nan')
        print(f"{name} ({r['algo_type']}): Net Worth={r['net_worth']:.2f}, Profit={r['profit']:.2f}%, Sharpe={sharpe_val:.2f}")
