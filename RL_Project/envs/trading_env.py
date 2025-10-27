import gymnasium as gym
from gymnasium import spaces
import numpy as np

class StockTradingEnv(gym.Env):
    """
    Continuous Stock Trading Environment - A2C Safe Version
    - Action: float in [-1,1]
        -1 → Sell all, 1 → Buy all, 0 → Hold
    - Observation: window of normalized features + balance + portfolio exposure + net_worth
    """
    metadata = {'render.modes': ['human']}

    def __init__(self, df, window_size=10, initial_balance=10000, transaction_fee_percent=0.001):
        super().__init__()
        self.df = df.reset_index(drop=True).fillna(1e-8)  # replace NaNs
        self.n_steps = len(self.df)
        self.window_size = window_size
        self.initial_balance = initial_balance
        self.transaction_fee_percent = transaction_fee_percent

        # Continuous action space
        self.action_space = spaces.Box(low=-1, high=1, shape=(1,), dtype=np.float32)

        # Observation: flattened window + balance + shares exposure + net worth
        self.observation_space = spaces.Box(
            low=0, high=1, shape=(window_size * len(df.columns) + 3,), dtype=np.float32
        )
        

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if self.n_steps <= self.window_size:
            self.start_index = 0
        else:
            self.start_index = np.random.randint(0, self.n_steps - self.window_size - 1)
        self.current_step = self.start_index + self.window_size
        self.balance = self.initial_balance
        self.shares_held = 0
        self.net_worth = self.balance
        self.prev_net_worth = self.balance
        self.trades = []
        self.no_change_steps = 0
        obs = self._get_observation()
        return obs, {}

    def _get_observation(self):
        window = self.df.iloc[self.current_step - self.window_size:self.current_step].copy()
        window = window.replace(0, 1e-8)
        window = window / window.iloc[0]  # safe normalization
        window = window.values.flatten()

        price = max(float(self.df['Close'].iloc[self.current_step - 1]), 1e-8)

        additional = np.array([
            self.balance / max(self.initial_balance, 1e-8),
            (self.shares_held * price) / max(self.initial_balance, 1e-8),
            self.net_worth / max(self.initial_balance, 1e-8)
        ], dtype=np.float32)

        obs = np.concatenate((window, additional)).astype(np.float32)

        # Debug: detect NaNs
        if np.isnan(obs).any():
            print(f"[Warning] NaN in observation at step {self.current_step}")

        return obs

    def step(self, action):
        action = float(np.clip(action, -1, 1))
        price = max(float(self.df['Close'].iloc[self.current_step]), 1e-8)

        # --- Buy ---
        if action > 0:
            buy_fraction = action
            amount_to_invest = self.balance * buy_fraction * (1 - self.transaction_fee_percent)
            shares_to_buy = amount_to_invest / price
            self.shares_held += shares_to_buy
            self.balance -= amount_to_invest
            self.trades.append({'step': self.current_step, 'type': 'BUY', 'price': price, 'fraction': buy_fraction})

        # --- Sell ---
        elif action < 0 and self.shares_held > 0:
            sell_fraction = -action
            shares_to_sell = self.shares_held * sell_fraction
            proceeds = shares_to_sell * price * (1 - self.transaction_fee_percent)
            self.balance += proceeds
            self.shares_held -= shares_to_sell
            self.trades.append({'step': self.current_step, 'type': 'SELL', 'price': price, 'fraction': sell_fraction})

        # --- Update state ---
        self.current_step += 1
        terminated = self.current_step >= self.n_steps
        prev_worth = max(self.net_worth, 1e-8)
        self.net_worth = self.balance + self.shares_held * price

        # --- Reward (safe division + clipping) ---
        reward = (self.net_worth - prev_worth) / prev_worth
        reward = np.clip(reward, -1, 1)

        # End-of-episode bonus/penalty
        if terminated:
            reward += (self.net_worth - self.initial_balance) / max(self.initial_balance, 1e-8)

        # Early stop if stagnant
        if abs(self.net_worth - prev_worth) < 1e-3:
            self.no_change_steps += 1
        else:
            self.no_change_steps = 0
        if self.no_change_steps > 50:
            terminated = True

        self.prev_net_worth = self.net_worth
        obs = self._get_observation()
        return obs, reward, terminated, False, {}

# --- Discrete wrapper for DQN (unchanged) ---
class DiscreteStockTradingEnv(gym.Wrapper):
    def __init__(self, env, n_actions=5):
        super().__init__(env)
        self.n_actions = n_actions
        self.action_space = gym.spaces.Discrete(n_actions)
        self.fractions = np.linspace(-1, 1, n_actions)

    def step(self, action):
        fraction = float(self.fractions[action])
        return self.env.step(fraction)

    def reset(self, **kwargs):
        return self.env.reset(**kwargs)
