from stable_baselines3 import DQN, A2C, PPO
from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.vec_env import DummyVecEnv
import os

def train_all_models(train_env_cont, train_env_dqn, total_timesteps, save_models=False):
    # Wrap environments in DummyVecEnv
    train_env_cont = DummyVecEnv([lambda: train_env_cont])
    train_env_dqn = DummyVecEnv([lambda: train_env_dqn])

    if save_models:
        os.makedirs('./models', exist_ok=True)
        os.makedirs('./models/DQN', exist_ok=True)
        os.makedirs('./models/A2C', exist_ok=True)
        os.makedirs('./models/PPO', exist_ok=True)

    # Define models with correct env
    models = {
        'DQN': DQN('MlpPolicy', train_env_dqn, verbose=1, learning_rate=1e-4,
                   buffer_size=50000, batch_size=64, gamma=0.99),
        'A2C': A2C('MlpPolicy', train_env_cont, verbose=1, learning_rate=7e-4, gamma=0.99),
        'PPO': PPO('MlpPolicy', train_env_cont, verbose=1, learning_rate=3e-4, gamma=0.99)
    }

    trained_models = {}
    for name, model in models.items():
        print(f"\nTraining {name}...")
        best_model_path = f'./models/{name}/' if save_models else None
        eval_callback = EvalCallback(
            train_env_cont if name != 'DQN' else train_env_dqn,
            best_model_save_path=best_model_path,
            log_path='./logs/', eval_freq=5000, deterministic=True
        )

        model.learn(total_timesteps=total_timesteps, callback=eval_callback)

        if save_models:
            model.save(f'./models/{name}_final')

        trained_models[name] = model

    return trained_models
