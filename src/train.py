import argparse
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.monitor import Monitor
import gymnasium as gym

from src.config import ENV_ID, LOG_DIR, MODEL_DIR

def main():
    parser = argparse.ArgumentParser(description="Train the AETHER PPO landing agent.")
    parser.add_argument("--timesteps", type=int, default=500_000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    train_env = make_vec_env(
        ENV_ID,
        n_envs=1,
        seed=args.seed,
        monitor_dir=str(LOG_DIR / "training"),
    )
    eval_env = make_vec_env(ENV_ID, n_envs=1, seed=args.seed + 1000)

    callback = EvalCallback(
        eval_env,
        best_model_save_path=str(MODEL_DIR / "best"),
        log_path=str(LOG_DIR / "evaluation"),
        eval_freq=10_000,
        n_eval_episodes=10,
        deterministic=True,
        render=False,
    )

    model = PPO(
        "MlpPolicy",
        train_env,
        learning_rate=3e-4,
        n_steps=2048,
        batch_size=64,
        n_epochs=10,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        verbose=1,
        tensorboard_log=str(LOG_DIR / "tensorboard"),
        seed=args.seed,
        device="auto",
    )

    print(f"Training AETHER on {ENV_ID} for {args.timesteps:,} timesteps.")
    model.learn(total_timesteps=args.timesteps, callback=callback, tb_log_name="AETHER_PPO")
    model.save(MODEL_DIR / "aether_ppo_final")
    print(f"Training complete. Model saved to {MODEL_DIR / 'aether_ppo_final.zip'}")

    train_env.close()
    eval_env.close()

if __name__ == "__main__":
    main()
