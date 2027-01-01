
import argparse

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.env_util import make_vec_env

from src.config import ENV_ID, LOG_DIR, MODEL_DIR
from src.precision_env import PrecisionLandingReward


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--timesteps",
        type=int,
        default=500_000
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42
    )

    args = parser.parse_args()

    # Separate directories for v0.3.
    model_dir = MODEL_DIR / "v03"
    log_dir = LOG_DIR / "v03"

    model_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    # Training environment.
    train_env = make_vec_env(
        ENV_ID,
        n_envs=1,
        seed=args.seed,
        wrapper_class=PrecisionLandingReward,
        monitor_dir=str(log_dir / "training"),
    )

    # Evaluation environment uses the same reward wrapper.
    eval_env = make_vec_env(
        ENV_ID,
        n_envs=1,
        seed=args.seed + 1000,
        wrapper_class=PrecisionLandingReward,
    )

    callback = EvalCallback(
        eval_env,
        best_model_save_path=str(model_dir / "best"),
        log_path=str(log_dir / "evaluation"),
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
        tensorboard_log=str(log_dir / "tensorboard"),
        seed=args.seed,
        device="auto",
    )

    print("\n====================================")
    print(" AETHER v0.3 PRECISION TRAINING")
    print("====================================")
    print(f"Timesteps: {args.timesteps:,}")
    print(f"Seed: {args.seed}")
    print("Reward: Custom precision shaping")

    model.learn(
        total_timesteps=args.timesteps,
        callback=callback,
        tb_log_name="AETHER_PPO_v03",
    )

    final_path = model_dir / "aether_v03_final"

    model.save(final_path)

    print("\nTraining completed!")
    print(f"Final model: {final_path}.zip")
    print(f"Best model directory: {model_dir / 'best'}")

    train_env.close()
    eval_env.close()


if __name__ == "__main__":
    main()
