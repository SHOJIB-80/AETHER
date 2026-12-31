
import argparse

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.env_util import make_vec_env

from src.config import ENV_ID, LOG_DIR, MODEL_DIR
from src.precision_env_v04 import PrecisionLandingRewardV04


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

    model_dir = MODEL_DIR / "v04"
    log_dir = LOG_DIR / "v04"

    model_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    train_env = make_vec_env(
        ENV_ID,
        n_envs=1,
        seed=args.seed,
        wrapper_class=PrecisionLandingRewardV04,
        monitor_dir=str(log_dir / "training"),
    )

    checkpoint_callback = CheckpointCallback(
        save_freq=50_000,
        save_path=str(model_dir / "checkpoints"),
        name_prefix="aether_v04",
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
    print(" AETHER v0.4 PRECISION TRAINING")
    print("====================================")
    print(f"Environment: {ENV_ID}")
    print(f"Timesteps: {args.timesteps:,}")
    print(f"Seed: {args.seed}")

    model.learn(
        total_timesteps=args.timesteps,
        callback=checkpoint_callback,
        tb_log_name="AETHER_PPO_v04",
    )

    final_path = model_dir / "aether_v04_final"
    model.save(final_path)

    print("\nTraining completed!")
    print(f"Final model: {final_path}.zip")
    print(f"Checkpoints: {model_dir / 'checkpoints'}")

    train_env.close()


if __name__ == "__main__":
    main()
