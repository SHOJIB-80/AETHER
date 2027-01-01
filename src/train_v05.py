"""AETHER v0.5 — baseline-guided fine-tuning (NOT from-scratch training).

Loads the preserved v0.2 baseline (models/best/best_model.zip), keeps
observation/action spaces unchanged, and fine-tunes with a low learning
rate in a SEPARATE output directory. The baseline files are never
overwritten. Checkpoints are saved frequently so each can be compared
with the independent evaluator (src.evaluate, raw env):

    python -m src.train_v05 --timesteps 100000 --lr 0.00005
    python -m src.evaluate --model models/v05/checkpoints/aether_v05_50000_steps
    python -m src.evaluate --model models/v05/aether_v05_final

Controls / ablations:
    --no-shaping   Fine-tune with the RAW env (unchanged-reward control).
                   Use the same timesteps/LR to judge whether the new
                   reward terms actually help.

Select checkpoints by evaluator precision metrics on development seeds
(10000-10049), never by shaped training reward. Reserve unseen seeds
(e.g. 20000-20099) for the final comparison.
"""

import argparse
from pathlib import Path

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback, EvalCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.utils import get_schedule_fn  # noqa: F401 (kept for older SB3 compat)

from src.config import ENV_ID, LOG_DIR, MODEL_DIR


def main():
    parser = argparse.ArgumentParser(description="Fine-tune AETHER v0.5 from the v0.2 baseline.")
    parser.add_argument("--timesteps", type=int, default=100_000,
                        help="Additional fine-tuning steps (default 100000).")
    parser.add_argument("--lr", type=float, default=5e-5,
                        help="Constant learning rate (default 5e-5; try 1e-5..1e-4).")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--base-model", default=str(MODEL_DIR / "best" / "best_model"),
                        help="Baseline checkpoint to load (default models/best/best_model).")
    parser.add_argument("--run-name", default="v05",
                        help="Output subfolder under models/ and logs/ (default v05).")
    parser.add_argument("--eval-freq", type=int, default=10_000)
    parser.add_argument("--checkpoint-freq", type=int, default=10_000)
    parser.add_argument("--no-shaping", action="store_true",
                        help="Control run: fine-tune on the raw env, no v0.5 wrapper.")
    args = parser.parse_args()

    if args.timesteps <= 0:
        raise SystemExit("ERROR: --timesteps must be positive.")

    out_model_dir = MODEL_DIR / args.run_name
    out_log_dir = LOG_DIR / args.run_name
    (out_model_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
    (out_log_dir / "training").mkdir(parents=True, exist_ok=True)

    if args.no_shaping:
        env_wrapper = None
        print("CONTROL RUN: raw env, no precision wrapper.")
    else:
        from src.precision_env_v05 import PrecisionFineTuneRewardV05
        env_wrapper = PrecisionFineTuneRewardV05
        print("Fine-tuning WITH v0.5 precision wrapper.")

    train_env = make_vec_env(
        ENV_ID,
        n_envs=1,
        seed=args.seed,
        monitor_dir=str(out_log_dir / "training"),
        wrapper_class=env_wrapper,
    )
    # Eval env is ALWAYS raw: best-checkpoint selection must use the
    # original reward, then be verified with src.evaluate precision metrics.
    eval_env = make_vec_env(ENV_ID, n_envs=1, seed=args.seed + 1000)

    callbacks = [
        EvalCallback(
            eval_env,
            best_model_save_path=str(out_model_dir / "best_raw"),
            log_path=str(out_log_dir / "evaluation"),
            eval_freq=args.eval_freq,
            n_eval_episodes=10,
            deterministic=True,
            render=False,
        ),
        CheckpointCallback(
            save_freq=args.checkpoint_freq,
            save_path=str(out_model_dir / "checkpoints"),
            name_prefix=f"aether_{args.run_name}",
        ),
    ]

    print(f"Loading baseline: {args.base_model}")
    model = PPO.load(str(args.base_model), env=train_env, device="auto",
                       custom_objects={"learning_rate": args.lr})
    print(f"Fine-tuning for {args.timesteps:,} steps at lr={args.lr:g} ...")
    print(f"Outputs: {out_model_dir}  (baseline untouched)")

    # reset_num_timesteps=True (default) restarts the counter for this run,
    # so checkpoint names show steps of THIS fine-tune, e.g. _50000_steps.
    model.learn(
        total_timesteps=args.timesteps,
        callback=callbacks,
        tb_log_name=f"AETHER_{args.run_name}",
        reset_num_timesteps=True,
    )

    final_path = out_model_dir / f"aether_{args.run_name}_final"
    model.save(final_path)
    print(f"Done. Final model: {final_path}.zip")
    print("Next: evaluate EVERY checkpoint with src.evaluate on seeds 10000-10049,")
    print("then compare the best one on held-out seeds 20000-20049 vs the baseline.")

    train_env.close()
    eval_env.close()


if __name__ == "__main__":
    main()
