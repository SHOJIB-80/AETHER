
import argparse
import csv
import numpy as np
import gymnasium as gym
from stable_baselines3 import PPO

from src.config import ENV_ID, MODEL_DIR, RESULTS_DIR

# Initial engineering thresholds (simulation units).
MAX_SAFE_HORIZONTAL_SPEED = 0.30
MAX_SAFE_VERTICAL_SPEED = 0.30
MAX_SAFE_ANGLE = 0.20


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=50)
    parser.add_argument(
        "--model",
        default=str(MODEL_DIR / "best" / "best_model")
    )
    args = parser.parse_args()

    model = PPO.load(args.model)
    env = gym.make(ENV_ID)

    results = []

    try:
        for episode in range(args.episodes):
            obs, info = env.reset(seed=10000 + episode)

            base = env.unwrapped
            total_reward = 0.0
            steps = 0
            terminated = truncated = False

            touchdown = None
            previous_both_legs = False

            while not (terminated or truncated):
                action, _ = model.predict(
                    obs, deterministic=True
                )

                obs, reward, terminated, truncated, info = (
                    env.step(action)
                )

                total_reward += float(reward)
                steps += 1

                left = bool(obs[6] > 0.5)
                right = bool(obs[7] > 0.5)
                both = left and right

                # Capture the first frame when both legs
                # make contact, not the final frozen state.
                if both and not previous_both_legs:
                    velocity = base.lander.linearVelocity

                    touchdown = {
                        "horizontal_speed": abs(
                            float(velocity.x)
                        ),
                        "vertical_speed": abs(
                            float(velocity.y)
                        ),
                        "angle": abs(
                            float(base.lander.angle)
                        ),
                    }

                previous_both_legs = both

            left = bool(obs[6] > 0.5)
            right = bool(obs[7] > 0.5)

            # Use the environment's actual crash state.
            crashed = bool(base.game_over)

            if truncated:
                status = "TIMEOUT"

            elif crashed:
                status = "CRASH"

            elif terminated and touchdown is None:
                status = "UNVERIFIED_LANDING"

            elif terminated:
                safe = (
                    touchdown["horizontal_speed"]
                    <= MAX_SAFE_HORIZONTAL_SPEED
                    and touchdown["vertical_speed"]
                    <= MAX_SAFE_VERTICAL_SPEED
                    and touchdown["angle"]
                    <= MAX_SAFE_ANGLE
                )

                status = (
                    "SAFE_LANDING" if safe
                    else "HARD_LANDING"
                )

            else:
                status = "INCOMPLETE"

            row = {
                "episode": episode + 1,
                "reward": round(total_reward, 3),
                "steps": steps,
                "status": status,
                "left_leg_contact": left,
                "right_leg_contact": right,
                "touchdown_horizontal_speed": (
                    round(touchdown["horizontal_speed"], 4)
                    if touchdown else None
                ),
                "touchdown_vertical_speed": (
                    round(touchdown["vertical_speed"], 4)
                    if touchdown else None
                ),
                "touchdown_angle": (
                    round(touchdown["angle"], 4)
                    if touchdown else None
                ),
                "terminated": terminated,
                "truncated": truncated,
            }

            results.append(row)

            print(
                f"Episode {episode + 1:03d} | "
                f"{status:20s} | "
                f"Reward: {total_reward:8.2f} | "
                f"Steps: {steps}"
            )

    finally:
        env.close()

    output = RESULTS_DIR / "evaluation_v3.csv"

    with output.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file, fieldnames=results[0].keys()
        )
        writer.writeheader()
        writer.writerows(results)

    statuses = [r["status"] for r in results]
    rewards = [r["reward"] for r in results]

    print("\n========== AETHER EVALUATION V3 ==========")

    for status in [
        "SAFE_LANDING",
        "HARD_LANDING",
        "CRASH",
        "TIMEOUT",
        "UNVERIFIED_LANDING",
        "INCOMPLETE",
    ]:
        print(f"{status}: {statuses.count(status)}")

    safe_count = statuses.count("SAFE_LANDING")

    print(
        f"\nVerified safe landing rate: "
        f"{safe_count / len(results) * 100:.2f}%"
    )
    print(f"Mean reward: {np.mean(rewards):.2f}")
    print(f"Median reward: {np.median(rewards):.2f}")
    print(f"Results saved to: {output}")


if __name__ == "__main__":
    main()
