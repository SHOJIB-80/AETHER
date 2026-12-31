import argparse
import gymnasium as gym
from stable_baselines3 import PPO
from src.config import ENV_ID, MODEL_DIR

def main():
    parser = argparse.ArgumentParser(description="Watch the AETHER agent land.")
    parser.add_argument("--model", default=str(MODEL_DIR / "best" / "best_model"))
    parser.add_argument("--episodes", type=int, default=5)
    args = parser.parse_args()

    model = PPO.load(args.model)
    env = gym.make(ENV_ID, render_mode="human")
    try:
        for episode in range(args.episodes):
            obs, info = env.reset()
            total_reward = 0.0
            terminated = truncated = False
            while not (terminated or truncated):
                action, _ = model.predict(obs, deterministic=True)
                obs, reward, terminated, truncated, info = env.step(action)
                total_reward += float(reward)
            print(f"Episode {episode + 1}: reward={total_reward:.2f}")
    finally:
        env.close()

if __name__ == "__main__":
    main()
