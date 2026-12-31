
import gymnasium as gym
from stable_baselines3 import PPO

from src.config import ENV_ID, MODEL_DIR

model_path = MODEL_DIR / "best" / "best_model"

print("\nINSPECTING MODEL:", model_path)

model = PPO.load(model_path)

env = gym.make(ENV_ID)

try:
    for episode in range(10):
        obs, info = env.reset(seed=10000 + episode)

        terminated = False
        truncated = False
        total_reward = 0

        while not (terminated or truncated):
            action, _ = model.predict(
                obs, deterministic=True
            )

            obs, reward, terminated, truncated, info = (
                env.step(action)
            )

            total_reward += reward

        base = env.unwrapped

        print(f"\nEpisode {episode + 1}")
        print("Terminated:", terminated)
        print("Truncated:", truncated)
        print("Game over:", base.game_over)
        print("Left leg:", obs[6])
        print("Right leg:", obs[7])
        print("Reward:", round(total_reward, 2))
        print("Lander awake:", base.lander.awake)

finally:
    env.close()
