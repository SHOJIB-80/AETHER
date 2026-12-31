import gymnasium as gym
from src.config import ENV_ID

def main():
    env = gym.make(ENV_ID, render_mode="human")
    observation, info = env.reset(seed=42)
    print(f"Environment: {ENV_ID}")
    print(f"Observation shape: {observation.shape}")
    print(f"Action space: {env.action_space}")
    print("A simulation window should open. Close it to finish.")
    try:
        terminated = truncated = False
        while not (terminated or truncated):
            action = env.action_space.sample()
            observation, reward, terminated, truncated, info = env.step(action)
    finally:
        env.close()

if __name__ == "__main__":
    main()
