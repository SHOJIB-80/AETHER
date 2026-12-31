
import gymnasium as gym
from collections import Counter
from stable_baselines3 import PPO

from src.config import ENV_ID, MODEL_DIR

model = PPO.load(
    MODEL_DIR / "v04" / "aether_v04_final"
)

env = gym.make(ENV_ID)

action_names = {
    0: "NO_ENGINE",
    1: "LEFT_ENGINE",
    2: "MAIN_ENGINE",
    3: "RIGHT_ENGINE"
}

try:
    for episode in range(3):

        obs, info = env.reset(seed=10000 + episode)

        terminated = False
        truncated = False
        total_reward = 0.0
        actions = Counter()

        print(f"\n{'='*45}")
        print(f"EPISODE {episode + 1}")
        print(f"{'='*45}")

        print("Initial observation:", obs)

        while not (terminated or truncated):

            action, _ = model.predict(
                obs,
                deterministic=True
            )

            actions[int(action)] += 1

            obs, reward, terminated, truncated, info = (
                env.step(int(action))
            )

            total_reward += float(reward)

        base = env.unwrapped

        print("\nACTION COUNTS:")

        for action, count in sorted(actions.items()):
            print(
                action_names[action],
                ":",
                count
            )

        print("\nFINAL STATE:")
        print("Position:", base.lander.position)
        print("Velocity:", base.lander.linearVelocity)
        print("Angle:", base.lander.angle)

        print("\nOBSERVATION:")
        print(obs)

        print("\nTERMINATION:")
        print("Game over:", base.game_over)
        print("Terminated:", terminated)
        print("Truncated:", truncated)

        print("\nTOTAL REWARD:", round(total_reward, 2))

finally:
    env.close()
