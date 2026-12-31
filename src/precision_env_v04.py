
import gymnasium as gym
import numpy as np


class PrecisionLandingRewardV04(gym.Wrapper):
    """
    AETHER v0.4

    Potential-based reward shaping for precision landing.
    Preserves the original LunarLander reward.
    """

    def __init__(self, env):
        super().__init__(env)

        self.gamma = 0.99

        # Reward-shaping weights.
        self.position_weight = 1.0
        self.horizontal_speed_weight = 1.2
        self.vertical_speed_weight = 2.5
        self.angle_weight = 1.5
        self.rotation_weight = 0.5

        # Engine-use proxy costs.
        self.main_engine_cost = 0.003
        self.side_engine_cost = 0.001

        self.previous_potential = 0.0

        self.main_engine_activations = 0
        self.side_engine_activations = 0
        self.total_engine_activations = 0

    def potential(self, obs):
        """
        LunarLander observation:
        0: horizontal position relative to world center
        1: vertical position relative to landing-pad height
        2: horizontal velocity
        3: vertical velocity (positive = upward)
        4: angle
        5: angular velocity
        6: left leg contact
        7: right leg contact
        """

        x = float(obs[0])
        altitude = max(float(obs[1]), 0.0)

        vx = abs(float(obs[2]))
        vy = float(obs[3])

        angle = abs(float(obs[4]))
        angular_velocity = abs(float(obs[5]))

        # Downward velocity is negative in Box2D.
        downward_speed = max(0.0, -vy)

        # Increase braking importance near the landing pad.
        descent_factor = np.clip(
            1.0 - altitude / 0.8,
            0.0,
            1.0
        )

        cost = (
            self.position_weight * abs(x)
            + self.horizontal_speed_weight * vx
            + self.vertical_speed_weight
            * descent_factor * downward_speed
            + self.angle_weight * angle
            + self.rotation_weight * angular_velocity
        )

        return -float(cost)

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)

        self.previous_potential = self.potential(obs)

        self.main_engine_activations = 0
        self.side_engine_activations = 0
        self.total_engine_activations = 0

        return obs, info

    def step(self, action):
        obs, base_reward, terminated, truncated, info = (
            self.env.step(action)
        )

        current_potential = self.potential(obs)

        # Terminal states use zero potential.
        # Time-limit truncations retain their state potential.
        next_potential = (
            0.0 if terminated else current_potential
        )

        shaping_reward = (
            self.gamma * next_potential
            - self.previous_potential
        )

        self.previous_potential = (
            0.0 if terminated else current_potential
        )

        engine_cost = 0.0

        if action == 2:
            self.main_engine_activations += 1
            engine_cost = self.main_engine_cost

        elif action in (1, 3):
            self.side_engine_activations += 1
            engine_cost = self.side_engine_cost

        self.total_engine_activations = (
            self.main_engine_activations
            + self.side_engine_activations
        )

        total_reward = (
            float(base_reward)
            + float(shaping_reward)
            - engine_cost
        )

        info = dict(info)

        info["base_reward"] = float(base_reward)
        info["shaping_reward"] = float(shaping_reward)
        info["engine_cost"] = float(engine_cost)

        info["main_engine_activations"] = (
            self.main_engine_activations
        )

        info["side_engine_activations"] = (
            self.side_engine_activations
        )

        info["total_engine_activations"] = (
            self.total_engine_activations
        )

        return (
            obs,
            total_reward,
            terminated,
            truncated,
            info
        )
