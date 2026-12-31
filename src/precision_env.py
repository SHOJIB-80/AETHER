
import gymnasium as gym
import numpy as np


class PrecisionLandingReward(gym.Wrapper):
    """
    AETHER v0.3 custom reward wrapper.

    Keeps the original LunarLander physics and observations,
    while adding potential-based precision reward shaping
    and a small engine-use penalty.
    """

    def __init__(self, env):
        super().__init__(env)

        self.gamma = 0.99

        # Initial reward-shaping coefficients.
        self.position_weight = 1.0
        self.horizontal_speed_weight = 1.5
        self.vertical_speed_weight = 2.0
        self.angle_weight = 1.5
        self.rotation_weight = 0.5

        # Engine-use penalty per activated engine action.
        self.main_engine_cost = 0.03
        self.side_engine_cost = 0.01

        self.previous_potential = 0.0
        self.engine_activations = 0
        self.main_engine_activations = 0
        self.side_engine_activations = 0

    def potential(self, obs):
        """
        A lower potential means the lander is in a
        less desirable state.

        LunarLander observations:
        x, y, vx, vy, angle, angular_velocity,
        left_leg_contact, right_leg_contact
        """

        x = float(obs[0])
        vx = float(obs[2])
        vy = float(obs[3])
        angle = float(obs[4])
        angular_velocity = float(obs[5])

        cost = (
            self.position_weight * abs(x)
            + self.horizontal_speed_weight * abs(vx)
            + self.vertical_speed_weight * abs(vy)
            + self.angle_weight * abs(angle)
            + self.rotation_weight * abs(angular_velocity)
        )

        return -cost

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)

        self.previous_potential = self.potential(obs)

        self.engine_activations = 0
        self.main_engine_activations = 0
        self.side_engine_activations = 0

        return obs, info

    def step(self, action):
        obs, base_reward, terminated, truncated, info = (
            self.env.step(action)
        )

        current_potential = self.potential(obs)

        # Potential-based reward shaping.
        shaping_reward = (
            self.gamma * current_potential
            - self.previous_potential
        )

        self.previous_potential = current_potential

        # Track engine use.
        engine_cost = 0.0

        if action == 2:
            self.engine_activations += 1
            self.main_engine_activations += 1
            engine_cost = self.main_engine_cost

        elif action in (1, 3):
            self.engine_activations += 1
            self.side_engine_activations += 1
            engine_cost = self.side_engine_cost

        total_reward = (
            float(base_reward)
            + shaping_reward
            - engine_cost
        )

        info = dict(info)
        info["base_reward"] = float(base_reward)
        info["shaping_reward"] = float(shaping_reward)
        info["engine_cost"] = float(engine_cost)
        info["engine_activations"] = self.engine_activations
        info["main_engine_activations"] = (
            self.main_engine_activations
        )
        info["side_engine_activations"] = (
            self.side_engine_activations
        )

        return (
            obs,
            total_reward,
            terminated,
            truncated,
            info,
        )
