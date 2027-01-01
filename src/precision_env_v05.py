"""AETHER v0.5 precision fine-tuning reward wrapper.

IMPORTANT DESIGN NOTES (read before changing weights)
-----------------------------------------------------
- Base LunarLander reward is kept unchanged. Extra terms below are
  logged separately in info["aether_components"] so experiments stay
  auditable. Shaped reward and raw reward must never be compared
  directly; always evaluate checkpoints with src.evaluate (raw env).
- Potential shaping uses gamma * Phi(next) - Phi(prev), with Phi = 0 on
  true termination and Phi(next) retained on truncation.
- Direct per-step penalties and terminal bonuses DELIBERATELY change
  the objective (that is the point of fine-tuning for precision).
  They are small and capped: crashing must never become preferable
  to gentle braking.
- Engine terms are a declared proxy only. This simulator has no fuel
  tank; do not report them as fuel consumption.
- Speeds/positions below are RAW Box2D simulation units taken from
  env.unwrapped.lander, not normalised observations.
"""

import numpy as np
import gymnasium as gym


class PrecisionFineTuneRewardV05(gym.Wrapper):
    """Baseline-guided precision wrapper for v0.5 fine-tuning."""

    def __init__(self, env):
        super().__init__(env)
        self.gamma = 0.99

        # --- potential weights (normalised obs, as in v0.3/v0.4) ---
        self.w_x = 1.0
        self.w_vx = 1.2
        self.w_vy_down = 2.5      # altitude-weighted downward speed (v0.4 idea)
        self.w_angle = 1.5
        self.w_angvel = 0.5

        # --- direct per-step penalties (raw units) ---
        self.airtime_penalty = 0.05          # per step: discourage hovering (raised after smoke test: timeouts grew)
        self.excess_descent_weight = 1.5     # per (unit/s excess) per step, capped
        self.excess_descent_cap = 2.0        # max penalty per step from this term
        self.low_altitude_vx_weight = 0.30   # |vx| penalty when altitude < 2.0

        # --- extra engine proxy costs (on top of env's own -0.30/-0.03) ---
        self.main_engine_cost = 0.05
        self.side_engine_cost = 0.01

        # --- terminal terms ---
        self.bonus_both_legs_on_pad = 30.0
        self.bonus_body_on_pad = 10.0
        self.penalty_settled_off_pad = -20.0
        self.bonus_gentle_touchdown = 30.0   # |vy|<=0.30, |vx|<=0.30, |angle|<=0.20
        self.bonus_ok_touchdown = 10.0       # |vy|<=0.50, |vx|<=0.40, |angle|<=0.20
        self.penalty_hard_touchdown = -15.0  # first contact faster than "ok"
        self.penalty_crash_extra = -25.0     # env already gives -100
        self.penalty_oob_extra = -25.0

        self._reset_episode_state(initial_obs=None)

    # ------------------------------------------------------------------
    def _reset_episode_state(self, initial_obs=None):
        self.previous_potential = (
            self._potential(initial_obs) if initial_obs is not None else 0.0
        )
        self.steps = 0
        self.main_count = 0
        self.side_count = 0
        self.first_contact_pre = None   # dict(vx, vy, angle) raw, pre-step
        self._prev_any_leg = False
        self.components = {
            "shaping": 0.0,
            "excess_descent_penalty": 0.0,
            "low_altitude_vx_penalty": 0.0,
            "airtime_penalty": 0.0,
            "engine_cost": 0.0,
            "terminal_bonus": 0.0,
        }

    def _potential(self, obs):
        x = float(obs[0])
        altitude_norm = max(float(obs[1]), 0.0)
        vx = abs(float(obs[2]))
        downward = max(0.0, -float(obs[3]))
        descent_factor = float(np.clip(1.0 - altitude_norm / 0.8, 0.0, 1.0))
        cost = (
            self.w_x * abs(x)
            + self.w_vx * vx
            + self.w_vy_down * descent_factor * downward
            + self.w_angle * abs(float(obs[4]))
            + self.w_angvel * abs(float(obs[5]))
        )
        return -float(cost)

    def _raw_state(self):
        """Raw lander state from the unwrapped env (sim units)."""
        base = self.env.unwrapped
        lander = base.lander
        helipad_y = float(getattr(base, "helipad_y", 3.3333333))
        altitude = float(lander.position.y) - helipad_y - 0.6  # ~ leg clearance
        return {
            "x": float(lander.position.x),
            "y": float(lander.position.y),
            "vx": float(lander.linearVelocity.x),
            "vy": float(lander.linearVelocity.y),
            "angle": float(lander.angle),
            "altitude": altitude,
            "helipad_x1": float(getattr(base, "helipad_x1", 8.0)),
            "helipad_x2": float(getattr(base, "helipad_x2", 12.0)),
            "game_over": bool(getattr(base, "game_over", False)),
            "awake": bool(lander.awake),
        }

    @staticmethod
    def desired_downward_speed(altitude):
        """Gentle near ground (0.30), faster when high (cap 2.5)."""
        return float(np.clip(0.30 + 0.25 * max(altitude, 0.0), 0.30, 2.5))

    def _terminal_bonus(self, obs, terminated, truncated, raw):
        if truncated or not terminated:
            return 0.0
        base = self.env.unwrapped
        out_of_bounds = abs(float(obs[0])) >= 1.0
        if raw["game_over"]:
            return self.penalty_crash_extra
        if out_of_bounds:
            return self.penalty_oob_extra
        if raw["awake"]:
            return 0.0  # unknown termination: no bonus, no extra penalty

        # Settled (asleep). Pad position from actual leg bodies if present.
        bonus = 0.0
        legs = getattr(base, "legs", None)
        if legs is not None and len(legs) == 2:
            leg_xs = [float(legs[0].position.x), float(legs[1].position.x)]
            both_on = all(raw["helipad_x1"] <= lx <= raw["helipad_x2"] for lx in leg_xs)
            body_on = raw["helipad_x1"] <= raw["x"] <= raw["helipad_x2"]
        else:
            both_on = raw["helipad_x1"] <= raw["x"] <= raw["helipad_x2"]
            body_on = both_on
        if both_on:
            bonus += self.bonus_both_legs_on_pad
        elif body_on:
            bonus += self.bonus_body_on_pad
        else:
            bonus += self.penalty_settled_off_pad

        # Touchdown quality from FIRST either-leg contact (pre-step raw).
        fc = self.first_contact_pre
        if fc is not None:
            avx, avy, aang = abs(fc["vx"]), abs(fc["vy"]), abs(fc["angle"])
            if avy <= 0.30 and avx <= 0.30 and aang <= 0.20:
                bonus += self.bonus_gentle_touchdown
            elif avy <= 0.50 and avx <= 0.40 and aang <= 0.20:
                bonus += self.bonus_ok_touchdown
            else:
                bonus += self.penalty_hard_touchdown
        return float(bonus)

    # ------------------------------------------------------------------
    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self._reset_episode_state(initial_obs=obs)
        return obs, info

    def step(self, action):
        raw_pre = self._raw_state()  # pre-step state = first-contact approx.
        obs, base_reward, terminated, truncated, info = self.env.step(action)
        self.steps += 1
        raw = self._raw_state()

        # --- record first either-leg contact once (pre-step raw state) ---
        any_leg = bool(obs[6] > 0.5 or obs[7] > 0.5)
        if any_leg and not self._prev_any_leg and self.first_contact_pre is None:
            self.first_contact_pre = {
                "vx": raw_pre["vx"], "vy": raw_pre["vy"], "angle": raw_pre["angle"],
            }
        self._prev_any_leg = any_leg

        # --- potential shaping (terminal Phi = 0, truncation keeps Phi) ---
        current_phi = self._potential(obs)
        next_phi = 0.0 if terminated else current_phi
        shaping = self.gamma * next_phi - self.previous_potential
        self.previous_potential = 0.0 if terminated else current_phi

        # --- direct penalties (use post-step raw state) ---
        excess = max(0.0, -raw["vy"] - self.desired_downward_speed(raw["altitude"]))
        if raw["altitude"] < 2.0:
            descent_pen = -min(self.excess_descent_cap,
                                self.excess_descent_weight * excess)
        else:
            descent_pen = 0.0
        vx_pen = -self.low_altitude_vx_weight * abs(raw["vx"]) if raw["altitude"] < 2.0 else 0.0
        air_pen = -self.airtime_penalty if not (terminated or truncated) else 0.0

        # --- engine proxy ---
        engine_cost = 0.0
        if int(action) == 2:
            self.main_count += 1
            engine_cost = self.main_engine_cost
        elif int(action) in (1, 3):
            self.side_count += 1
            engine_cost = self.side_engine_cost

        # --- terminal precision terms ---
        terminal_bonus = self._terminal_bonus(obs, terminated, truncated, raw)

        self.components["shaping"] += float(shaping)
        self.components["excess_descent_penalty"] += float(descent_pen)
        self.components["low_altitude_vx_penalty"] += float(vx_pen)
        self.components["airtime_penalty"] += float(air_pen)
        self.components["engine_cost"] += float(-engine_cost)
        self.components["terminal_bonus"] += float(terminal_bonus)

        total = (
            float(base_reward) + float(shaping) + float(descent_pen)
            + float(vx_pen) + float(air_pen) - float(engine_cost)
            + float(terminal_bonus)
        )

        info = dict(info)
        info["base_reward"] = float(base_reward)
        info["aether_components"] = dict(self.components)
        info["main_engine_count"] = self.main_count
        info["side_engine_count"] = self.side_count
        if self.first_contact_pre is not None:
            info["first_contact_pre"] = dict(self.first_contact_pre)

        if terminated or truncated:
            # Reset potential tracker for next episode; reset() also does.
            self.previous_potential = 0.0

        return obs, float(total), terminated, truncated, info
