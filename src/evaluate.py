"""AETHER evaluator v4 — physical outcome + precision landing measurement.

Replaces evaluator v3. Key differences from v3:

* Environment outcome (crash / out-of-bounds / timeout / settled / unknown)
  is classified separately from task success (precision landing).
* Crash and out-of-bounds take priority over "settled" when several
  conditions happen on the same step.
* First contact of *either* leg is recorded once (pre-step velocity/angle
  is used as an approximation of the pre-impact state at 50 Hz), plus the
  first simultaneous two-leg contact, bounce count and final state.
* Pad position is measured from the actual leg body positions
  (``env.unwrapped.legs``) when available, with body-centre fallback.
* Engine use is recorded as raw action counts plus a declared weighted
  proxy (0.30 per main-engine step + 0.03 per side-engine step, matching
  the magnitudes of the original LunarLander reward fuel penalties).
  There is no real fuel tank in this simulator.
* Output files are never overwritten silently. A JSON metadata sidecar
  records model hash, library versions, thresholds and the seed set.

Termination semantics were verified against the installed
``LunarLander.step`` source (Gymnasium 1.2.2 in the sandbox used to test
this file; the same logic is expected in 1.4.0 — run
``python -m src.check_env`` / inspect source on your machine to confirm):

    if game_over or abs(obs[0]) >= 1.0: terminated, reward = -100
    if not lander.awake:                terminated, reward = +100

``game_over`` is set by the contact listener when the lander *body*
(not a leg) touches terrain. Sleeping (``awake == False``) is how a
successful env termination normally ends. The time limit (1000 steps)
comes from the TimeLimit wrapper and sets ``truncated``.

Thresholds below are provisional engineering values in raw simulation
units (seconds, radians), NOT calibrated safety limits. Do not tune
them merely to improve reported rates.
"""

import argparse
import csv
import hashlib
import json
import math
import platform
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

EVALUATOR_VERSION = "4.0.0"

# Provisional thresholds (raw simulation units).
DEFAULT_MAX_HORIZONTAL_SPEED = 0.30  # sim units / second
DEFAULT_MAX_VERTICAL_SPEED = 0.30    # sim units / second
DEFAULT_MAX_ANGLE = 0.20             # radians (~11.46 degrees)

FPS = 50  # LunarLander simulation steps per second (0.02 s per step)

# Declared engine-proxy weights (see module docstring).
MAIN_ENGINE_WEIGHT = 0.30
SIDE_ENGINE_WEIGHT = 0.03

ACTION_NAMES = {
    0: "idle",
    1: "left_engine",   # side engine, direction = action - 2 (source comment)
    2: "main_engine",
    3: "right_engine",  # side engine
}


# --------------------------------------------------------------------------
# Pure helpers (unit-testable without Gymnasium/Box2D)
# --------------------------------------------------------------------------

def classify_episode(
    *,
    game_over,
    terminated,
    truncated,
    final_obs_x_norm,
    awake,
    left_contact,
    right_contact,
    both_legs_on_pad,
    touchdown_ok,
    final_abs_angle,
    max_angle=DEFAULT_MAX_ANGLE,
):
    """Classify one finished episode.

    Priority when conditions coincide on the final step:
    crash > out-of-bounds > timeout > settled > unknown.
    Returns dict with env_outcome, status, precision_success.
    """
    both_legs = bool(left_contact and right_contact)
    any_leg = bool(left_contact or right_contact)
    out_of_bounds = abs(float(final_obs_x_norm)) >= 1.0

    if game_over:
        return {"env_outcome": "CRASH", "status": "CRASH",
                "precision_success": False}
    if out_of_bounds:
        return {"env_outcome": "OUT_OF_BOUNDS", "status": "OUT_OF_BOUNDS",
                "precision_success": False}
    if truncated:
        return {"env_outcome": "TIMEOUT", "status": "TIMEOUT",
                "precision_success": False}
    if terminated and not awake:
        if not both_legs:
            status = "SETTLED_ONE_LEG" if any_leg else "SETTLED_NO_LEG_CONTACT"
            return {"env_outcome": "SETTLED", "status": status,
                    "precision_success": False}
        if not both_legs_on_pad:
            return {"env_outcome": "SETTLED", "status": "SETTLED_OFF_PAD",
                    "precision_success": False}
        if touchdown_ok is not True:
            return {"env_outcome": "SETTLED",
                    "status": "SETTLED_HARD_TOUCHDOWN",
                    "precision_success": False}
        if abs(float(final_abs_angle)) > max_angle:
            return {"env_outcome": "SETTLED", "status": "SETTLED_TILTED",
                    "precision_success": False}
        return {"env_outcome": "SETTLED", "status": "PRECISION_SUCCESS",
                "precision_success": True}
    if terminated:
        return {"env_outcome": "UNKNOWN", "status": "UNKNOWN_TERMINATED_AWAKE",
                "precision_success": False}
    return {"env_outcome": "INCOMPLETE", "status": "INCOMPLETE",
            "precision_success": False}


def touchdown_quality(first_contact_pre, max_h_speed, max_v_speed, max_angle):
    """Return GENTLE / HARD / NO_CONTACT from first-contact pre-step state.

    ``first_contact_pre`` is None or a dict with vx, vy, angle keys
    (signed raw values). Speeds are compared by absolute value.
    """
    if first_contact_pre is None:
        return "NO_CONTACT"
    ok = (
        abs(float(first_contact_pre["vx"])) <= max_h_speed
        and abs(float(first_contact_pre["vy"])) <= max_v_speed
        and abs(float(first_contact_pre["angle"])) <= max_angle
    )
    return "GENTLE" if ok else "HARD"


def weighted_engine_proxy(main_count, side_count):
    """Declared proxy only — not measured fuel. See module docstring."""
    return MAIN_ENGINE_WEIGHT * int(main_count) + SIDE_ENGINE_WEIGHT * int(side_count)


def tally_actions(actions):
    """Count actions; idle+left+main+right must equal len(actions)."""
    counts = Counter(int(a) for a in actions)
    return {
        "idle_count": counts.get(0, 0),
        "left_engine_count": counts.get(1, 0),
        "main_engine_count": counts.get(2, 0),
        "right_engine_count": counts.get(3, 0),
    }


def wilson_interval(successes, total, z=1.96):
    """Wilson score 95% interval for a binomial proportion."""
    if total <= 0:
        return (0.0, 0.0)
    p = successes / total
    denom = 1.0 + z * z / total
    centre = (p + z * z / (2 * total)) / denom
    margin = (z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total))) / denom
    return (max(0.0, centre - margin), min(1.0, centre + margin))


def make_unique_output(path, overwrite=False):
    """Return path unchanged if free/overwrite, else a timestamped variant."""
    path = Path(path)
    if overwrite or not path.exists():
        return path
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    candidate = path.with_name(f"{path.stem}_{stamp}{path.suffix}")
    return candidate


def sha256_of_model(model_arg):
    """SHA256 of the model .zip file (adds .zip when needed)."""
    p = Path(model_arg)
    if not p.exists() and p.suffix == "":
        p = p.with_suffix(".zip")
    if not p.exists():
        return None
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def safe_stem(model_arg):
    stem = Path(model_arg).stem or "model"
    return "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in stem)


# --------------------------------------------------------------------------
# Evaluation run (imports Gymnasium/SB3 lazily so unit tests stay light)
# --------------------------------------------------------------------------

def run_evaluation(args):
    import gymnasium as gym
    import numpy as np
    from stable_baselines3 import PPO

    from src.config import ENV_ID, MODEL_DIR, RESULTS_DIR

    if args.episodes <= 0:
        parser_error = "ERROR: --episodes must be a positive integer."
        print(parser_error, file=sys.stderr)
        raise SystemExit(2)

    model_path = Path(args.model)
    if not model_path.exists() and model_path.suffix == "":
        # SB3 accepts paths without the .zip extension.
        if model_path.with_suffix(".zip").exists():
            model_path = model_path.with_suffix(".zip")

    print(f"Loading model: {model_path}")
    model = PPO.load(str(model_path))
    render_mode = "human" if args.render else None
    env = gym.make(ENV_ID, render_mode=render_mode)
    base = env.unwrapped

    if args.output:
        output = make_unique_output(Path(args.output), overwrite=args.overwrite)
    else:
        default_name = (
            f"eval_{safe_stem(model_path)}_{args.seed_start}_{args.episodes}eps.csv"
        )
        output = make_unique_output(RESULTS_DIR / default_name,
                                      overwrite=args.overwrite)
    output.parent.mkdir(parents=True, exist_ok=True)
    trajectory_path = None
    trajectory_rows = []
    if args.trajectory:
        trajectory_path = output.with_name(output.stem + ".trajectory.csv")

    results = []
    try:
        for episode in range(args.episodes):
            seed = args.seed_start + episode
            obs, info = env.reset(seed=seed)

            helipad_x1 = float(getattr(base, "helipad_x1", 8.0))
            helipad_x2 = float(getattr(base, "helipad_x2", 12.0))
            pad_center = (helipad_x1 + helipad_x2) / 2.0
            legs = getattr(base, "legs", None)
            leg_telemetry = legs is not None and len(legs) == 2

            total_reward = 0.0
            actions = []
            terminated = truncated = False
            steps = 0

            first_contact = None       # pre/post state at first either-leg contact
            first_both = None          # pre-step state at first two-leg contact
            prev_any = False
            prev_both = False
            contact_episodes = 0       # rising edges of any-leg contact

            while not (terminated or truncated):
                lander = base.lander
                pre = {
                    "vx": float(lander.linearVelocity.x),
                    "vy": float(lander.linearVelocity.y),
                    "angle": float(lander.angle),
                    "angular_velocity": float(lander.angularVelocity),
                    "x": float(lander.position.x),
                    "y": float(lander.position.y),
                }

                action, _ = model.predict(obs, deterministic=True)
                action = int(action)
                actions.append(action)

                obs, reward, terminated, truncated, info = env.step(action)
                total_reward += float(reward)
                steps += 1

                if args.trajectory:
                    trajectory_rows.append({
                        "episode": episode + 1, "seed": seed, "step": steps,
                        "x": round(pre["x"], 4), "y": round(pre["y"], 4),
                        "vx": round(pre["vx"], 4), "vy": round(pre["vy"], 4),
                        "angle": round(pre["angle"], 4), "action": action,
                        "left_contact": bool(obs[6] > 0.5),
                        "right_contact": bool(obs[7] > 0.5),
                    })

                left_now = bool(obs[6] > 0.5)
                right_now = bool(obs[7] > 0.5)
                any_now = left_now or right_now
                both_now = left_now and right_now

                if any_now and not prev_any:
                    contact_episodes += 1
                    if first_contact is None:
                        first_contact = {
                            "step": steps,
                            "pre": dict(pre),
                            "post": {
                                "vx": float(base.lander.linearVelocity.x),
                                "vy": float(base.lander.linearVelocity.y),
                                "angle": float(base.lander.angle),
                                "angular_velocity": float(base.lander.angularVelocity),
                                "x": float(base.lander.position.x),
                                "y": float(base.lander.position.y),
                            },
                        }
                if both_now and not prev_both and first_both is None:
                    first_both = {"step": steps, "pre": dict(pre)}

                prev_any = any_now
                prev_both = both_now

                if steps > 10000:  # safety net; env truncates at 1000
                    break

            lander = base.lander
            final_x = float(lander.position.x)
            final_y = float(lander.position.y)
            final_vx = float(lander.linearVelocity.x)
            final_vy = float(lander.linearVelocity.y)
            final_angle = float(lander.angle)
            final_angvel = float(lander.angularVelocity)
            awake_final = bool(lander.awake)
            game_over = bool(getattr(base, "game_over", False))

            left_final = bool(obs[6] > 0.5)
            right_final = bool(obs[7] > 0.5)

            if leg_telemetry:
                leg0_x = float(legs[0].position.x)
                leg1_x = float(legs[1].position.x)
                on_pad_leg0 = helipad_x1 <= leg0_x <= helipad_x2
                on_pad_leg1 = helipad_x1 <= leg1_x <= helipad_x2
                both_legs_on_pad = bool(on_pad_leg0 and on_pad_leg1)
                any_leg_on_pad = bool(on_pad_leg0 or on_pad_leg1)
            else:
                # Fallback proxy: body centre only. Flagged in the CSV.
                leg0_x = leg1_x = None
                on_pad_leg0 = on_pad_leg1 = None
                both_legs_on_pad = bool(helipad_x1 <= final_x <= helipad_x2)
                any_leg_on_pad = both_legs_on_pad

            on_pad_body = bool(helipad_x1 <= final_x <= helipad_x2)
            first_pre = first_contact["pre"] if first_contact else None
            quality = touchdown_quality(
                first_pre,
                args.max_horizontal_speed,
                args.max_vertical_speed,
                args.max_angle,
            )
            verdict = classify_episode(
                game_over=game_over,
                terminated=bool(terminated),
                truncated=bool(truncated),
                final_obs_x_norm=float(obs[0]),
                awake=awake_final,
                left_contact=left_final,
                right_contact=right_final,
                both_legs_on_pad=both_legs_on_pad,
                touchdown_ok=(quality == "GENTLE"),
                final_abs_angle=abs(final_angle),
                max_angle=args.max_angle,
            )

            counts = tally_actions(actions)
            main_count = counts["main_engine_count"]
            side_count = counts["left_engine_count"] + counts["right_engine_count"]
            engine_steps = main_count + side_count

            def r4(value):
                return round(float(value), 4) if value is not None else None

            row = {
                "episode": episode + 1,
                "seed": seed,
                "reward": round(total_reward, 3),
                "steps": steps,
                "duration_sec": round(steps / FPS, 2),
                "terminated": bool(terminated),
                "truncated": bool(truncated),
                "env_outcome": verdict["env_outcome"],
                "status": verdict["status"],
                "precision_success": bool(verdict["precision_success"]),
                "settled": verdict["env_outcome"] == "SETTLED",
                "crashed": game_over,
                "out_of_bounds": abs(float(obs[0])) >= 1.0,
                "left_leg_contact": left_final,
                "right_leg_contact": right_final,
                "both_legs_contact": bool(left_final and right_final),
                "leg_contact_count_final": int(left_final) + int(right_final),
                "first_contact_step": first_contact["step"] if first_contact else None,
                "first_contact_vx_pre": r4(first_pre["vx"]) if first_pre else None,
                "first_contact_vy_pre": r4(first_pre["vy"]) if first_pre else None,
                "first_contact_speed_h_pre": r4(abs(first_pre["vx"])) if first_pre else None,
                "first_contact_speed_v_abs_pre": r4(abs(first_pre["vy"])) if first_pre else None,
                "first_contact_angle_pre": r4(first_pre["angle"]) if first_pre else None,
                "first_contact_angular_velocity_pre": r4(first_pre["angular_velocity"]) if first_pre else None,
                "first_contact_x_pre": r4(first_pre["x"]) if first_pre else None,
                "first_contact_y_pre": r4(first_pre["y"]) if first_pre else None,
                "first_contact_vx_post": r4(first_contact["post"]["vx"]) if first_contact else None,
                "first_contact_vy_post": r4(first_contact["post"]["vy"]) if first_contact else None,
                "first_contact_angle_post": r4(first_contact["post"]["angle"]) if first_contact else None,
                "first_both_contact_step": first_both["step"] if first_both else None,
                "first_both_vx_pre": r4(first_both["pre"]["vx"]) if first_both else None,
                "first_both_vy_pre": r4(first_both["pre"]["vy"]) if first_both else None,
                "first_both_angle_pre": r4(first_both["pre"]["angle"]) if first_both else None,
                "touchdown_quality": quality,
                "contact_episodes": contact_episodes,
                "bounce_count": max(0, contact_episodes - 1) if first_contact else 0,
                "final_x": r4(final_x),
                "final_y": r4(final_y),
                "pad_center_error": r4(final_x - pad_center),
                "abs_pad_error": r4(abs(final_x - pad_center)),
                "on_pad_body_center": on_pad_body,
                "leg0_x": r4(leg0_x),
                "leg1_x": r4(leg1_x),
                "on_pad_leg0": on_pad_leg0,
                "on_pad_leg1": on_pad_leg1,
                "on_pad_any_leg": any_leg_on_pad,
                "on_pad_both_legs": both_legs_on_pad,
                "leg_telemetry_available": bool(leg_telemetry),
                "final_vx": r4(final_vx),
                "final_vy": r4(final_vy),
                "final_angle": r4(final_angle),
                "final_abs_angle": r4(abs(final_angle)),
                "final_angular_velocity": r4(final_angvel),
                "lander_awake_final": awake_final,
                "idle_count": counts["idle_count"],
                "left_engine_count": counts["left_engine_count"],
                "right_engine_count": counts["right_engine_count"],
                "main_engine_count": main_count,
                "side_engine_count": side_count,
                "engine_steps": engine_steps,
                "engine_duty_cycle": round(engine_steps / steps, 4) if steps else 0.0,
                "weighted_engine_proxy": round(weighted_engine_proxy(main_count, side_count), 3),
            }
            assert (row["idle_count"] + row["left_engine_count"]
                    + row["right_engine_count"] + row["main_engine_count"] == steps), \
                "action counts must sum to steps"
            results.append(row)
            print(f"Episode {episode + 1:03d} | {row['status']:24s} | "
                  f"Reward: {total_reward:8.2f} | Steps: {steps} | "
                  f"Touchdown: {quality}")
    finally:
        env.close()

    if not results:
        print("ERROR: no episodes ran; nothing written.", file=sys.stderr)
        raise SystemExit(2)

    with output.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)

    if trajectory_path is not None and trajectory_rows:
        with trajectory_path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(trajectory_rows[0].keys()))
            writer.writeheader()
            writer.writerows(trajectory_rows)

    # ---- summary -------------------------------------------------------
    rewards = np.array([r["reward"] for r in results], dtype=float)
    successes = [r for r in results if r["precision_success"]]
    n = len(results)
    k = len(successes)
    lo, hi = wilson_interval(k, n)

    def mean_of(rows, key):
        return float(np.mean([r[key] for r in rows])) if rows else float("nan")

    print(f"\n========== AETHER EVALUATION v{EVALUATOR_VERSION} ==========")
    print(f"Model: {model_path}")
    print(f"Episodes: {n}  (seeds {args.seed_start}..{args.seed_start + n - 1})")
    from collections import Counter as _Counter
    for outcome, count in sorted(_Counter(r["env_outcome"] for r in results).items()):
        print(f"  outcome {outcome}: {count}")
    for status, count in sorted(_Counter(r["status"] for r in results).items()):
        print(f"  status  {status}: {count}")
    print(f"Precision successes: {k}/{n} = {k / n * 100:.1f}% "
          f"(Wilson 95% CI: {lo * 100:.1f}%..{hi * 100:.1f}%)")
    print(f"Mean reward: {np.mean(rewards):.2f} | median: {np.median(rewards):.2f} "
          f"| std: {np.std(rewards):.2f}")
    print(f"Mean duration: {mean_of(results, 'duration_sec'):.1f}s overall | "
          f"{mean_of(successes, 'duration_sec'):.1f}s among successes")
    print(f"Mean engine proxy: {mean_of(results, 'weighted_engine_proxy'):.1f} overall | "
          f"{mean_of(successes, 'weighted_engine_proxy'):.1f} among successes "
          f"(proxy only, not fuel)")
    print(f"Results saved to: {output}")
    if trajectory_path is not None:
        print(f"Trajectory saved to: {trajectory_path}")

    # ---- metadata sidecar ---------------------------------------------
    import gymnasium as gym
    import stable_baselines3 as sb3

    metadata = {
        "evaluator_version": EVALUATOR_VERSION,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "model_path": str(model_path),
        "model_sha256": sha256_of_model(model_path),
        "episodes": n,
        "seed_start": args.seed_start,
        "seed_end": args.seed_start + n - 1,
        "env_id": ENV_ID,
        "thresholds": {
            "max_horizontal_speed_sim_units_per_sec": args.max_horizontal_speed,
            "max_vertical_speed_sim_units_per_sec": args.max_vertical_speed,
            "max_angle_rad": args.max_angle,
            "note": "Provisional engineering thresholds; not calibrated safety limits.",
        },
        "engine_proxy_weights": {
            "main_engine_per_step": MAIN_ENGINE_WEIGHT,
            "side_engine_per_step": SIDE_ENGINE_WEIGHT,
            "note": "Declared proxy matching LunarLander reward penalty magnitudes. No fuel tank exists in this simulator.",
        },
        "versions": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "gymnasium": gym.__version__,
            "stable_baselines3": sb3.__version__,
            "numpy": np.__version__,
        },
        "summary": {
            "precision_successes": k,
            "precision_rate": round(k / n, 4) if n else 0.0,
            "wilson_95_ci": [round(lo, 4), round(hi, 4)],
            "mean_reward": round(float(np.mean(rewards)), 3),
            "median_reward": round(float(np.median(rewards)), 3),
            "reward_std": round(float(np.std(rewards)), 3),
        },
        "notes": [
            "First-contact speeds use the pre-step raw velocity of the step in which leg contact first appeared (50 Hz approximation, not exact impact velocity).",
            "Pad success requires BOTH leg body x-positions inside [helipad_x1, helipad_x2] when leg telemetry is available; otherwise body-centre fallback (see leg_telemetry_available column).",
            "Crash (game_over) and out-of-bounds take priority over settled when conditions coincide.",
        ],
    }
    metadata_path = output.with_name(output.stem + ".metadata.json")
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Metadata saved to: {metadata_path}")
    return output


def build_parser():
    parser = argparse.ArgumentParser(
        description="Evaluate an AETHER PPO model with physical outcome "
                    "and precision-landing metrics (evaluator v4).")
    parser.add_argument("--model", default="models/best/best_model",
                        help="Path to SB3 model (with or without .zip).")
    parser.add_argument("--episodes", type=int, default=50,
                        help="Number of episodes (must be positive). Default 50.")
    parser.add_argument("--seed-start", type=int, default=10000,
                        help="First reset seed. Episodes use seed-start, seed-start+1, ...")
    parser.add_argument("--output", default=None,
                        help="CSV output path. Default: results/eval_<model>_<seed-start>_<n>eps.csv")
    parser.add_argument("--overwrite", action="store_true",
                        help="Allow overwriting an existing output file. "
                             "Without this flag a timestamped filename is used instead.")
    parser.add_argument("--render", action="store_true",
                        help="Show the simulation window (slow, for visual checks).")
    parser.add_argument("--trajectory", action="store_true",
                        help="Also save a per-step trajectory CSV next to the results.")
    parser.add_argument("--max-horizontal-speed", type=float,
                        default=DEFAULT_MAX_HORIZONTAL_SPEED)
    parser.add_argument("--max-vertical-speed", type=float,
                        default=DEFAULT_MAX_VERTICAL_SPEED)
    parser.add_argument("--max-angle", type=float, default=DEFAULT_MAX_ANGLE,
                        help="Max touchdown/final angle in radians.")
    return parser


def main():
    args = build_parser().parse_args()
    if args.episodes <= 0:
        print("ERROR: --episodes must be a positive integer.", file=sys.stderr)
        raise SystemExit(2)
    run_evaluation(args)


if __name__ == "__main__":
    main()
