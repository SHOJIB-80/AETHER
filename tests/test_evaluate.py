"""Unit tests for evaluator v4 classification logic.

Run from project root (no Gymnasium/Box2D needed for these):
    python -m pytest tests/test_evaluate.py -v
or without pytest:
    python -m tests.test_evaluate
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.evaluate import (
    classify_episode,
    make_unique_output,
    tally_actions,
    touchdown_quality,
    weighted_engine_proxy,
    wilson_interval,
)


def base_kwargs(**over):
    kw = dict(
        game_over=False,
        terminated=True,
        truncated=False,
        final_obs_x_norm=0.0,
        awake=False,
        left_contact=True,
        right_contact=True,
        both_legs_on_pad=True,
        touchdown_ok=True,
        final_abs_angle=0.05,
    )
    kw.update(over)
    return kw


def test_precision_success():
    v = classify_episode(**base_kwargs())
    assert v["env_outcome"] == "SETTLED"
    assert v["status"] == "PRECISION_SUCCESS"
    assert v["precision_success"] is True


def test_crash_with_both_legs_contact_is_crash():
    # Body touched terrain even though legs are in contact.
    v = classify_episode(**base_kwargs(game_over=True, awake=True))
    assert v["status"] == "CRASH"
    assert v["precision_success"] is False


def test_crash_priority_over_settled_same_step():
    v = classify_episode(**base_kwargs(game_over=True, awake=False))
    assert v["status"] == "CRASH"


def test_out_of_bounds_awake_is_not_success():
    v = classify_episode(**base_kwargs(
        final_obs_x_norm=1.02, awake=True,
        left_contact=False, right_contact=False,
        both_legs_on_pad=False, touchdown_ok=False))
    assert v["status"] == "OUT_OF_BOUNDS"
    assert v["precision_success"] is False


def test_out_of_bounds_priority_over_timeout():
    v = classify_episode(**base_kwargs(
        final_obs_x_norm=-1.3, truncated=True, awake=True,
        left_contact=False, right_contact=False, both_legs_on_pad=False))
    assert v["status"] == "OUT_OF_BOUNDS"


def test_one_leg_settled_is_not_precision():
    v = classify_episode(**base_kwargs(right_contact=False))
    assert v["status"] == "SETTLED_ONE_LEG"
    assert v["precision_success"] is False


def test_no_leg_settled_is_not_precision():
    v = classify_episode(**base_kwargs(left_contact=False, right_contact=False))
    assert v["status"] == "SETTLED_NO_LEG_CONTACT"


def test_settled_off_pad_is_not_precision():
    v = classify_episode(**base_kwargs(both_legs_on_pad=False))
    assert v["status"] == "SETTLED_OFF_PAD"


def test_settled_hard_touchdown_is_not_precision():
    v = classify_episode(**base_kwargs(touchdown_ok=False))
    assert v["status"] == "SETTLED_HARD_TOUCHDOWN"


def test_settled_tilted_is_not_precision():
    v = classify_episode(**base_kwargs(final_abs_angle=0.9))
    assert v["status"] == "SETTLED_TILTED"


def test_timeout():
    v = classify_episode(**base_kwargs(truncated=True, terminated=False, awake=True))
    assert v["status"] == "TIMEOUT"


def test_terminated_awake_unknown():
    v = classify_episode(**base_kwargs(awake=True))
    assert v["status"] == "UNKNOWN_TERMINATED_AWAKE"


def test_touchdown_quality():
    assert touchdown_quality(None, 0.3, 0.3, 0.2) == "NO_CONTACT"
    assert touchdown_quality({"vx": 0.1, "vy": -0.2, "angle": 0.05}, 0.3, 0.3, 0.2) == "GENTLE"
    assert touchdown_quality({"vx": 0.1, "vy": -0.9, "angle": 0.05}, 0.3, 0.3, 0.2) == "HARD"
    assert touchdown_quality({"vx": -0.5, "vy": -0.1, "angle": 0.05}, 0.3, 0.3, 0.2) == "HARD"


def test_action_tally_sums_to_steps():
    actions = [0, 0, 2, 1, 3, 2, 2]
    c = tally_actions(actions)
    assert c["idle_count"] == 2
    assert c["main_engine_count"] == 3
    assert c["left_engine_count"] == 1
    assert c["right_engine_count"] == 1
    assert sum(c.values()) == len(actions)


def test_engine_proxy_weights():
    assert weighted_engine_proxy(10, 5) == 10 * 0.30 + 5 * 0.03


def test_wilson_interval_bounds():
    lo, hi = wilson_interval(7, 50)
    assert 0.0 < lo < 0.14 < hi < 1.0
    assert wilson_interval(0, 0) == (0.0, 0.0)


def test_unique_output_never_overwrites_silently(tmp_path=None):
    import tempfile
    root = Path(tmp_path) if tmp_path else Path(tempfile.mkdtemp())
    p = root / "eval.csv"
    assert make_unique_output(p) == p
    p.write_text("x", encoding="utf-8")
    q = make_unique_output(p)
    assert q != p and q.exists() is False
    assert make_unique_output(p, overwrite=True) == p


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
        print(f"PASS {t.__name__}")
    print(f"\n{len(tests)} tests passed.")
