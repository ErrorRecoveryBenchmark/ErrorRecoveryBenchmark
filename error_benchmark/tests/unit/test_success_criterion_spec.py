#!/usr/bin/env python
"""L2 spec — EVALUATION.md §1 success criterion (S-A1 / L2-01, L2-11).

Locks the protocol rule of the paper's Table 2: by default a rollout succeeds as
soon as the environment's task-success predicate first holds
(SUCCESS_STREAK_FRAMES = 1). A stricter 10-consecutive-frame rule stays
available as an opt-in. Every rollout loop (error-scene RSR + clean-start
rollouts, Pi0.5 + BC-RNN, single + multi worker) routes its success decision
through ``ConsecutiveSuccessTracker``.

Pure-logic + source-scan tests: no robosuite / GPU / data required.
"""

import re
from pathlib import Path

import pytest

from error_benchmark.scripts.training.success_tracker import (
    STRICT_SUCCESS_STREAK_FRAMES,
    SUCCESS_CRITERION_NAME,
    SUCCESS_STREAK_CHOICES,
    SUCCESS_STREAK_FRAMES,
    ConsecutiveSuccessTracker,
    success_criterion_name,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
TRAINING = REPO_ROOT / "error_benchmark" / "scripts" / "training"

# Scripts that run rollouts and must share the success criterion.
ROLLOUT_SCRIPTS = [
    TRAINING / "eval_pi05_error_scenes.py",
    TRAINING / "eval_pi05_error_scenes_multi.py",
    TRAINING / "eval_clean_multi.py",
    TRAINING / "eval_bc_rnn_error_scenes.py",
]


def _src(path: Path) -> str:
    return path.read_text(encoding="utf-8")


# ─── Pure tracker logic ───────────────────────────────────────────────

def test_default_is_first_success_rule():
    assert SUCCESS_STREAK_FRAMES == 1
    assert ConsecutiveSuccessTracker().n == 1
    assert STRICT_SUCCESS_STREAK_FRAMES == 10
    assert SUCCESS_STREAK_CHOICES == (1, 10)


def test_default_first_true_frame_is_success():
    tracker = ConsecutiveSuccessTracker()
    assert tracker.update(False) is False
    assert tracker.update(True) is True


def test_strict_single_true_frame_is_not_success():
    tracker = ConsecutiveSuccessTracker(n=STRICT_SUCCESS_STREAK_FRAMES)
    assert tracker.update(True) is False
    assert tracker.streak == 1


def test_nine_then_one_more_true_is_success_on_tenth():
    tracker = ConsecutiveSuccessTracker(n=STRICT_SUCCESS_STREAK_FRAMES)
    for _ in range(9):
        assert tracker.update(True) is False
    assert tracker.update(True) is True
    assert tracker.succeeded is True


def test_a_false_frame_resets_the_streak():
    tracker = ConsecutiveSuccessTracker(n=STRICT_SUCCESS_STREAK_FRAMES)
    for _ in range(9):
        tracker.update(True)
    assert tracker.update(False) is False  # 9-true then 1-false => not success
    assert tracker.streak == 0
    # Must rebuild a full streak of 10 from scratch.
    for _ in range(9):
        assert tracker.update(True) is False
    assert tracker.update(True) is True


def test_reset_clears_streak_between_episodes():
    tracker = ConsecutiveSuccessTracker(n=STRICT_SUCCESS_STREAK_FRAMES)
    for _ in range(10):
        tracker.update(True)
    assert tracker.succeeded
    tracker.reset()
    assert tracker.streak == 0
    assert tracker.succeeded is False


def test_custom_threshold():
    tracker = ConsecutiveSuccessTracker(n=3)
    assert tracker.update(True) is False
    assert tracker.update(True) is False
    assert tracker.update(True) is True


def test_invalid_threshold_rejected():
    with pytest.raises(ValueError):
        ConsecutiveSuccessTracker(n=0)


# ─── Source wiring: every rollout loop uses the tracker ───────────────

@pytest.mark.parametrize("script", ROLLOUT_SCRIPTS, ids=lambda p: p.name)
def test_rollout_script_imports_tracker(script):
    assert "ConsecutiveSuccessTracker" in _src(script), (
        f"{script.name} must import/use ConsecutiveSuccessTracker"
    )


@pytest.mark.parametrize("script", ROLLOUT_SCRIPTS, ids=lambda p: p.name)
def test_no_first_frame_break_remains(script):
    """Success must go through the tracker, not a bare check.

    A bare ``if env_wrapper.check_success():`` (used to flip success and break)
    would bypass --success-streak-frames; the diagnostic assignment
    ``already_success = env_wrapper.check_success()`` is allowed.
    """
    src = _src(script)
    bare_if = re.findall(r"^\s*if\s+env_wrapper\.check_success\(\)\s*:", src, flags=re.M)
    assert not bare_if, (
        f"{script.name} still breaks on the first success frame: {bare_if}"
    )


@pytest.mark.parametrize("script", ROLLOUT_SCRIPTS, ids=lambda p: p.name)
def test_success_decision_goes_through_tracker(script):
    src = _src(script)
    assert "tracker.update(" in src, (
        f"{script.name} must decide success via tracker.update(...)"
    )


def test_bc_rnn_clean_uses_unified_loop_by_default():
    """BC-RNN clean rollouts must default to the same EnvWrapper+tracker loop as RSR,
    not robomimic.run_trained_agent (which uses a different success criterion)."""
    src = _src(TRAINING / "eval_bc_rnn_error_scenes.py")
    assert "def evaluate_clean_rollouts(" in src, (
        "BC-RNN must provide a unified evaluate_clean_rollouts() loop"
    )
    # The --clean_method default must be 'unified'. ``[^)]*?`` keeps the match
    # inside the add_argument(...) call so a default="..." literal in the help
    # text cannot fool it.
    m = re.search(r'--clean_method"[^)]*?\bdefault\s*=\s*"([a-z]+)"', src, flags=re.S)
    assert m is not None, "BC-RNN must expose a --clean_method argument with a default"
    assert m.group(1) == "unified", "BC-RNN clean must default to the unified loop"
    # ... and the robomimic path must be the opt-in branch, unified the fallback.
    assert 'if args.clean_method == "robomimic"' in src
    assert "evaluate_clean_rollouts(" in src


def test_all_tracker_instances_use_default_threshold():
    """Every ConsecutiveSuccessTracker(...) call site uses the protocol default
    (first success, n=1) unless configured.

    A configurable ``n=success_streak_frames`` is allowed ONLY when the script
    pins that parameter's default to SUCCESS_STREAK_FRAMES (the stricter
    10-frame rule must be opt-in, never the default)."""
    for script in ROLLOUT_SCRIPTS:
        src = _src(script)
        calls = re.findall(r"ConsecutiveSuccessTracker\(([^)]*)\)", src)
        assert calls, f"{script.name} constructs no ConsecutiveSuccessTracker"
        for raw in calls:
            arg = raw.strip()
            if arg in ("", "n=SUCCESS_STREAK_FRAMES"):
                continue
            assert arg == "n=success_streak_frames", (
                f"{script.name}: tracker built with non-default threshold '{arg}'"
            )
            assert re.search(r"default\s*=\s*SUCCESS_STREAK_FRAMES", src), (
                f"{script.name}: configurable streak must default to "
                "SUCCESS_STREAK_FRAMES"
            )


def test_results_stamp_success_criterion():
    """Result JSONs must SERIALIZE the criterion name for provenance (S-E6),
    either the default SUCCESS_CRITERION_NAME or success_criterion_name(n) for
    a configurable streak."""
    assert SUCCESS_CRITERION_NAME == "first_success"
    assert success_criterion_name(1) == "first_success"
    assert success_criterion_name(10) == "10_consecutive_frames"
    for script in ROLLOUT_SCRIPTS:
        src = _src(script)
        m = re.search(
            r'"success_criterion"\s*:\s*(\(?[^,}]*(?:\n[^,}]*)*)', src
        )
        assert m is not None, (
            f'{script.name} must write a "success_criterion" key into its '
            "results dict"
        )
        value_expr = m.group(1)
        assert (
            "SUCCESS_CRITERION_NAME" in value_expr
            or "success_criterion_name(" in value_expr
        ), (
            f'{script.name}: the "success_criterion" stamp must use '
            "SUCCESS_CRITERION_NAME or success_criterion_name(...) "
            "(found: %r)" % value_expr[:120]
        )
