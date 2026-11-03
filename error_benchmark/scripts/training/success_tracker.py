#!/usr/bin/env python
"""Success tracking for RecoverBench evaluation.

EVALUATION.md §1 (the paper's Table 2 protocol) uses the *first-success* rule:
a rollout succeeds as soon as the environment's task-success predicate
(``_check_success()``) first holds. That is ``n = 1`` here and is the default.

A stricter rule, success only after ``n = 10`` consecutive success frames, is
kept as an opt-in option (``--success-streak-frames 10`` on the evaluators).
Results scored with it are not comparable to Table 2 of the paper.

This module centralizes the rule so every rollout loop (error-scene RSR and
clean-start rollouts, Pi0.5 and BC-RNN, single- and multi-worker) applies one
identical criterion.

It is deliberately dependency-free (standard library only) so it imports
without robosuite / openpi and stays unit-testable in any environment.
"""

from __future__ import annotations

# Default: first-success rule of the paper (Table 2, EVALUATION.md §1).
SUCCESS_STREAK_FRAMES = 1

# Stricter, opt-in rule: 10 consecutive success frames.
STRICT_SUCCESS_STREAK_FRAMES = 10

# Values accepted by the evaluators' --success-streak-frames option.
SUCCESS_STREAK_CHOICES = (SUCCESS_STREAK_FRAMES, STRICT_SUCCESS_STREAK_FRAMES)

# Provenance string stamped into result JSONs for the default rule, so a run is
# self-describing.
SUCCESS_CRITERION_NAME = "first_success"


def success_criterion_name(n: int = SUCCESS_STREAK_FRAMES) -> str:
    """Name of the success rule for a streak length ``n`` (stamped into results)."""
    n = int(n)
    return SUCCESS_CRITERION_NAME if n == 1 else f"{n}_consecutive_frames"


class ConsecutiveSuccessTracker:
    """Declare success after ``n`` consecutive instantaneous-success frames.

    With the default ``n = 1`` this is the first-success rule.

    Usage (one tracker per episode/scene)::

        tracker = ConsecutiveSuccessTracker()
        for step in range(max_steps):
            obs, *_ = env_wrapper.step(action)
            if tracker.update(bool(env_wrapper.check_success())):
                success = True
                break

    With ``n > 1`` a single ``True`` frame is not a success; the streak resets
    to zero on any ``False`` frame.
    """

    def __init__(self, n: int = SUCCESS_STREAK_FRAMES):
        if n < 1:
            raise ValueError(f"n must be >= 1, got {n}")
        self.n = int(n)
        self._streak = 0

    def reset(self) -> None:
        """Clear the streak; call at the start of every episode/scene."""
        self._streak = 0

    def update(self, success_now: bool) -> bool:
        """Feed one frame's instantaneous success.

        Returns ``True`` once ``n`` consecutive successes have been observed.
        """
        if success_now:
            self._streak += 1
        else:
            self._streak = 0
        return self.succeeded

    @property
    def streak(self) -> int:
        """Current run of consecutive successes."""
        return self._streak

    @property
    def succeeded(self) -> bool:
        """Whether the consecutive-frame threshold has been reached."""
        return self._streak >= self.n
