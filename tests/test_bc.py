"""Unit tests for openabm.agents.bc — Behavioural Cloning.

Acceptance criteria (A8 block):
    A8.1  imports work
    A8.2  cloned student KL(teacher ‖ student) < 0.1 on all 8 archetypes
    A8.3  untrained student (before BC) KL > 0.1 — sanity that BC does work
    A8.4  amount-head MAE(α, β) < 0.5 after training
    A8.5  `PolicyConfig.bc_from_v1` still exposed (flag present, not broken)
    A8.6  ≥5 unit tests (this file has 7)
    A8.7  Training runs in < 60 s per archetype on CPU, K=512, n_epochs=50.
"""

from __future__ import annotations

import time

import pytest
import torch

from openabm.agents import AgentArchetype, build, list_archetypes
from openabm.agents.bc import (
    action_kl,
    amount_param_mae,
    clone_from_teacher,
    generate_training_states,
)
from openabm.agents.policy import PolicyConfig


@pytest.fixture(scope="module")
def eval_states():
    """Held-out states for KL eval — distinct from training states (seed=0)."""
    return generate_training_states(n=128, seed=999)


# ---------------------------------------------------------------------------
# State generator — deterministic, covers input range
# ---------------------------------------------------------------------------


class TestStateGenerator:
    def test_deterministic_same_seed(self) -> None:
        a = generate_training_states(50, seed=42)
        b = generate_training_states(50, seed=42)
        assert len(a) == len(b) == 50
        for sa, sb in zip(a, b, strict=False):
            assert sa.balance_log == sb.balance_log
            assert sa.neighbour_embedding == sb.neighbour_embedding
            assert sa.ofac_status == sb.ofac_status

    def test_different_seed_differs(self) -> None:
        a = generate_training_states(10, seed=0)
        b = generate_training_states(10, seed=1)
        assert any(sa.balance_log != sb.balance_log for sa, sb in zip(a, b, strict=False))


# ---------------------------------------------------------------------------
# Core A8.2 + A8.3 — BC actually works across all 8 archetypes
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("archetype_name", list_archetypes())
def test_bc_closes_kl_gap_per_archetype(archetype_name: str, eval_states) -> None:
    """A8.2 + A8.3 in one shot.

    For each of the 8 registered archetypes:
      - Instantiate teacher (v1 hand-crafted).
      - Check untrained student KL > 0.1 (BC has a real task).
      - Run BC.
      - Check trained student KL < 0.1 (PASS criterion).
    """
    teacher = build(archetype_name)

    # Untrained student mirrors the randomisation inside clone_from_teacher
    # so the before/after comparison is apples-to-apples.
    cls = type(teacher)
    untrained = cls(PolicyConfig(seed=1))
    bias_rng = torch.Generator().manual_seed(101)
    with torch.no_grad():
        untrained.action_head.bias.copy_(
            torch.randn(
                untrained.action_head.bias.shape,
                generator=bias_rng,
                dtype=untrained.config.dtype,
            )
            * 1.5
        )

    before = action_kl(teacher, untrained, eval_states)
    assert before > 0.1, (
        f"Untrained student on {archetype_name}: KL={before:.4f} ≤ 0.1. "
        "BC has no gap to close — test is trivial."
    )

    student = clone_from_teacher(teacher, n_samples=512, n_epochs=50, seed=0)
    after = action_kl(teacher, student, eval_states)
    assert after < 0.1, f"{archetype_name}: trained student KL={after:.4f} >= 0.1 threshold."


# ---------------------------------------------------------------------------
# A8.4 — amount-head concentration MAE
# ---------------------------------------------------------------------------


def test_amount_mae_under_threshold(eval_states) -> None:
    teacher = build("mixer_launderer")
    student = clone_from_teacher(teacher, n_samples=512, n_epochs=50, seed=0)
    mae = amount_param_mae(teacher, student, eval_states)
    assert mae < 0.5, f"MAE(α, β) = {mae:.4f} exceeds 0.5"


# ---------------------------------------------------------------------------
# A8.5 — bc_from_v1 flag is still exposed in PolicyConfig
# ---------------------------------------------------------------------------


def test_policy_config_bc_flag_present() -> None:
    cfg = PolicyConfig()
    assert hasattr(cfg, "bc_from_v1")
    assert cfg.bc_from_v1 is False
    cfg2 = PolicyConfig(bc_from_v1=True)
    assert cfg2.bc_from_v1 is True


# ---------------------------------------------------------------------------
# A8.7 — timing budget per archetype
# ---------------------------------------------------------------------------


def test_clone_under_60_seconds_per_archetype() -> None:
    teacher = build("cex_offramp_seeker")
    t0 = time.perf_counter()
    _ = clone_from_teacher(teacher, n_samples=512, n_epochs=50, seed=0)
    dt = time.perf_counter() - t0
    assert dt < 60.0, f"BC took {dt:.2f}s, budget 60s"


# ---------------------------------------------------------------------------
# Miscellaneous sanity
# ---------------------------------------------------------------------------


def test_teacher_not_mutated_by_training(eval_states) -> None:
    teacher = build("validator_compromiser")
    # Capture teacher params before training
    before = [p.detach().clone() for p in teacher.parameters()]
    _ = clone_from_teacher(teacher, n_samples=256, n_epochs=10, seed=0)
    after = [p.detach() for p in teacher.parameters()]
    for b, a in zip(before, after, strict=False):
        assert torch.allclose(b, a), "Teacher weights changed during training"


def test_student_is_new_instance(eval_states) -> None:
    teacher = build("mixer_launderer")
    student = clone_from_teacher(teacher, n_samples=128, n_epochs=5, seed=0)
    assert isinstance(student, AgentArchetype)
    assert student is not teacher
    assert type(student) is type(teacher)
