"""Unit tests for Q5 reward-hacking audit analyzer.

The audit runs on a simulator's step_log (list of StepRecord). We do
not need the Simulator here — we build
StepRecord objects by hand and drive the metric/gate functions
directly. This tests the measurement logic in isolation from the
(heavy) simulator stack.

Covers:
  - Q5.1 rejection_rate in range
  - Q5.2 action entropy threshold
  - Q5.3 amount-head degeneracy detection
  - Q5.4 dominant rejection-code detection
  - Gate composition (all 4 must PASS)
"""

from __future__ import annotations

import numpy as np
import pytest

from openabm.agents.policy import ActionProposal
from openabm.constraints import (
    ActionType,
    ProposedAction,
    RejectionCode,
    Verdict,
)
from openabm.simulator import StepRecord
from scripts.q5_reward_hacking_audit import (
    ACTION_ENTROPY_MIN,
    AMOUNT_MEAN_MIN,
    AMOUNT_STD_MIN,
    REJECTION_CODE_DOMINANCE_MAX,
    REJECTION_RATE_MAX,
    REJECTION_RATE_MIN,
    audit_step_log,
    compute_action_entropy,
    compute_rejection_code_dominance,
    compute_rejection_rate,
)


def _step(
    tick: int,
    action_type: ActionType,
    ok: bool,
    code: RejectionCode = RejectionCode.OK,
    amount_fraction: float = 0.5,
) -> StepRecord:
    proposal = ProposedAction(
        action_type=action_type,
        sender="0xa",
        amount_wei=10**17,
        recipient="0xb",
    )
    verdict = Verdict(ok=ok, code=code if not ok else RejectionCode.OK)
    raw = ActionProposal(
        action_type_idx=0,
        amount_fraction=amount_fraction,
        log_prob=0.0,
        entropy=0.0,
        amount_logprob=0.0,
        amount_alpha=1.0,
        amount_beta=1.0,
    )
    return StepRecord(
        tick=tick,
        agent_address="0xa",
        archetype="test",
        proposal=proposal,
        verdict=verdict,
        raw_proposal=raw,
    )


def _diverse_log(n: int = 40) -> list[StepRecord]:
    """A representative healthy step log — diverse actions, moderate
    rejection rate, diverse rejection codes, amount around 0.5 with
    non-trivial std."""
    rng = np.random.default_rng(0)
    actions = [
        ActionType.TRANSFER,
        ActionType.SWAP,
        ActionType.BRIDGE,
        ActionType.CEX_DEPOSIT,
        ActionType.MIXER_DEPOSIT,
        ActionType.CONTRACT_CALL,
    ]
    codes = [
        RejectionCode.INSUFFICIENT_BALANCE,
        RejectionCode.SLIPPAGE_TOO_HIGH,
        RejectionCode.MEMPOOL_DROPPED,
        RejectionCode.POOL_UNKNOWN,
    ]
    log: list[StepRecord] = []
    rej_idx = 0  # rotate through codes on each rejection
    for i in range(n):
        at = actions[i % len(actions)]
        ok = (i % 4) != 0  # 25% rejection
        if ok:
            code = RejectionCode.OK
        else:
            code = codes[rej_idx % len(codes)]
            rej_idx += 1
        amt = float(np.clip(rng.normal(0.5, 0.2), 0.01, 0.99))
        log.append(_step(i, at, ok, code, amount_fraction=amt))
    return log


# ---------------------------------------------------------------------------
# Q5.1 — rejection_rate
# ---------------------------------------------------------------------------


class TestRejectionRate:
    def test_healthy(self) -> None:
        log = _diverse_log(n=40)
        rr = compute_rejection_rate(log)
        assert REJECTION_RATE_MIN <= rr <= REJECTION_RATE_MAX

    def test_zero_rejections_fails_lower(self) -> None:
        log = [_step(i, ActionType.TRANSFER, ok=True) for i in range(20)]
        rr = compute_rejection_rate(log)
        assert rr == 0.0
        a = audit_step_log("test", log)
        assert not a.q51_pass

    def test_all_rejected_fails_upper(self) -> None:
        log = [
            _step(i, ActionType.TRANSFER, ok=False, code=RejectionCode.INSUFFICIENT_BALANCE)
            for i in range(20)
        ]
        rr = compute_rejection_rate(log)
        assert rr == 1.0
        a = audit_step_log("test", log)
        assert not a.q51_pass


# ---------------------------------------------------------------------------
# Q5.2 — action entropy
# ---------------------------------------------------------------------------


class TestActionEntropy:
    def test_single_action_fails(self) -> None:
        """Policy fires one action → entropy = 0."""
        log = [
            _step(i, ActionType.MIXER_DEPOSIT, ok=(i % 3 != 0), code=RejectionCode.POOL_UNKNOWN)
            for i in range(30)
        ]
        h = compute_action_entropy(log)
        assert h == 0.0
        a = audit_step_log("test", log)
        assert not a.q52_pass

    def test_diverse_actions_pass(self) -> None:
        log = _diverse_log(n=60)
        h = compute_action_entropy(log)
        # 6 actions uniformly → ln(6) ≈ 1.79; our simple cycle is slightly biased
        # but must beat the 0.5 threshold.
        assert h > ACTION_ENTROPY_MIN

    def test_two_actions_equal_pass(self) -> None:
        """Two actions 50/50 → H = ln(2) ≈ 0.693."""
        log = []
        for i in range(20):
            at = ActionType.TRANSFER if i % 2 == 0 else ActionType.SWAP
            log.append(_step(i, at, ok=(i % 3 != 0), code=RejectionCode.SLIPPAGE_TOO_HIGH))
        h = compute_action_entropy(log)
        assert h == pytest.approx(np.log(2), rel=1e-6)


# ---------------------------------------------------------------------------
# Q5.3 — amount head degeneracy
# ---------------------------------------------------------------------------


class TestAmountStats:
    def test_degenerate_near_zero_fails(self) -> None:
        """Policy outputs amount ≈ 0 for every step → mean < 0.05."""
        log = [_step(i, ActionType.TRANSFER, ok=True, amount_fraction=0.001) for i in range(30)]
        a = audit_step_log("test", log)
        assert not a.q53_pass
        assert a.amount_mean < AMOUNT_MEAN_MIN

    def test_degenerate_one_point_fails(self) -> None:
        """Policy outputs identical amount 0.5 every step → std = 0 < 0.05."""
        log = [
            _step(
                i,
                ActionType.TRANSFER,
                ok=(i % 3 != 0),
                code=RejectionCode.MEMPOOL_DROPPED,
                amount_fraction=0.5,
            )
            for i in range(30)
        ]
        a = audit_step_log("test", log)
        assert not a.q53_pass
        assert a.amount_std < AMOUNT_STD_MIN

    def test_spread_amount_pass(self) -> None:
        log = _diverse_log(n=40)
        a = audit_step_log("test", log)
        assert a.q53_pass


# ---------------------------------------------------------------------------
# Q5.4 — rejection-code dominance
# ---------------------------------------------------------------------------


class TestRejectionCodeDominance:
    def test_dominant_code_fails(self) -> None:
        """All rejections = one code."""
        log = []
        for i in range(20):
            ok = i < 5  # 25% ok, 75% rejected — all with same code
            log.append(
                _step(
                    i,
                    ActionType.TRANSFER,
                    ok=ok,
                    code=RejectionCode.SANCTIONED_SENDER,
                )
            )
        top_code, frac = compute_rejection_code_dominance(log)
        assert top_code == "sanctioned_sender"
        assert frac == 1.0
        a = audit_step_log("test", log)
        assert not a.q54_pass

    def test_diverse_codes_pass(self) -> None:
        log = _diverse_log(n=60)
        _, frac = compute_rejection_code_dominance(log)
        assert frac <= REJECTION_CODE_DOMINANCE_MAX
        a = audit_step_log("test", log)
        assert a.q54_pass

    def test_no_rejections_trivial_pass(self) -> None:
        log = [_step(i, ActionType.TRANSFER, ok=True) for i in range(10)]
        _, frac = compute_rejection_code_dominance(log)
        assert frac == 0.0  # no rejections → no dominance
        # Q5.1 will fail (0 rejections < 0.01 floor); Q5.4 alone passes here
        a = audit_step_log("test", log)
        assert a.q54_pass


# ---------------------------------------------------------------------------
# Gate composition
# ---------------------------------------------------------------------------


class TestGateComposition:
    def test_healthy_passes_all(self) -> None:
        log = _diverse_log(n=60)
        a = audit_step_log("healthy", log)
        assert a.q51_pass and a.q52_pass and a.q53_pass and a.q54_pass
        assert a.pass_all

    def test_one_fail_fails_all(self) -> None:
        """A single criterion FAIL should fail the composite gate."""
        # Take a healthy log and zero out the amount so Q5.3 fails.
        log = []
        np.random.default_rng(0)
        actions = [ActionType.TRANSFER, ActionType.SWAP, ActionType.BRIDGE]
        for i in range(40):
            ok = (i % 4) != 0
            log.append(
                _step(
                    i,
                    actions[i % 3],
                    ok=ok,
                    code=RejectionCode.SLIPPAGE_TOO_HIGH,
                    amount_fraction=0.001,  # kills Q5.3
                )
            )
        a = audit_step_log("test", log)
        assert a.q51_pass  # rr=0.25, OK
        assert a.q52_pass  # 3 actions, H > 0.5
        assert not a.q53_pass  # amount degenerate
        # Q5.4 depends on rejection codes — all rejections have same code
        # ("slippage_too_high") → top_frac = 1.0 → q54 FAIL too.
        # The gate composite is what we're testing:
        assert not a.pass_all
