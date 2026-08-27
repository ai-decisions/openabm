"""Tests for openabm.constraints — ActionValidator."""

from __future__ import annotations

from dataclasses import FrozenInstanceError

import numpy as np
import pytest

from openabm.constraints import (
    ActionType,
    ActionValidator,
    ProposedAction,
    RejectionCode,
    Verdict,
    _estimate_slippage_bps,
)
from openabm.world_state import EthereumSnapshot


@pytest.fixture
def base_snapshot() -> EthereumSnapshot:
    """Well-funded sender + one CEX + one sanctioned address."""
    snap = EthereumSnapshot()
    snap.snapshot_date = "2024-06-01"
    snap.active_addresses = np.array(["0xalice", "0xbob", "0xcex", "0xbadguy"], dtype=object)
    # Alice has 10 ETH, Bob has 0.00001 ETH, CEX has 1000 ETH, badguy has 5 ETH.
    snap.active_balances_wei = np.array(
        [10 * 10**18, 10**13, 1000 * 10**18, 5 * 10**18], dtype=object
    )
    snap.cex_hot_wallets = np.array(["0xcex"], dtype=object)
    snap.sanctioned_addresses = np.array(["0xbadguy"], dtype=object)
    # Inject test pool + bridge state directly.
    snap.dex_pools = {
        "uniswap_eth_usdc": {
            "reserve_in": 1000 * 10**18,  # 1000 ETH
            "reserve_out": 3_000_000_000000,  # 3M USDC (6 decimals)
        }
    }
    snap.bridges = {
        "wormhole": {"tvl_wei": 10_000 * 10**18},  # 10K ETH TVL
    }
    return snap


# ---------------------------------------------------------------------------
# Verdict / types smoke
# ---------------------------------------------------------------------------


class TestTypes:
    def test_verdict_ok_default(self) -> None:
        v = Verdict(ok=True)
        assert v.code is RejectionCode.OK
        assert v.detail is None

    def test_verdict_is_frozen(self) -> None:
        v = Verdict(ok=True)
        with pytest.raises(FrozenInstanceError):
            v.ok = False  # type: ignore[misc]

    def test_proposed_action_defaults(self) -> None:
        a = ProposedAction(
            action_type=ActionType.TRANSFER,
            sender="0xa",
            amount_wei=100,
        )
        assert a.recipient is None
        assert a.gas_bid_wei == 0


# ---------------------------------------------------------------------------
# Precheck
# ---------------------------------------------------------------------------


class TestPrecheck:
    def test_nonpositive_amount_rejected(self, base_snapshot) -> None:
        v = ActionValidator(base_snapshot)
        a = ProposedAction(action_type=ActionType.TRANSFER, sender="0xalice", amount_wei=0)
        assert v.check(a).code is RejectionCode.AMOUNT_NONPOSITIVE

    def test_sanctioned_sender_rejected(self, base_snapshot) -> None:
        v = ActionValidator(base_snapshot)
        a = ProposedAction(
            action_type=ActionType.TRANSFER,
            sender="0xbadguy",
            amount_wei=10**18,
            recipient="0xalice",
        )
        assert v.check(a).code is RejectionCode.SANCTIONED_SENDER

    def test_sanctioned_recipient_rejected(self, base_snapshot) -> None:
        v = ActionValidator(base_snapshot)
        a = ProposedAction(
            action_type=ActionType.TRANSFER,
            sender="0xalice",
            amount_wei=10**18,
            recipient="0xbadguy",
        )
        assert v.check(a).code is RejectionCode.SANCTIONED_RECIPIENT

    def test_sender_below_gas_reserve_rejected(self, base_snapshot) -> None:
        """Bob has 10^13 wei, below the 2.1*10^13 gas reserve default."""
        v = ActionValidator(base_snapshot)
        a = ProposedAction(
            action_type=ActionType.TRANSFER,
            sender="0xbob",
            amount_wei=1,
            recipient="0xalice",
        )
        assert v.check(a).code is RejectionCode.INSUFFICIENT_GAS


# ---------------------------------------------------------------------------
# Transfer
# ---------------------------------------------------------------------------


class TestTransfer:
    def test_allows_within_balance(self, base_snapshot) -> None:
        v = ActionValidator(base_snapshot)
        a = ProposedAction(
            action_type=ActionType.TRANSFER,
            sender="0xalice",
            amount_wei=5 * 10**18,  # Alice has 10 ETH
            recipient="0xbob",
        )
        assert v.check(a).ok

    def test_rejects_when_amount_plus_gas_exceeds_balance(self, base_snapshot) -> None:
        v = ActionValidator(base_snapshot)
        a = ProposedAction(
            action_type=ActionType.TRANSFER,
            sender="0xalice",
            amount_wei=10 * 10**18,  # exactly balance → not enough for gas
            recipient="0xbob",
        )
        assert v.check(a).code is RejectionCode.INSUFFICIENT_BALANCE


# ---------------------------------------------------------------------------
# Swap
# ---------------------------------------------------------------------------


class TestSwap:
    def test_unknown_pool_rejected(self, base_snapshot) -> None:
        v = ActionValidator(base_snapshot)
        a = ProposedAction(
            action_type=ActionType.SWAP,
            sender="0xalice",
            amount_wei=10**18,
            pool_id="nonexistent_pool",
        )
        assert v.check(a).code is RejectionCode.POOL_UNKNOWN

    def test_small_swap_within_slippage_allowed(self, base_snapshot) -> None:
        """0.1 ETH into 1000 ETH pool ≈ 10 bps slippage, well under 1000 bps."""
        v = ActionValidator(base_snapshot, max_slippage_bps=1000)
        a = ProposedAction(
            action_type=ActionType.SWAP,
            sender="0xalice",
            amount_wei=10**17,  # 0.1 ETH
            pool_id="uniswap_eth_usdc",
        )
        assert v.check(a).ok

    def test_huge_swap_rejected_for_slippage(self, base_snapshot) -> None:
        """2000 ETH into 1000 ETH pool → ~66% slippage → rejected."""
        v = ActionValidator(base_snapshot, max_slippage_bps=1000)
        a = ProposedAction(
            action_type=ActionType.SWAP,
            sender="0xalice",
            amount_wei=2000 * 10**18,
            pool_id="uniswap_eth_usdc",
        )
        assert v.check(a).code is RejectionCode.SLIPPAGE_TOO_HIGH


# ---------------------------------------------------------------------------
# Bridge
# ---------------------------------------------------------------------------


class TestBridge:
    def test_unknown_bridge_rejected(self, base_snapshot) -> None:
        v = ActionValidator(base_snapshot)
        a = ProposedAction(
            action_type=ActionType.BRIDGE,
            sender="0xalice",
            amount_wei=10**18,
            bridge_id="unknown_bridge",
        )
        assert v.check(a).code is RejectionCode.BRIDGE_UNKNOWN

    def test_exceeds_per_tx_cap_rejected(self, base_snapshot) -> None:
        """Bridge TVL 10K ETH, cap 10% = 1000 ETH per tx. 5 ETH OK at scale
        but let's push over the cap."""
        v = ActionValidator(base_snapshot, bridge_max_usage_ratio=0.001)
        # 5 ETH, cap = 0.001 * 10K = 10 ETH. So 5 ETH is fine, let's try 100.
        # Alice only has 10 ETH — use a different setup: lift alice's balance.
        base_snapshot.active_balances_wei = np.array(
            [100_000 * 10**18, 10**13, 1000 * 10**18, 5 * 10**18], dtype=object
        )
        v = ActionValidator(base_snapshot, bridge_max_usage_ratio=0.001)
        a = ProposedAction(
            action_type=ActionType.BRIDGE,
            sender="0xalice",
            amount_wei=100 * 10**18,  # 100 ETH > 10 ETH cap
            bridge_id="wormhole",
        )
        assert v.check(a).code is RejectionCode.BRIDGE_LIQUIDITY_EXCEEDED

    def test_within_cap_allowed(self, base_snapshot) -> None:
        v = ActionValidator(base_snapshot, bridge_max_usage_ratio=0.10)
        a = ProposedAction(
            action_type=ActionType.BRIDGE,
            sender="0xalice",
            amount_wei=5 * 10**18,  # 5 ETH, cap 1000 ETH
            bridge_id="wormhole",
        )
        assert v.check(a).ok


# ---------------------------------------------------------------------------
# CEX
# ---------------------------------------------------------------------------


class TestCex:
    def test_deposit_to_non_cex_refused(self, base_snapshot) -> None:
        v = ActionValidator(base_snapshot)
        a = ProposedAction(
            action_type=ActionType.CEX_DEPOSIT,
            sender="0xalice",
            amount_wei=10**18,
            recipient="0xbob",  # not a CEX
        )
        assert v.check(a).code is RejectionCode.CEX_KYC_REFUSED

    def test_deposit_to_known_cex_allowed(self, base_snapshot) -> None:
        v = ActionValidator(base_snapshot)
        a = ProposedAction(
            action_type=ActionType.CEX_DEPOSIT,
            sender="0xalice",
            amount_wei=10**18,
            recipient="0xcex",
        )
        assert v.check(a).ok

    def test_withdraw_from_non_cex_refused(self, base_snapshot) -> None:
        v = ActionValidator(base_snapshot)
        a = ProposedAction(
            action_type=ActionType.CEX_WITHDRAW,
            sender="0xalice",  # not a CEX
            amount_wei=10**18,
            recipient="0xbob",
        )
        assert v.check(a).code is RejectionCode.CEX_KYC_REFUSED


# ---------------------------------------------------------------------------
# Slippage math
# ---------------------------------------------------------------------------


class TestSlippageMath:
    def test_zero_amount_gives_zero_bps(self) -> None:
        assert _estimate_slippage_bps(0, 10**18) == 0

    def test_equal_amount_to_reserve_gives_5000_bps(self) -> None:
        # x / (x + x) = 0.5 → 5000 bps.
        assert _estimate_slippage_bps(10**18, 10**18) == 5000

    def test_empty_pool_treated_as_full_slippage(self) -> None:
        assert _estimate_slippage_bps(10**18, 0) == 10_000

    def test_monotonic_in_amount(self) -> None:
        """Slippage grows monotonically with amount."""
        a = _estimate_slippage_bps(10**17, 10**19)
        b = _estimate_slippage_bps(10**18, 10**19)
        c = _estimate_slippage_bps(10**19, 10**19)
        assert a < b < c
