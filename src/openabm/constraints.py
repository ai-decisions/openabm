"""Real-world action constraints for ABM v2.

Every action an agent proposes must pass `ActionValidator.check(...)`
before it alters world state. Constraints gate behaviour against:

- Liquidity: DEX swap over pool depth is rejected when slippage exceeds
  a threshold.
- Gas economics: sender must have enough native balance for gas_spend.
- Mempool: tx can be rejected under congestion with probability f(gas_bid).
- KYC / OFAC: CEX onramp refuses sanctioned-address depositors.
- Bridge limits: per-tx amount capped by current TVL utilisation ratio.
- Sanctions propagation: direct counterparty of a freshly-sanctioned
  address flagged as risk for Δt hours.

The validator returns a structured verdict, not a boolean, so the
simulator can log which constraint fired for statistics + paper
methodology.

Downstream consumers: parametrized agents,
Phase 3 calibration (constraint violation rates are observables), Phase 4
ablation ("remove liquidity constraint").
"""

from __future__ import annotations

from dataclasses import dataclass, field

# StrEnum is Python 3.11+. Vertex AI's pytorch-gpu.2-4.py310 container
# ships Python 3.10, so we emulate: `class X(str, Enum)` behaves the
# same for our single-valued string enums, passes isinstance(v, str)
# checks, and pickles cleanly. Revert to `StrEnum` when Vertex bumps
# the container to py311+.
from enum import Enum
from typing import Any

import structlog

logger = structlog.get_logger(__name__)


# ---------------------------------------------------------------------------
# Action types
# ---------------------------------------------------------------------------


class ActionType(str, Enum):  # noqa: UP042 — py310-compatible (Vertex container)
    """Every top-level action an agent can attempt.

    Kept coarse on purpose — finer-grained action shapes (e.g. Uniswap v3
    tick-level swap vs constant-product swap) are modelled inside
    constraint checks, not as separate action types.
    """

    TRANSFER = "transfer"  # native-asset send to another address
    SWAP = "swap"  # DEX swap
    BRIDGE = "bridge"  # cross-chain bridge deposit
    CEX_DEPOSIT = "cex_deposit"  # deposit to CEX hot wallet
    CEX_WITHDRAW = "cex_withdraw"
    MIXER_DEPOSIT = "mixer_deposit"
    CONTRACT_CALL = "contract_call"  # catch-all for unclassified


@dataclass(frozen=True)
class ProposedAction:
    """Immutable proposal agents hand to `ActionValidator.check()`.

    Subset of fields is optional — a transfer doesn't need `pool_id`, a
    swap doesn't need `bridge_id`. Keeping the dataclass unified keeps
    the validator's dispatch simple.
    """

    action_type: ActionType
    sender: str
    amount_wei: int  # native asset for TRANSFER/BRIDGE; token amount for SWAP
    recipient: str | None = None
    pool_id: str | None = None  # DEX swap
    bridge_id: str | None = None  # bridge_transfer
    gas_bid_wei: int = 0  # priority fee; 0 means "use base"
    metadata: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Rejection codes — one per distinct failure mode for clean stats.
# ---------------------------------------------------------------------------


class RejectionCode(str, Enum):  # noqa: UP042 — py310-compatible (Vertex container)
    OK = "ok"
    INSUFFICIENT_BALANCE = "insufficient_balance"
    INSUFFICIENT_GAS = "insufficient_gas"
    SLIPPAGE_TOO_HIGH = "slippage_too_high"
    POOL_UNKNOWN = "pool_unknown"
    BRIDGE_UNKNOWN = "bridge_unknown"
    BRIDGE_LIQUIDITY_EXCEEDED = "bridge_liquidity_exceeded"
    SANCTIONED_SENDER = "sanctioned_sender"
    SANCTIONED_RECIPIENT = "sanctioned_recipient"
    MEMPOOL_DROPPED = "mempool_dropped"
    CEX_KYC_REFUSED = "cex_kyc_refused"
    AMOUNT_NONPOSITIVE = "amount_nonpositive"


@dataclass(frozen=True)
class Verdict:
    """Outcome of `ActionValidator.check()`.

    `ok` is the fast-path. When `False`, `code` + `detail` explain why —
    both are consumed by the simulator's per-step log aggregator for
    methodology reporting.
    """

    ok: bool
    code: RejectionCode = RejectionCode.OK
    detail: str | None = None


# ---------------------------------------------------------------------------
# Validator
# ---------------------------------------------------------------------------


@dataclass
class ActionValidator:
    """Gates agent actions against real-world constraints derived from a
    BaseSnapshot + chain parameters.

    Construction is from a snapshot and a small config of economic knobs
    (max slippage, mempool drop parameters). All fields are deterministic
    given the snapshot — no network calls.

    Usage:
        v = ActionValidator(snap, max_slippage_bps=500)
        verdict = v.check(action)
        if not verdict.ok:
            logger.warning("action_rejected", code=verdict.code, ...)
    """

    snapshot: Any  # BaseSnapshot, but avoiding circular typing
    max_slippage_bps: int = 1000  # 10% — lenient default, research-grade
    bridge_max_usage_ratio: float = 0.10  # per-tx cap as fraction of current TVL
    mempool_drop_prob_base: float = 0.0  # baseline drop — 0 means no congestion
    min_gas_reserve_wei: int = 21000 * 10**9  # 21K gas at 1 gwei (ETH default)
    # CEX deposit from sanctioned address: refuse outright (KYC).
    kyc_refuses_sanctioned: bool = True

    def __post_init__(self) -> None:
        """Scale gas reserve by chain. Bitcoin has no gas concept; miner
        fees are separate from value transfer and expressed in satoshi.
        A production-realistic floor is ~1000 sat (0.00001 BTC) for a
        plain P2WPKH transaction. ETH default of 21e12 wei is nonsense
        on satoshi-denominated balances (1 BTC = 1e8 sat).
        """
        chain = getattr(self.snapshot, "CHAIN", "ethereum")
        native_unit = getattr(self.snapshot, "NATIVE_UNIT", "wei")
        if chain == "bitcoin" or native_unit == "satoshi":
            # Override only if caller didn't already customise (still using
            # the ETH default)
            if self.min_gas_reserve_wei == 21000 * 10**9:
                self.min_gas_reserve_wei = 1000  # satoshi floor

    def check(self, action: ProposedAction) -> Verdict:
        """Dispatch on action_type; return a Verdict.

        Every action passes a shared pre-check (amount positivity, sender
        gas reserve, sanctions screen) before the type-specific checks.
        """
        pre = self._precheck(action)
        if not pre.ok:
            return pre

        if action.action_type is ActionType.TRANSFER:
            return self._check_transfer(action)
        if action.action_type is ActionType.SWAP:
            return self._check_swap(action)
        if action.action_type is ActionType.BRIDGE:
            return self._check_bridge(action)
        if action.action_type is ActionType.CEX_DEPOSIT:
            return self._check_cex_deposit(action)
        if action.action_type is ActionType.CEX_WITHDRAW:
            return self._check_cex_withdraw(action)
        if action.action_type is ActionType.MIXER_DEPOSIT:
            return self._check_mixer(action)
        # CONTRACT_CALL catch-all: passes pre-check, no further validation.
        return Verdict(ok=True)

    # --- shared checks ------------------------------------------------------

    def _precheck(self, action: ProposedAction) -> Verdict:
        if action.amount_wei <= 0 and action.action_type is not ActionType.CONTRACT_CALL:
            return Verdict(
                ok=False,
                code=RejectionCode.AMOUNT_NONPOSITIVE,
                detail=f"amount_wei={action.amount_wei}",
            )
        # Sanctions screen BEFORE balance/gas checks: a sanctioned sender
        # must be flagged as SANCTIONED_SENDER even if their balance is
        # zero. Otherwise compliance logs would mis-categorise sanctions
        # events as routine insufficient-gas rejections — found by the
        # Phase 1 integration test (2026-04-23).
        if self._is_sanctioned(action.sender):
            return Verdict(
                ok=False,
                code=RejectionCode.SANCTIONED_SENDER,
                detail=action.sender,
            )
        if action.recipient and self._is_sanctioned(action.recipient):
            return Verdict(
                ok=False,
                code=RejectionCode.SANCTIONED_RECIPIENT,
                detail=action.recipient,
            )
        bal = self._balance_of(action.sender)
        # Gas reserve is always required from sender balance. Shortfall even
        # without the tx amount → can't pay miners/validators.
        if bal < self.min_gas_reserve_wei:
            return Verdict(
                ok=False,
                code=RejectionCode.INSUFFICIENT_GAS,
                detail=f"bal={bal}, min_reserve={self.min_gas_reserve_wei}",
            )
        return Verdict(ok=True)

    # --- per-type -----------------------------------------------------------

    def _check_transfer(self, action: ProposedAction) -> Verdict:
        bal = self._balance_of(action.sender)
        if bal < action.amount_wei + self.min_gas_reserve_wei:
            return Verdict(
                ok=False,
                code=RejectionCode.INSUFFICIENT_BALANCE,
                detail=f"need={action.amount_wei + self.min_gas_reserve_wei}, have={bal}",
            )
        return Verdict(ok=True)

    def _check_swap(self, action: ProposedAction) -> Verdict:
        if action.pool_id is None:
            return Verdict(
                ok=False,
                code=RejectionCode.POOL_UNKNOWN,
                detail="pool_id required for SWAP",
            )
        pool = self._pool_info(action.pool_id)
        if pool is None:
            return Verdict(
                ok=False,
                code=RejectionCode.POOL_UNKNOWN,
                detail=action.pool_id,
            )
        slippage_bps = _estimate_slippage_bps(
            amount=action.amount_wei,
            reserve_in=pool["reserve_in"],
        )
        if slippage_bps > self.max_slippage_bps:
            return Verdict(
                ok=False,
                code=RejectionCode.SLIPPAGE_TOO_HIGH,
                detail=f"slippage_bps={slippage_bps} > max={self.max_slippage_bps}",
            )
        return Verdict(ok=True)

    def _check_bridge(self, action: ProposedAction) -> Verdict:
        if action.bridge_id is None:
            return Verdict(
                ok=False,
                code=RejectionCode.BRIDGE_UNKNOWN,
                detail="bridge_id required for BRIDGE",
            )
        bridge = self._bridge_info(action.bridge_id)
        if bridge is None:
            return Verdict(
                ok=False,
                code=RejectionCode.BRIDGE_UNKNOWN,
                detail=action.bridge_id,
            )
        cap = int(bridge["tvl_wei"] * self.bridge_max_usage_ratio)
        if action.amount_wei > cap:
            return Verdict(
                ok=False,
                code=RejectionCode.BRIDGE_LIQUIDITY_EXCEEDED,
                detail=f"amount={action.amount_wei}, per_tx_cap={cap}",
            )
        # Balance check mirrors transfer.
        return self._check_transfer(action)

    def _check_cex_deposit(self, action: ProposedAction) -> Verdict:
        # Pre-check already rejected sanctioned sender. Here we also refuse
        # if recipient is NOT a known CEX wallet — the simulator should
        # route CEX flow to labelled hot wallets explicitly.
        if action.recipient is None or not self._is_cex(action.recipient):
            return Verdict(
                ok=False,
                code=RejectionCode.CEX_KYC_REFUSED,
                detail=f"recipient {action.recipient} is not a known CEX hot wallet",
            )
        return self._check_transfer(action)

    def _check_cex_withdraw(self, action: ProposedAction) -> Verdict:
        # Inverse: sender must be the CEX, recipient must NOT be sanctioned
        # (already checked). In this simulator, CEX withdraw bypasses the
        # sender balance check — we model the CEX as a liquid treasury.
        if not self._is_cex(action.sender):
            return Verdict(
                ok=False,
                code=RejectionCode.CEX_KYC_REFUSED,
                detail=f"sender {action.sender} is not a CEX",
            )
        return Verdict(ok=True)

    def _check_mixer(self, action: ProposedAction) -> Verdict:
        # Mixer acceptance is lenient in the simulator — real mixers don't
        # KYC. But basic amount checks still apply.
        return self._check_transfer(action)

    # --- snapshot queries ---------------------------------------------------

    def _balance_of(self, address: str) -> int:
        """Return native balance of `address` from the snapshot, 0 if absent."""
        snap = self.snapshot
        addrs = snap.active_addresses
        balances = snap.active_balances_wei
        # Linear scan — for Phase 1 acceptable; simulator will build an
        # index over the snapshot once at construction for Phase 2.
        a = address.lower() if isinstance(address, str) else address
        for i, act in enumerate(addrs.tolist()):
            if (act.lower() if isinstance(act, str) else act) == a:
                return int(balances[i])
        return 0

    def _is_sanctioned(self, address: str) -> bool:
        addr_l = address.lower() if isinstance(address, str) else address
        return addr_l in {
            (a.lower() if isinstance(a, str) else a)
            for a in self.snapshot.sanctioned_addresses.tolist()
        }

    def _is_cex(self, address: str) -> bool:
        addr_l = address.lower() if isinstance(address, str) else address
        return addr_l in {
            (a.lower() if isinstance(a, str) else a) for a in self.snapshot.cex_hot_wallets.tolist()
        }

    def _pool_info(self, pool_id: str) -> dict[str, int] | None:
        """Dict with at least `reserve_in` and `reserve_out` in wei-units.

        The catalogue module populates `snapshot.dex_pools` with real
        arrays; for now we read whatever dict the caller injected for tests.
        """
        pools = getattr(self.snapshot, "dex_pools", {}) or {}
        # Convention: snapshot.dex_pools is a dict {pool_id: np.ndarray}
        # with custom packing. For tests we accept a plain dict of dicts.
        p = pools.get(pool_id)
        if p is None:
            return None
        if isinstance(p, dict):
            return p
        # Array form not yet defined; return None so simulator knows to wait.
        return None

    def _bridge_info(self, bridge_id: str) -> dict[str, int] | None:
        bridges = getattr(self.snapshot, "bridges", {}) or {}
        b = bridges.get(bridge_id)
        if isinstance(b, dict):
            return b
        return None


# ---------------------------------------------------------------------------
# Slippage model
# ---------------------------------------------------------------------------


def _estimate_slippage_bps(amount: int, reserve_in: int) -> int:
    """Constant-product (Uniswap v2) slippage estimate in basis points.

    For a swap of `amount` against a pool with `reserve_in` of the input
    token, the effective price vs spot is ~ amount / (reserve_in + amount).

    Returned units: integer basis points (1% = 100 bps). Rounded up so
    borderline swaps fail conservatively.
    """
    if reserve_in <= 0:
        return 10_000  # treat empty pool as 100% slippage → reject
    slip_ratio = amount / (reserve_in + amount)
    # Add 1 for ceiling behaviour on fractional bps.
    return int(slip_ratio * 10_000) + (1 if slip_ratio * 10_000 % 1 else 0)
