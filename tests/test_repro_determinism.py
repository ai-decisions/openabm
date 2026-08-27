"""Reproducibility gate — byte-determinism of the deterministic paths.

Builds the full deterministic pipeline twice from fixed inputs and asserts
byte-identical canonical artefacts, then prints their sha256 so two
independent CI runs (clean clone ×2) can be compared line-for-line:

    1. structural fingerprint over a seeded synthetic EventBundle
       (`fingerprint_from_bundle` promises bit-identical output);
    2. the shipped ground-truth registry's locked temporal split
       (train / val / held-out cohort sizes + sorted event names);
    3. walk-forward fold boundaries alone (registry-independent);
    4. the adapter fingerprint of an event pinned BY NAME, so registry
       edits elsewhere cannot silently move it.

Stochastic paths (PPO training) are exercised by the training smoke —
their outputs are legitimately non-deterministic across machines and are
NOT hashed here; pinning a sha on them would be a false gate.

No wall-clock enters any hashed artefact.

Slot values are hashed at FIXED 9-decimal precision, not via repr(): repr
emits all 17 significant digits of a numpy reduction, so the sha drifted
between interpreter/numpy versions (measured: py3.13 + numpy 2.3.4 produced
a different fingerprint sha than the 3.11/3.12 runners). A published sha
that only holds on the two versions CI happens to run is not a
reproducibility guarantee.
"""

from __future__ import annotations

import hashlib
import json

import numpy as np

from openabm.fingerprint import EventBundle, fingerprint_from_bundle, slot_names
from openabm.ground_truth import DEFAULT_GT_PATH, GroundTruthRegistry
from openabm.walkforward import default_fingerprint_fn, fold_generator

_REGISTRY_PATH = DEFAULT_GT_PATH

# Reference sha256 of each deterministic artefact. Published in README and
# asserted below, so a drift fails CI rather than silently outdating the docs.
EXPECTED_SHAS = {
    "fingerprint": "00d3752efa59c74a64c6486d34d6d5c52163a56a8daac615e67c8ef2c1f79658",
    "registry_split": "f395a8ee10df882a18edc79f62973317ec58dac22a11f45d1a70d4cdb5ebbe13",
    "walkforward_folds": "ef4f9ff2c09bfdff5d914e03f359323b9e0f26a38aab4c2333171a8d079ebf1e",
    "anchor_fingerprint": "c3c3a56b636c4e914ecec613bb614931880e0f019d4db8624fa3f017156ab828",
}


def _synthetic_bundle(seed: int = 20260826) -> EventBundle:
    """Seeded, wall-clock-free bundle: ~120 edges over 40 addresses."""
    rng = np.random.default_rng(seed)
    addrs = [f"0x{i:040x}" for i in range(40)]
    lineage = ["mixer", "cex_hot", "bridge", "personal", "contract"]
    edges = []
    t0 = 1_700_000_000  # fixed anchor, NOT wall clock
    for k in range(120):
        src, dst = rng.choice(len(addrs), size=2, replace=False)
        edges.append(
            (
                addrs[src],
                addrs[dst],
                t0 + int(rng.integers(0, 14 * 86400)),
                float(np.round(rng.uniform(10.0, 1e6), 6)),
                "native" if k % 3 else "usdt",
            )
        )
    labels = {a: lineage[i % len(lineage)] for i, a in enumerate(addrs)}
    chains = {a: ("ethereum" if i % 2 else "tron") for i, a in enumerate(addrs)}
    total = float(np.round(sum(e[3] for e in edges), 6))
    return EventBundle(
        edges=edges,
        labels=labels,
        chains=chains,
        total_volume_usd=total,
        duration_hours=14 * 24.0,
        chain_count=2,
        bridge_count=3,
        cex_touches=5,
        mixer_touches=2,
    )


def _canonical(obj) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()


def _fingerprint_artifact() -> bytes:
    fp = fingerprint_from_bundle(_synthetic_bundle(), label="repro")
    slots = {name: f"{float(v):.9f}" for name, v in zip(slot_names(), fp.vec.tolist(), strict=True)}
    return _canonical({"slots": slots, "aux": fp.aux})


def _registry_artifact() -> bytes:
    reg = GroundTruthRegistry.load(_REGISTRY_PATH)
    cohorts = {
        "train": sorted(e.name for e in reg.train_cohort()),
        "val": sorted(e.name for e in reg.val_cohort()),
        "heldout": sorted(e.name for e in reg.heldout_cohort()),
    }
    return _canonical(
        {
            "n_events": len(reg),
            "cohort_sizes": {k: len(v) for k, v in cohorts.items()},
            "cohorts": cohorts,
        }
    )


def _folds_artifact() -> bytes:
    """Fold boundaries ONLY.

    Deliberately independent of registry content: this sha must move when a
    fold boundary moves and at no other time. It previously also hashed the
    fingerprint of `min(train_cohort())`, so removing unrelated events moved
    the anchor and churned the sha — which trains maintainers to paste a new
    value instead of investigating.
    """
    folds = [
        {
            "fold_id": f.fold_id,
            "train_start": f.train_start,
            "train_end": f.train_end,
            "val_start": f.val_start,
            "val_end": f.val_end,
            "test_start": f.test_start,
            "test_end": f.test_end,
        }
        for f in fold_generator()
    ]
    return _canonical({"folds": folds})


# Anchor pinned by NAME to an event with a non-empty address set, so the
# adapter fingerprint being hashed is non-degenerate and does not depend on
# which other events happen to be in the registry.
_ANCHOR_EVENT_NAME = "Harmony Horizon Bridge"


def _anchor_fingerprint_artifact() -> bytes:
    reg = GroundTruthRegistry.load(_REGISTRY_PATH)
    matches = [e for e in reg.events if e.name == _ANCHOR_EVENT_NAME]
    assert len(matches) == 1, f"anchor event {_ANCHOR_EVENT_NAME!r}: {len(matches)} matches"
    event = matches[0]
    assert event.on_chain_addresses, "anchor event must carry addresses"
    fp = default_fingerprint_fn(event)
    slots = {name: f"{float(v):.9f}" for name, v in zip(slot_names(), fp.vec.tolist(), strict=True)}
    return _canonical({"anchor_event": event.name, "anchor_slots": slots})


class TestByteDeterminism:
    def test_fingerprint_bit_identical_across_runs(self) -> None:
        assert _fingerprint_artifact() == _fingerprint_artifact()

    def test_registry_split_bit_identical_across_runs(self) -> None:
        assert _registry_artifact() == _registry_artifact()

    def test_folds_bit_identical_across_runs(self) -> None:
        assert _folds_artifact() == _folds_artifact()

    def test_anchor_fingerprint_bit_identical_across_runs(self) -> None:
        assert _anchor_fingerprint_artifact() == _anchor_fingerprint_artifact()

    def test_shas_match_the_published_reference(self) -> None:
        """Compare against the sha256 values published in README.

        This is the actual gate: a change that shifts any deterministic
        artefact fails here instead of leaving CI green and the README
        quietly stale. Values are also printed (pytest -s) so a mismatch
        shows both sides at once.
        """
        actual = {
            name: hashlib.sha256(artefact).hexdigest()
            for name, artefact in (
                ("fingerprint", _fingerprint_artifact()),
                ("registry_split", _registry_artifact()),
                ("walkforward_folds", _folds_artifact()),
                ("anchor_fingerprint", _anchor_fingerprint_artifact()),
            )
        }
        for name, sha in actual.items():
            print(f"REPRO_SHA {name} {sha}")
        assert actual == EXPECTED_SHAS, (
            "deterministic artefact drifted from the published reference:\n"
            + "\n".join(
                f"  {k}: expected {EXPECTED_SHAS[k]} got {v}"
                for k, v in actual.items()
                if EXPECTED_SHAS.get(k) != v
            )
        )
