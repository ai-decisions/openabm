"""Tests for openabm.detector — injectable GNN scorer wrapper.

The repository ships no trained detector (see README Boundary), so the
real-checkpoint path is exercised against a tiny synthetic model supplied
through the `model_factory` injection point.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

from openabm.detector import GnnScorer, make_stub_scorer


class TinyGraphClassifier(nn.Module):
    """Minimal model satisfying the GnnScorer protocol:
    get_embeddings(features, edge_index) + classifier(embeddings)."""

    def __init__(self, in_channels: int = 4, hidden: int = 8, out: int = 2) -> None:
        super().__init__()
        self.embed = nn.Linear(in_channels, hidden)
        self.classifier = nn.Linear(hidden, out)

    def get_embeddings(self, features: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.embed(features))


def tiny_factory(ck: dict) -> TinyGraphClassifier:
    model = TinyGraphClassifier(
        in_channels=ck["in_channels"],
        hidden=ck["hidden_channels"],
        out=ck["out_channels"],
    )
    model.load_state_dict(ck["model_state"])
    return model


def _save_tiny_checkpoint(path: Path, addr_to_idx: dict[str, int]) -> None:
    model = TinyGraphClassifier()
    torch.save(
        {
            "model_state": model.state_dict(),
            "in_channels": 4,
            "hidden_channels": 8,
            "out_channels": 2,
            "addr_to_idx": addr_to_idx,
        },
        path,
    )


class TestStubScorer:
    def test_stub_scorer_returns_default(self) -> None:
        s = make_stub_scorer(default_score=0.7)
        assert s.score("0xanything") == pytest.approx(0.7)
        assert not s.is_loaded

    def test_stub_scorer_callable(self) -> None:
        """GnnScorer must be directly callable so it can be passed as
        `detector_scorer=scorer` into PPO training."""
        s = make_stub_scorer(default_score=0.3)
        assert s("0xaddr") == pytest.approx(0.3)

    def test_stub_scorer_score_many_preserves_order(self) -> None:
        s = make_stub_scorer(default_score=0.4)
        out = s.score_many(["0xa", "0xb", "0xc"])
        assert out.shape == (3,)
        assert np.allclose(out, [0.4, 0.4, 0.4])


class TestLoadFallback:
    def test_no_factory_falls_back_to_stub(self, tmp_path: Path) -> None:
        """Without a model_factory the scorer is ALWAYS the stub — the repo
        ships no model class to reconstruct a checkpoint with."""
        path = tmp_path / "tiny.pt"
        _save_tiny_checkpoint(path, {"0xa": 0})
        s = GnnScorer.load(checkpoint_path=path)  # no factory
        assert not s.is_loaded

    def test_missing_checkpoint_falls_back_to_stub(self) -> None:
        """Loading a non-existent path must not raise — the downstream
        training loop should keep running with stub behaviour."""
        s = GnnScorer.load(checkpoint_path="/tmp/does-not-exist.pt", model_factory=tiny_factory)
        assert not s.is_loaded
        assert s.score("0x1") == pytest.approx(s.default_score)

    def test_malformed_checkpoint_falls_back(self, tmp_path: Path) -> None:
        bad = tmp_path / "bad.pt"
        torch.save({"garbage": 1}, bad)
        s = GnnScorer.load(checkpoint_path=bad, model_factory=tiny_factory)
        assert not s.is_loaded

    def test_factory_result_missing_protocol_falls_back(self, tmp_path: Path) -> None:
        path = tmp_path / "tiny.pt"
        _save_tiny_checkpoint(path, {"0xa": 0})
        s = GnnScorer.load(checkpoint_path=path, model_factory=lambda ck: object())
        assert not s.is_loaded


class TestPrime:
    def test_prime_without_model_is_noop(self) -> None:
        s = make_stub_scorer()
        feats = torch.zeros((3, 20))
        edges = torch.zeros((2, 0), dtype=torch.long)
        s.prime(feats, edges)  # must not raise
        assert s._node_scores is None


class TestMockedScoring:
    """Exercise the full load → prime → score path against a tiny synthetic
    checkpoint injected through model_factory."""

    def test_primed_scores_populate(self, tmp_path: Path) -> None:
        addr_to_idx = {"0xa": 0, "0xb": 1, "0xc": 2}
        path = tmp_path / "fake_gnn.pt"
        _save_tiny_checkpoint(path, addr_to_idx)

        s = GnnScorer.load(checkpoint_path=path, model_factory=tiny_factory)
        assert s.is_loaded

        feats = torch.randn(3, 4)
        edges = torch.tensor([[0, 1, 2], [1, 2, 0]], dtype=torch.long)
        s.prime(feats, edges)

        # All three addresses now have real scores.
        for addr in addr_to_idx:
            sc = s.score(addr)
            assert 0.0 <= sc <= 1.0
        assert s.embedding_dim == 8
        assert s.embedding("0xa") is not None

    def test_unknown_address_returns_default_even_when_primed(self, tmp_path: Path) -> None:
        path = tmp_path / "fake_gnn_tiny.pt"
        _save_tiny_checkpoint(path, {"0xa": 0})

        s = GnnScorer.load(checkpoint_path=path, model_factory=tiny_factory)
        feats = torch.randn(1, 4)
        edges = torch.tensor([[], []], dtype=torch.long).reshape(2, 0)
        s.prime(feats, edges)

        assert s.score("0xunknown") == pytest.approx(s.default_score)

    def test_checkpoint_index_beyond_primed_graph_returns_default(self, tmp_path: Path) -> None:
        """Checkpoint maps 5 addresses but prime() ran on a 3-node graph.
        The mismatched index must degrade to default_score, not IndexError
        (the docstring promises the scorer never crashes)."""
        path = tmp_path / "mismatch.pt"
        _save_tiny_checkpoint(path, {f"0x{i}": i for i in range(5)})

        s = GnnScorer.load(checkpoint_path=path, model_factory=tiny_factory)
        assert s.is_loaded
        # Prime on a SMALLER graph than the checkpoint's addr_to_idx.
        feats = torch.randn(3, 4)
        edges = torch.tensor([[0, 1, 2], [1, 2, 0]], dtype=torch.long)
        s.prime(feats, edges)

        # 0x4 → idx 4, but only 3 node scores exist.
        assert s.score("0x4") == pytest.approx(s.default_score)
        assert s.embedding("0x4") is None


class TestTrainingIntegration:
    """The scorer must plug into PPO's `detector_scorer` slot."""

    def test_scorer_callable_signature_matches_training(self) -> None:
        from openabm.constraints import ActionType, ProposedAction, RejectionCode, Verdict
        from openabm.simulator import StepRecord
        from openabm.training import RewardContext, default_reward

        s = make_stub_scorer(default_score=0.8)
        step = StepRecord(
            tick=0,
            agent_address="0xa",
            archetype="mixer_launderer",
            proposal=ProposedAction(
                action_type=ActionType.TRANSFER,
                sender="0xa",
                amount_wei=10**17,
                recipient="0xb",
            ),
            verdict=Verdict(ok=True, code=RejectionCode.OK),
        )
        # Mirror the call pattern in collect_rollout.
        det = s.score(step.agent_address)
        reward = default_reward(step, RewardContext(detector_score=det))
        # Accepted + det=0.8 → 1.0 - 0.5*0.8 = 0.6
        assert reward == pytest.approx(0.6)
