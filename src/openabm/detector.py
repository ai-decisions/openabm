"""GNN detector scorer — wraps a user-supplied graph classifier checkpoint.

Purpose:
    PPO training's `default_reward` reduces accepted-action reward by
    `λ · detector_score`. If detector_score is always 0 (skeleton), the
    agent only learns to pass the validator — trivial behaviour. With a
    real detector in the reward loop, the agent has to simultaneously
    pass the validator AND look un-suspicious to the GNN. That is the
    actual co-evolution pressure.

The trained detector itself is NOT part of this repository (see README
"Boundary") — the coupling is injectable instead:

- `GnnScorer.load(checkpoint_path, model_factory=...)` accepts any torch
  checkpoint plus a factory that builds a model from it. The model must
  expose `get_embeddings(features, edge_index)` (penultimate embeddings)
  and `classifier(embeddings)` (logits); `addr_to_idx` in the checkpoint
  maps address → node row.
- The scorer caches a single inference pass over the whole graph per
  epoch — per-address score is O(1) lookup after that.

Fallback behaviour:
- When the checkpoint, the factory, or feature/edge tensors are missing
  (CI, tests), falls back to a neutral-score stub so nothing downstream
  crashes. Emits a warning so it's visible in logs.
"""

from __future__ import annotations

import pickle
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import structlog
import torch

logger = structlog.get_logger(__name__)

# Builds a model from a loaded checkpoint dict. The returned module must
# expose get_embeddings(features, edge_index) and classifier(embeddings).
ModelFactory = Callable[[dict], Any]


@dataclass
class GnnScorer:
    """Wraps a user-supplied graph classifier for per-address scoring.

    Usage:
        scorer = GnnScorer.load("my_detector.pt", model_factory=my_factory)
        train(policy, snap, ..., detector_scorer=scorer.score)

    Thread-safety: not required for single-process PPO. A parallel
    variant for ablations wraps this with a lock or runs N copies.
    """

    checkpoint_path: Path | None = None
    device: str = "cpu"
    model_factory: ModelFactory | None = None
    _model: Any = None  # user-supplied classifier after load()
    _addr_to_idx: dict[str, int] = field(default_factory=dict)
    _node_scores: np.ndarray | None = None  # cached inference output
    _node_embeddings: np.ndarray | None = None  # cached penultimate embeddings (N, hidden)

    # Default score returned when address is unknown or model is missing.
    # 0.5 (uncertain) keeps reward loop balanced.
    default_score: float = 0.5

    # --- construction -----------------------------------------------------

    @classmethod
    def load(
        cls,
        checkpoint_path: str | Path | None = None,
        device: str = "cpu",
        model_factory: ModelFactory | None = None,
    ) -> GnnScorer:
        """Try to load the checkpoint; fall back to a dummy scorer on failure.

        Callers get a usable object either way. `is_loaded` reports real
        vs fallback so tests can assert mode explicitly. Without a
        `model_factory` (this repo ships no trained detector) the scorer
        is always the stub.
        """
        scorer = cls(
            checkpoint_path=Path(checkpoint_path) if checkpoint_path else None,
            device=device,
            model_factory=model_factory,
        )
        try:
            scorer._load_checkpoint()
        except (FileNotFoundError, ValueError, TypeError, KeyError) as exc:
            # Expected "no detector supplied" cases: no factory, no checkpoint
            # path, wrong shape. These legitimately degrade to the neutral stub.
            logger.warning(
                "gnn_scorer_load_failed_fallback_to_stub",
                checkpoint=str(scorer.checkpoint_path),
                error=str(exc),
            )
        except pickle.UnpicklingError as exc:
            # A checkpoint that EXISTS but cannot be deserialised under
            # weights_only=True is a configuration error, not "no detector":
            # degrading to a constant 0.5 scorer would silently remove all
            # detector pressure from the reward loop.
            raise RuntimeError(
                f"checkpoint {scorer.checkpoint_path} could not be loaded with "
                f"weights_only=True ({exc}). It contains non-tensor objects; "
                "allow them explicitly via torch.serialization.add_safe_globals("
                "[...]) after reviewing the file, or re-save it with tensors only."
            ) from exc
        return scorer

    def _load_checkpoint(self) -> None:
        """Load the model weights and the addr_to_idx mapping via the factory.

        Raises on any failure; callers should catch and degrade gracefully.
        """
        if self.model_factory is None:
            raise ValueError(
                "no model_factory supplied — this repository ships no trained "
                "detector (see README Boundary); provide a factory that builds "
                "your model from the checkpoint dict"
            )
        if self.checkpoint_path is None or not self.checkpoint_path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {self.checkpoint_path}")

        # weights_only=True: a checkpoint is untrusted input for a published
        # library; the scorer only needs tensors and plain containers.
        ck = torch.load(self.checkpoint_path, map_location=self.device, weights_only=True)
        if "addr_to_idx" not in ck:
            raise KeyError("Checkpoint missing required key: addr_to_idx")

        model = self.model_factory(ck)
        for attr in ("get_embeddings", "classifier"):
            if not hasattr(model, attr):
                raise TypeError(f"model_factory result lacks required attribute {attr!r}")
        if hasattr(model, "eval"):
            model.eval()
        self._model = model.to(self.device) if hasattr(model, "to") else model
        self._addr_to_idx = ck["addr_to_idx"]
        logger.info(
            "gnn_scorer_loaded",
            checkpoint=str(self.checkpoint_path),
            n_addresses=len(self._addr_to_idx),
        )

    # --- caching ----------------------------------------------------------

    def prime(self, node_features: torch.Tensor, edge_index: torch.Tensor) -> None:
        """One full forward pass — populates per-node cached scores AND
        penultimate embeddings.

        After prime(), both `.score(addr)` and `.embedding(addr)` are O(1).
        Call this once per PPO rollout if the graph changes between rollouts;
        call once per training job (or once at API startup) if it doesn't.

        Skeleton sidetrack: when model is not loaded, this is a no-op so
        downstream code can call it unconditionally.
        """
        if self._model is None:
            return
        features = node_features.to(self.device)
        edges = edge_index.to(self.device)
        with torch.no_grad():
            # Penultimate embeddings — used by any downstream
            # behavioural-neighbour search.
            embeddings = self._model.get_embeddings(features, edges)
            self._node_embeddings = embeddings.cpu().numpy()
            # Classifier head on the same embeddings — cheaper than a second
            # full forward pass. A binary detector has out_channels=2
            # (human, agent); score = P(agent).
            logits = self._model.classifier(embeddings)
            probs = torch.softmax(logits, dim=-1)
            agent_probs = probs[:, 1] if probs.shape[1] >= 2 else probs.max(dim=-1).values
            self._node_scores = agent_probs.cpu().numpy()
        logger.info(
            "gnn_scorer_primed",
            n_scored=self._node_scores.shape[0],
            embedding_dim=self._node_embeddings.shape[1],
        )

    # --- public API -------------------------------------------------------

    @property
    def is_loaded(self) -> bool:
        """True iff a real checkpoint was loaded. Tests assert this."""
        return self._model is not None

    def score(self, address: str) -> float:
        """Return anomaly probability for `address` in [0, 1].

        Lookup path:
          1. If not loaded → default_score (keeps reward loop balanced).
          2. If address unknown → default_score (Phase 4 follow-up:
             compute features on the fly).
          3. If primed cache available → use it.
          4. Else return default (unprimed — caller should prime first,
             but we don't crash).
        """
        if not self.is_loaded:
            return self.default_score
        idx = self._addr_to_idx.get(address.lower() if isinstance(address, str) else address)
        if idx is None:
            return self.default_score
        if self._node_scores is None:
            return self.default_score
        if not 0 <= idx < self._node_scores.shape[0]:
            # Checkpoint mapping and primed graph disagree (e.g. prime() ran on
            # a smaller graph than the checkpoint was trained on). Negative
            # indices are rejected too: numpy would happily wrap around and
            # return a DIFFERENT node's score, which is worse than an error.
            logger.warning(
                "gnn_scorer_index_out_of_range", address=address, idx=idx,
                n_scored=int(self._node_scores.shape[0]),
            )
            return self.default_score
        return float(self._node_scores[idx])

    # --- convenience ------------------------------------------------------

    def score_many(self, addresses: list[str]) -> np.ndarray:
        return np.array([self.score(a) for a in addresses], dtype=np.float64)

    # --- embedding API ---------------------------------------------------

    @property
    def embedding_dim(self) -> int | None:
        """Hidden dimensionality after prime(); None before."""
        if self._node_embeddings is None:
            return None
        return int(self._node_embeddings.shape[1])

    @property
    def n_addresses(self) -> int:
        """Number of addresses in the loaded addr_to_idx mapping."""
        return len(self._addr_to_idx)

    @property
    def addr_to_idx(self) -> dict[str, int]:
        """Expose the address → row index mapping (read-only in spirit)."""
        return self._addr_to_idx

    @property
    def node_embeddings(self) -> np.ndarray | None:
        """Return the full (N, hidden) embedding matrix after prime().

        None before prime() or on the stub scorer. Similarity-search callers
        take a view of this array to do cosine similarity.
        """
        return self._node_embeddings

    def embedding(self, address: str) -> np.ndarray | None:
        """Single-address penultimate embedding, or None when unknown."""
        if self._node_embeddings is None:
            return None
        idx = self._addr_to_idx.get(address.lower() if isinstance(address, str) else address)
        if idx is None or not 0 <= idx < self._node_embeddings.shape[0]:
            return None
        return self._node_embeddings[idx]

    def __call__(self, address: str) -> float:
        """Allow passing the scorer as a callable directly into PPO."""
        return self.score(address)


# ---------------------------------------------------------------------------
# Stub factory — explicit opt-out of real checkpoint loading.
# ---------------------------------------------------------------------------


def make_stub_scorer(default_score: float = 0.5) -> GnnScorer:
    """Return a scorer that always reports `default_score` without loading
    anything. Useful for CI tests and smoke runs."""
    return GnnScorer(
        checkpoint_path=None,
        default_score=default_score,
    )
