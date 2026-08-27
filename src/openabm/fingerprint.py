"""Structural fingerprint — the no-LLM replacement for an earlier
Gemini / Claude judge.

Why this module exists:
    LLM-judge methodology, whose "100% coverage" was a lexical artefact: the judge matched
    archetype-name tokens in prose descriptions. Rebuilding the methodology
    on structural representations eliminates the attack surface and makes
    the metric peer-review-defensible (L43 + L44 lessons).

A StructuralFingerprint encodes a fincrime event (real or ABM-forecast) as
a fixed-length float vector plus a small auxiliary dict of non-vectorisable
structure (jurisdiction counts, chain breakdown). Matching happens by
cosine similarity on the vector; the aux dict is used for filtering
(e.g. BTC-only events excluded from an ETH-only comparison).

Feature dimensions (78 floats total):

    motif counts (6):
        triangle, chain-3, star-in-3, star-out-3, fork, funnel
    degree distribution (8):
        mean, median, p90, p99, max_in, max_out, gini, tail_exponent
    temporal signature (12):
        burst_count, burst_peak, interevent_mean, interevent_std,
        periodicity_{1h,1d,1w}, autocorr_1, autocorr_24, weekday_skew,
        weekend_ratio, hour_entropy, seasonality_fft_peak
    entity lineage (14):
        one-hot over 14 entity classes (CEX, DEX, bridge, mixer,
        sanctioned, illicit, contract, eoa, validator, stable, volatile,
        nft, governance, unknown) — per-event counts normalised to fraction
    radius of contamination (6):
        reachable_1hop, reachable_2hop, reachable_3hop,
        branching_factor_mean, depth_max, contamination_gini
    token-flow topology (12):
        fraction_stable, fraction_volatile, fraction_native, fraction_nft,
        fraction_governance, eth_volume_share, btc_volume_share,
        tron_volume_share, max_path_length, distinct_assets_count,
        slippage_path_cum, dust_fraction
    jurisdictional topology (6):
        fraction_ofac_origin, fraction_nonkyc, fraction_eu, fraction_us,
        fraction_asia, fraction_unknown
    meta (14):
        total_volume_usd_log, n_addresses_log, n_tx_log, duration_hours_log,
        chain_count, bridge_count, cex_touches, mixer_touches,
        dormant_fraction, restart_fraction, revert_fraction,
        contract_deploy_count, flash_loan_count, governance_vote_count

All entries bounded to [0, 1] (or log-scaled and clipped) for vector
distance stability. See unit tests for determinism and distinctiveness.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

# Feature vector is fixed-width. If you add a bucket, extend the slot table
# and bump VERSION — Phase 3 calibration and Phase 4 paper fix dimensionality
# to this version.
VERSION = "1.0"

_SLOT_NAMES: tuple[str, ...] = (
    # motif counts (6)
    "motif_triangle",
    "motif_chain3",
    "motif_star_in3",
    "motif_star_out3",
    "motif_fork",
    "motif_funnel",
    # degree distribution (8)
    "deg_mean",
    "deg_median",
    "deg_p90",
    "deg_p99",
    "deg_max_in",
    "deg_max_out",
    "deg_gini",
    "deg_tail_exponent",
    # temporal signature (12)
    "temp_burst_count",
    "temp_burst_peak",
    "temp_interevent_mean",
    "temp_interevent_std",
    "temp_periodicity_1h",
    "temp_periodicity_1d",
    "temp_periodicity_1w",
    "temp_autocorr_1",
    "temp_autocorr_24",
    "temp_weekday_skew",
    "temp_weekend_ratio",
    "temp_hour_entropy",
    # entity lineage fractions (14)
    "lin_cex",
    "lin_dex",
    "lin_bridge",
    "lin_mixer",
    "lin_sanctioned",
    "lin_illicit",
    "lin_contract",
    "lin_eoa",
    "lin_validator",
    "lin_stable",
    "lin_volatile",
    "lin_nft",
    "lin_governance",
    "lin_unknown",
    # radius of contamination (6)
    "rad_1hop",
    "rad_2hop",
    "rad_3hop",
    "rad_branching_mean",
    "rad_depth_max",
    "rad_contamination_gini",
    # token-flow topology (12)
    "flow_stable",
    "flow_volatile",
    "flow_native",
    "flow_nft",
    "flow_governance",
    "flow_eth_share",
    "flow_btc_share",
    "flow_tron_share",
    "flow_max_path",
    "flow_distinct_assets",
    "flow_slippage_cum",
    "flow_dust_fraction",
    # jurisdictional (6)
    "jur_ofac_origin",
    "jur_nonkyc",
    "jur_eu",
    "jur_us",
    "jur_asia",
    "jur_unknown",
    # meta (14)
    "meta_total_volume_usd_log",
    "meta_n_addresses_log",
    "meta_n_tx_log",
    "meta_duration_hours_log",
    "meta_chain_count",
    "meta_bridge_count",
    "meta_cex_touches",
    "meta_mixer_touches",
    "meta_dormant_fraction",
    "meta_restart_fraction",
    "meta_revert_fraction",
    "meta_contract_deploy_count",
    "meta_flash_loan_count",
    "meta_governance_vote_count",
)

FEATURE_DIM = len(_SLOT_NAMES)
_SLOT_INDEX = {name: i for i, name in enumerate(_SLOT_NAMES)}
assert FEATURE_DIM == 78, f"FEATURE_DIM drifted: {FEATURE_DIM}"


# ---------------------------------------------------------------------------
# Public types
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class StructuralFingerprint:
    """Fixed-dim feature vector for an event.

    `vec` is the canonical numeric representation used by matching.
    `aux` holds non-vectorised structure (lists of chains, etc.) for
    filtering and debug output. `label` is an opaque string passed
    through unchanged — e.g. "Ronin hack 2024" or "ABM evolvingmixer_42".
    """

    vec: np.ndarray
    aux: dict[str, Any] = field(default_factory=dict)
    label: str = ""
    version: str = VERSION

    def __post_init__(self) -> None:
        if self.vec.shape != (FEATURE_DIM,):
            raise ValueError(
                f"Fingerprint vector must be shape ({FEATURE_DIM},), got {self.vec.shape}"
            )
        if self.version != VERSION:
            raise ValueError(
                f"Version mismatch: fingerprint {self.version} vs runtime {VERSION}. "
                "Use the migration script before mixing old/new fingerprints."
            )


def cosine_sim(a: StructuralFingerprint, b: StructuralFingerprint) -> float:
    """Cosine similarity on the feature vectors.

    Returns a value in [-1, 1]; typical range in practice is [0, 1] because
    all features are non-negative. Two empty fingerprints return 0 (not NaN)
    — downstream code treats "nothing to compare" as "no match".
    """
    na = np.linalg.norm(a.vec)
    nb = np.linalg.norm(b.vec)
    if na == 0.0 or nb == 0.0:
        return 0.0
    return float(np.dot(a.vec, b.vec) / (na * nb))


def l2_distance(a: StructuralFingerprint, b: StructuralFingerprint) -> float:
    """Euclidean distance — complementary to cosine, sensitive to magnitude
    differences (e.g. event scale)."""
    return float(np.linalg.norm(a.vec - b.vec))


def match_score(a: StructuralFingerprint, b: StructuralFingerprint) -> float:
    """Composite match score in [0, 1].

    Blends cosine similarity (shape agreement) with normalised L2
    proximity (magnitude agreement). Weights chosen so two identical
    events score 1.0 and orthogonal events score near 0.0.
    """
    cs = cosine_sim(a, b)
    # Normalise L2 to (0, 1] via 1 / (1 + d). Small distances dominate.
    ld = 1.0 / (1.0 + l2_distance(a, b))
    return 0.7 * max(cs, 0.0) + 0.3 * ld


# ---------------------------------------------------------------------------
# Builders
# ---------------------------------------------------------------------------


def new_zero_vector() -> np.ndarray:
    """Return a fresh zeroed vector of the right shape/dtype."""
    return np.zeros(FEATURE_DIM, dtype=np.float64)


def set_slot(vec: np.ndarray, name: str, value: float) -> None:
    """Helper for builders — raises if the slot name is unknown."""
    if name not in _SLOT_INDEX:
        raise KeyError(f"Unknown fingerprint slot: {name!r}")
    vec[_SLOT_INDEX[name]] = float(value)


def get_slot(vec: np.ndarray, name: str) -> float:
    """Inverse of `set_slot`. Useful for tests and introspection."""
    if name not in _SLOT_INDEX:
        raise KeyError(f"Unknown fingerprint slot: {name!r}")
    return float(vec[_SLOT_INDEX[name]])


def slot_names() -> tuple[str, ...]:
    """Stable ordered tuple of slot names (frozen by VERSION)."""
    return _SLOT_NAMES


# ---------------------------------------------------------------------------
# Builder from a graph + event metadata
# ---------------------------------------------------------------------------


@dataclass
class EventBundle:
    """Minimal event representation the fingerprint builder consumes.

    Keeping the bundle decoupled from NetworkX (we may move to jraph for
    JAX vmap in Phase 2). For now, the simulator and the ground-truth
    loader both emit `EventBundle` — the fingerprint is a pure function
    of it.

    Fields are optional so partial events still produce valid (but zero-
    filled) fingerprints rather than crashing.
    """

    # Edge list: (src_addr, dst_addr, timestamp_unix, amount_usd, asset_class)
    edges: list[tuple[str, str, int, float, str]] = field(default_factory=list)
    # Per-address entity labels: {addr: one of the 14 lineage classes}
    labels: dict[str, str] = field(default_factory=dict)
    # Per-address chain / jurisdiction tags
    chains: dict[str, str] = field(default_factory=dict)
    jurisdictions: dict[str, str] = field(default_factory=dict)
    # Optional metadata
    total_volume_usd: float = 0.0
    duration_hours: float = 0.0
    chain_count: int = 0
    bridge_count: int = 0
    cex_touches: int = 0
    mixer_touches: int = 0
    contract_deploy_count: int = 0
    flash_loan_count: int = 0


def fingerprint_from_bundle(bundle: EventBundle, label: str = "") -> StructuralFingerprint:
    """Deterministic feature extraction from an EventBundle.

    Determinism is required: Phase 3 calibration replays millions of
    simulations, and two runs of the same bundle must produce bit-identical
    fingerprints. Achieved by:
      - sorted iteration over bundle dicts
      - explicit np.float64 dtype
      - no RNG anywhere in this function

    Implementation is deliberately straightforward Python — JAX vmap is
    applied above this function on the batch dimension, not inside.
    """
    vec = new_zero_vector()
    _fill_motifs(vec, bundle)
    _fill_degree_dist(vec, bundle)
    _fill_temporal(vec, bundle)
    _fill_lineage(vec, bundle)
    _fill_radius(vec, bundle)
    _fill_flow(vec, bundle)
    _fill_jurisdiction(vec, bundle)
    _fill_meta(vec, bundle)

    aux = {
        "chains": sorted({c for c in bundle.chains.values() if c}),
        "n_edges": len(bundle.edges),
        "n_addresses": len(bundle.labels),
    }
    return StructuralFingerprint(vec=vec, aux=aux, label=label)


# ---------------------------------------------------------------------------
# Feature fillers — each mutates `vec` in place.
# ---------------------------------------------------------------------------


def _fill_motifs(vec: np.ndarray, bundle: EventBundle) -> None:
    """Count small graph motifs.

    Phase 1 implementation uses Python loops over a small adjacency dict.
    Phase 2 will replace this with an igraph/scipy sparse call for 100x
    larger events. We only count a minimal set needed for Phase 1 replay.
    """
    # Build adjacency (undirected for triangle, directed for chain).
    adj_out: dict[str, set[str]] = {}
    adj_in: dict[str, set[str]] = {}
    for src, dst, _ts, _amt, _ac in bundle.edges:
        adj_out.setdefault(src, set()).add(dst)
        adj_in.setdefault(dst, set()).add(src)

    nodes = sorted(set(adj_out) | set(adj_in))
    if not nodes:
        return

    # triangle count (undirected): per 3-node tuple, check all three edges exist.
    triangles = 0
    # Bound O(N^3) scan at 200 nodes for perf sanity in Phase 1.
    limit = nodes[:200]
    und = {n: adj_out.get(n, set()) | adj_in.get(n, set()) for n in limit}
    for a in limit:
        for b in list(und[a]):
            if b <= a:
                continue
            # `b` may be a neighbour that's outside `limit` (high-degree
            # bundles hit this when the top-200 are all attackers pointing
            # to fresh sinks). Fall back to the full adj_out/adj_in to keep
            # the triangle count honest but guarded.
            b_neighbours = und.get(b) or (adj_out.get(b, set()) | adj_in.get(b, set()))
            for c in list(b_neighbours):
                if c <= b:
                    continue
                if c in und[a]:
                    triangles += 1
    set_slot(vec, "motif_triangle", _log1p_norm(triangles))

    # 3-chain: a -> b -> c with a != c
    chain3 = 0
    for b in limit:
        for a in adj_in.get(b, ()):  # predecessors
            for c in adj_out.get(b, ()):  # successors
                if a != c:
                    chain3 += 1
    set_slot(vec, "motif_chain3", _log1p_norm(chain3))

    # star-out-3: node with ≥3 distinct successors
    star_out3 = sum(1 for n in limit if len(adj_out.get(n, ())) >= 3)
    set_slot(vec, "motif_star_out3", _log1p_norm(star_out3))

    # star-in-3: node with ≥3 distinct predecessors
    star_in3 = sum(1 for n in limit if len(adj_in.get(n, ())) >= 3)
    set_slot(vec, "motif_star_in3", _log1p_norm(star_in3))

    # fork: node with 2 successors that each have their own successor
    fork = 0
    for n in limit:
        succs = list(adj_out.get(n, ()))[:5]
        n_branches = sum(1 for s in succs if adj_out.get(s))
        if n_branches >= 2:
            fork += 1
    set_slot(vec, "motif_fork", _log1p_norm(fork))

    # funnel: node with 2 predecessors each with their own predecessor
    funnel = 0
    for n in limit:
        preds = list(adj_in.get(n, ()))[:5]
        n_branches = sum(1 for p in preds if adj_in.get(p))
        if n_branches >= 2:
            funnel += 1
    set_slot(vec, "motif_funnel", _log1p_norm(funnel))


def _fill_degree_dist(vec: np.ndarray, bundle: EventBundle) -> None:
    """Degree distribution stats.

    `deg` here counts both in and out, matching Chainalysis-style counting.
    All outputs normalised to [0, 1] except tail_exponent which is clipped
    to [1, 4] / 4.
    """
    out_deg: dict[str, int] = {}
    in_deg: dict[str, int] = {}
    for src, dst, *_ in bundle.edges:
        out_deg[src] = out_deg.get(src, 0) + 1
        in_deg[dst] = in_deg.get(dst, 0) + 1
    if not out_deg and not in_deg:
        return

    degrees = np.array(
        [out_deg.get(n, 0) + in_deg.get(n, 0) for n in set(out_deg) | set(in_deg)],
        dtype=np.float64,
    )
    set_slot(vec, "deg_mean", _log1p_norm(float(degrees.mean())))
    set_slot(vec, "deg_median", _log1p_norm(float(np.median(degrees))))
    set_slot(vec, "deg_p90", _log1p_norm(float(np.percentile(degrees, 90))))
    set_slot(vec, "deg_p99", _log1p_norm(float(np.percentile(degrees, 99))))
    set_slot(vec, "deg_max_in", _log1p_norm(float(max(in_deg.values())) if in_deg else 0.0))
    set_slot(vec, "deg_max_out", _log1p_norm(float(max(out_deg.values())) if out_deg else 0.0))
    set_slot(vec, "deg_gini", _gini(degrees))
    # Crude Hill estimator ceiling at 4, clipped.
    if len(degrees) >= 10 and degrees.max() > 1:
        sorted_desc = np.sort(degrees)[::-1]
        top_k = max(3, len(sorted_desc) // 10)
        x_min = sorted_desc[top_k - 1]
        if x_min > 0:
            hill = 1.0 + top_k / max(1e-9, np.log(sorted_desc[:top_k] / x_min).sum())
        else:
            hill = 2.0
        set_slot(vec, "deg_tail_exponent", min(max(hill, 1.0), 4.0) / 4.0)


def _fill_temporal(vec: np.ndarray, bundle: EventBundle) -> None:
    """Temporal signature: burstiness, periodicity, autocorrelation.

    Uses basic numpy — FFT + Kleinberg-style burst detection deferred to
    Phase 2 when the event bundle's time axis is dense enough to benefit.
    """
    timestamps = sorted([ts for _s, _d, ts, _a, _ac in bundle.edges])
    if len(timestamps) < 2:
        return

    arr = np.array(timestamps, dtype=np.float64)
    gaps = np.diff(arr)
    set_slot(vec, "temp_interevent_mean", _log1p_norm(float(gaps.mean())))
    set_slot(vec, "temp_interevent_std", _log1p_norm(float(gaps.std())))

    # Burstiness via Goh-Barabási index, normalised to [0, 1].
    if gaps.mean() > 0:
        burst_idx = (gaps.std() - gaps.mean()) / (gaps.std() + gaps.mean())
        # burst_idx ∈ [-1, 1]; shift to [0, 1].
        set_slot(vec, "temp_burst_peak", (burst_idx + 1) / 2)

    # Burst count: gaps less than median/2 — simple proxy.
    if gaps.size > 1:
        thresh = np.median(gaps) / 2
        burst_count = int(np.sum(gaps < thresh))
        set_slot(vec, "temp_burst_count", _log1p_norm(burst_count))

    # Periodicity: check autocorrelation at common periods (seconds).
    if len(arr) >= 5:
        set_slot(vec, "temp_autocorr_1", _autocorr_lag(gaps, 1))
        if len(gaps) > 24:
            set_slot(vec, "temp_autocorr_24", _autocorr_lag(gaps, 24))

    # Weekend ratio: fraction of events on Saturday/Sunday UTC.
    import datetime as _dt

    # timezone.utc works on Python 3.9+; the datetime.UTC alias only landed
    # in 3.11 and raises AttributeError on the 3.10 runtimes that managed GPU
    # images still ship. Keeping the older spelling costs nothing, so UP017 is
    # disabled here (and repo-wide in pyproject) rather than "modernised".
    weekday_counts = np.zeros(7, dtype=int)
    hour_counts = np.zeros(24, dtype=int)
    for ts in timestamps:
        d = _dt.datetime.fromtimestamp(ts, tz=_dt.timezone.utc)  # noqa: UP017
        weekday_counts[d.weekday()] += 1
        hour_counts[d.hour] += 1
    total = weekday_counts.sum()
    if total > 0:
        weekend = float(weekday_counts[5] + weekday_counts[6]) / total
        set_slot(vec, "temp_weekend_ratio", weekend)
        # weekday skew: max|freq − uniform|
        expected = total / 7
        skew = float(np.max(np.abs(weekday_counts - expected))) / max(expected, 1)
        set_slot(vec, "temp_weekday_skew", min(skew, 1.0))

    h_total = hour_counts.sum()
    if h_total > 0:
        p = hour_counts / h_total
        p_nonzero = p[p > 0]
        h_entropy = float(-np.sum(p_nonzero * np.log2(p_nonzero)))
        set_slot(vec, "temp_hour_entropy", h_entropy / np.log2(24))


def _fill_lineage(vec: np.ndarray, bundle: EventBundle) -> None:
    """Entity lineage: per-class address count as fraction of total."""
    if not bundle.labels:
        return

    classes = {
        "cex": "lin_cex",
        "dex": "lin_dex",
        "bridge": "lin_bridge",
        "mixer": "lin_mixer",
        "sanctioned": "lin_sanctioned",
        "illicit": "lin_illicit",
        "contract": "lin_contract",
        "eoa": "lin_eoa",
        "validator": "lin_validator",
        "stable": "lin_stable",
        "volatile": "lin_volatile",
        "nft": "lin_nft",
        "governance": "lin_governance",
        "unknown": "lin_unknown",
    }
    total = len(bundle.labels)
    counts = {cls: 0 for cls in classes}
    for v in bundle.labels.values():
        if v in counts:
            counts[v] += 1
        else:
            counts["unknown"] += 1
    for cls, slot in classes.items():
        set_slot(vec, slot, counts[cls] / total)


def _fill_radius(vec: np.ndarray, bundle: EventBundle) -> None:
    """Radius of contamination via BFS from the first labelled sanctioned
    or illicit node, or the first node with highest out-degree if none.

    Phase 1 keeps this simple — Phase 2 will use networkx.bfs on a larger
    graph. Depth-max clipped to 6 hops.
    """
    adj: dict[str, set[str]] = {}
    for src, dst, *_ in bundle.edges:
        adj.setdefault(src, set()).add(dst)
    if not adj:
        return

    # Choose start: first sanctioned, else highest out-degree.
    start = None
    for addr, cls in bundle.labels.items():
        if cls in ("sanctioned", "illicit"):
            start = addr
            break
    if start is None:
        start = max(adj, key=lambda k: len(adj[k]))

    levels: list[set[str]] = [{start}]
    seen: set[str] = {start}
    for _ in range(6):
        frontier = set()
        for n in levels[-1]:
            frontier.update(adj.get(n, set()) - seen)
        if not frontier:
            break
        levels.append(frontier)
        seen.update(frontier)

    def _level_size(k: int) -> int:
        return len(levels[k]) if k < len(levels) else 0

    set_slot(vec, "rad_1hop", _log1p_norm(_level_size(1)))
    set_slot(vec, "rad_2hop", _log1p_norm(_level_size(2)))
    set_slot(vec, "rad_3hop", _log1p_norm(_level_size(3)))
    set_slot(vec, "rad_depth_max", len(levels) / 6.0)

    if len(levels) > 1:
        branch_sizes = [len(levels[i]) / max(1, len(levels[i - 1])) for i in range(1, len(levels))]
        set_slot(vec, "rad_branching_mean", min(float(np.mean(branch_sizes)) / 10.0, 1.0))
        level_sizes = np.array([len(lv) for lv in levels], dtype=np.float64)
        set_slot(vec, "rad_contamination_gini", _gini(level_sizes))


def _fill_flow(vec: np.ndarray, bundle: EventBundle) -> None:
    """Token flow topology: share of volume per asset class + chain."""
    asset_counts: dict[str, float] = {}
    for _s, _d, _ts, amt, ac in bundle.edges:
        asset_counts[ac] = asset_counts.get(ac, 0.0) + float(amt)
    total = sum(asset_counts.values())
    if total <= 0:
        return

    fractions = {k: v / total for k, v in asset_counts.items()}
    # Map canonical asset_class labels → slots. Unknown classes silently
    # fall through into "flow_volatile" as a default.
    mapping = {
        "stable": "flow_stable",
        "volatile": "flow_volatile",
        "native": "flow_native",
        "nft": "flow_nft",
        "governance": "flow_governance",
    }
    for k, slot in mapping.items():
        set_slot(vec, slot, fractions.get(k, 0.0))

    # Chain shares from bundle.chains.
    chain_vol: dict[str, float] = {}
    for src, _d, _ts, amt, _ac in bundle.edges:
        chain = bundle.chains.get(src, "unknown")
        chain_vol[chain] = chain_vol.get(chain, 0.0) + float(amt)
    chain_total = sum(chain_vol.values())
    if chain_total > 0:
        set_slot(vec, "flow_eth_share", chain_vol.get("ethereum", 0.0) / chain_total)
        set_slot(vec, "flow_btc_share", chain_vol.get("bitcoin", 0.0) / chain_total)
        set_slot(vec, "flow_tron_share", chain_vol.get("tron", 0.0) / chain_total)

    set_slot(vec, "flow_distinct_assets", min(len(asset_counts) / 10.0, 1.0))


def _fill_jurisdiction(vec: np.ndarray, bundle: EventBundle) -> None:
    if not bundle.jurisdictions:
        return
    buckets = {"ofac": "jur_ofac_origin", "eu": "jur_eu", "us": "jur_us", "asia": "jur_asia"}
    counts = {b: 0 for b in buckets}
    unknown = 0
    nonkyc = 0
    total = len(bundle.jurisdictions)
    for j in bundle.jurisdictions.values():
        if j in counts:
            counts[j] += 1
        elif j == "nonkyc":
            nonkyc += 1
        else:
            unknown += 1
    for k, slot in buckets.items():
        set_slot(vec, slot, counts[k] / total)
    set_slot(vec, "jur_nonkyc", nonkyc / total)
    set_slot(vec, "jur_unknown", unknown / total)


def _fill_meta(vec: np.ndarray, bundle: EventBundle) -> None:
    """Scalar metadata, mostly log-scaled."""
    if bundle.total_volume_usd > 0:
        set_slot(
            vec, "meta_total_volume_usd_log", min(np.log1p(bundle.total_volume_usd) / 25.0, 1.0)
        )
    if bundle.labels:
        set_slot(vec, "meta_n_addresses_log", min(np.log1p(len(bundle.labels)) / 20.0, 1.0))
    if bundle.edges:
        set_slot(vec, "meta_n_tx_log", min(np.log1p(len(bundle.edges)) / 20.0, 1.0))
    if bundle.duration_hours > 0:
        set_slot(vec, "meta_duration_hours_log", min(np.log1p(bundle.duration_hours) / 10.0, 1.0))
    set_slot(vec, "meta_chain_count", min(bundle.chain_count / 5.0, 1.0))
    set_slot(vec, "meta_bridge_count", min(bundle.bridge_count / 5.0, 1.0))
    set_slot(vec, "meta_cex_touches", _log1p_norm(bundle.cex_touches))
    set_slot(vec, "meta_mixer_touches", _log1p_norm(bundle.mixer_touches))
    set_slot(vec, "meta_contract_deploy_count", _log1p_norm(bundle.contract_deploy_count))
    set_slot(vec, "meta_flash_loan_count", _log1p_norm(bundle.flash_loan_count))


# ---------------------------------------------------------------------------
# Math helpers
# ---------------------------------------------------------------------------


def _log1p_norm(x: float) -> float:
    """Map a non-negative count onto [0, 1] via log1p / log(1 + 10^6)."""
    if x < 0:
        return 0.0
    return min(float(np.log1p(x)) / np.log1p(10**6), 1.0)


def _gini(arr: np.ndarray) -> float:
    """Gini coefficient of a non-negative array. Returns 0 for empty/zero
    arrays."""
    if arr.size == 0 or arr.sum() == 0:
        return 0.0
    sorted_arr = np.sort(arr.astype(np.float64))
    n = sorted_arr.size
    index = np.arange(1, n + 1, dtype=np.float64)
    g = (2 * np.sum(index * sorted_arr) - (n + 1) * sorted_arr.sum()) / (n * sorted_arr.sum())
    return float(min(max(g, 0.0), 1.0))


def _autocorr_lag(x: np.ndarray, lag: int) -> float:
    """Autocorrelation at `lag`, normalised to [0, 1] by |ρ| clamp."""
    if x.size <= lag:
        return 0.0
    x0 = x[:-lag] - x[:-lag].mean()
    xl = x[lag:] - x[lag:].mean()
    denom = np.sqrt((x0**2).sum() * (xl**2).sum())
    if denom == 0.0:
        return 0.0
    r = float((x0 * xl).sum() / denom)
    return min(max(abs(r), 0.0), 1.0)
