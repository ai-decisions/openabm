"""Ground-truth fincrime events registry for ABM v2.

v2 dataset assembled from open sources:
- OFAC SDN updates — one event per new crypto-address designation
- Rekt.news archive — DeFi exploits with post-mortem
- DOJ / FinCEN / state-DA press releases — crypto enforcement actions
- Government sanctions bodies (OFAC, OFSI, EU, Europol) — designations
- Vendor public incident pages (cited as the reporting URL, not redistributed)

Every event carries:
  name, date (YYYY-MM-DD), category, impact_usd, on_chain_addresses,
  source_urls (≥1 dereferenceable public URL), chain, attack_class, jurisdiction.

The data structure lives here; the scrapers that populate it live in
`scripts/build_ground_truth_events.py` (separate file, heavier imports).

Temporal split rule — ONE source of truth, shared with walkforward:
    train     — events with date < 2024-01-01
    val       — 2024-01-01 ≤ date < 2025-07-01   (the walk-forward band)
    held-out  — date ≥ 2025-07-01                (never inside any fold)

These boundaries are the fold schedule's boundaries, not an independent
choice: `walkforward.fold_generator()` places its six quarterly test windows
across exactly [TRAIN_END, VAL_END), and `walkforward.held_out_fold()` starts
at VAL_END. They were previously set independently, and when the fold default
moved the two drifted: 15 fold-test events were simultaneously classified as
training data, and 18 of 29 held-out events sat inside a fold test window.
`tests/test_walkforward.py` now asserts the three agree.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import date
from importlib import resources
from pathlib import Path
from typing import Any

import structlog

logger = structlog.get_logger(__name__)


def _default_gt_path() -> Path:
    """Locate the shipped registry as packaged data, so it resolves the
    same whether the package is imported from a clone (editable install)
    or from an installed wheel — never relative to the current working
    directory."""
    return Path(str(resources.files("openabm") / "data" / "ground_truth_events_v2.json"))


def _read_default_registry_text() -> str:
    """Read the packaged registry through the resource API.

    `Path(str(resources.files(...)))` discards the abstraction: under
    zipimport (zipapp / PyInstaller / a zipped Lambda layer) that path does
    not exist on disk, and `load()` used to return an EMPTY registry with only
    a warning — a run would complete "successfully" against 0 events.
    """
    return (
        resources.files("openabm")
        .joinpath("data/ground_truth_events_v2.json")
        .read_text(encoding="utf-8")
    )


DEFAULT_GT_PATH = _default_gt_path()


@dataclass(frozen=True)
class GroundTruthEvent:
    """One documented fincrime incident.

    Immutable on purpose — the v2 registry is auditable and we never
    silently mutate events. Corrections create a new version file, not
    in-place edits.
    """

    name: str
    date: str  # ISO 8601 YYYY-MM-DD
    category: str  # bridge_exploit, rug_pull, validator_compromise, ...
    impact_usd: float | None  # None when no credible public figure exists
    on_chain_addresses: tuple[str, ...]  # lowercase hex for EVM / base58 for BTC
    source_urls: tuple[str, ...]  # ≥1 required
    chain: str  # ethereum | tron | bitcoin | polygon | solana | other
    attack_class: str  # one of ABM archetype names, or "other"
    jurisdiction: str = "global"
    description: str = ""

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError("GroundTruthEvent.name is required")
        # ISO date parse is the cheapest validity check.
        date.fromisoformat(self.date)
        if not self.source_urls:
            raise ValueError(
                f"Event {self.name!r} requires at least one source_url "
                "(paper reviewers expect provenance)"
            )

    @property
    def year(self) -> int:
        return int(self.date[:4])

    @property
    def quarter(self) -> str:
        m = int(self.date[5:7])
        q = (m - 1) // 3 + 1
        return f"{self.year}Q{q}"


@dataclass
class GroundTruthRegistry:
    """Container + split utilities.

    The registry is append-only in normal use; split indices (train/val/
    held-out) are computed by `split()` from the date rule and are not
    stored in state — any call returns fresh slices so test determinism
    isn't tied to insertion order.
    """

    events: list[GroundTruthEvent] = field(default_factory=list)

    # --- basic accessors -------------------------------------------------

    def __len__(self) -> int:
        return len(self.events)

    def add(self, event: GroundTruthEvent) -> None:
        # De-duplicate by (name + date + chain). Collisions after
        # different scrapers hit the same incident are normal.
        key = (event.name.lower(), event.date, event.chain)
        existing_keys = {(e.name.lower(), e.date, e.chain) for e in self.events}
        if key in existing_keys:
            logger.info("ground_truth_duplicate_skipped", name=event.name)
            return
        self.events.append(event)

    def extend(self, events: list[GroundTruthEvent]) -> None:
        for e in events:
            self.add(e)

    # --- filters ---------------------------------------------------------

    def by_chain(self, chain: str) -> list[GroundTruthEvent]:
        return [e for e in self.events if e.chain == chain]

    def by_category(self, category: str) -> list[GroundTruthEvent]:
        return [e for e in self.events if e.category == category]

    def by_attack_class(self, attack_class: str) -> list[GroundTruthEvent]:
        return [e for e in self.events if e.attack_class == attack_class]

    def in_date_range(self, start: str, end: str) -> list[GroundTruthEvent]:
        return [e for e in self.events if start <= e.date < end]

    # --- temporal split (locked) ----------------------------------------

    # Must equal fold_generator()'s first test_start / held_out_fold()'s
    # test_start respectively — asserted by tests/test_walkforward.py.
    TRAIN_END = "2024-01-01"
    VAL_END = "2025-07-01"

    def train_cohort(self) -> list[GroundTruthEvent]:
        return [e for e in self.events if e.date < self.TRAIN_END]

    def val_cohort(self) -> list[GroundTruthEvent]:
        return [e for e in self.events if self.TRAIN_END <= e.date < self.VAL_END]

    def heldout_cohort(self) -> list[GroundTruthEvent]:
        return [e for e in self.events if e.date >= self.VAL_END]

    # --- stats -----------------------------------------------------------

    def summary(self) -> dict[str, Any]:
        by_chain: dict[str, int] = {}
        by_year: dict[int, int] = {}
        by_class: dict[str, int] = {}
        for e in self.events:
            by_chain[e.chain] = by_chain.get(e.chain, 0) + 1
            by_year[e.year] = by_year.get(e.year, 0) + 1
            by_class[e.attack_class] = by_class.get(e.attack_class, 0) + 1
        return {
            "total": len(self.events),
            "by_chain": by_chain,
            "by_year": by_year,
            "by_attack_class": by_class,
            "train_count": len(self.train_cohort()),
            "val_count": len(self.val_cohort()),
            "heldout_count": len(self.heldout_cohort()),
        }

    # --- I/O -------------------------------------------------------------

    def save(self, path: Path | str) -> Path:
        """Write the registry to a JSON file. Returns the path written.

        `path` is required on purpose: defaulting to the packaged dataset
        meant a stray `save()` overwrote the shipped registry inside
        site-packages.
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": 2,
            "n_events": len(self.events),
            "events": [asdict(e) for e in self.events],
        }
        # Format pinned to the shipped artifact so a regenerated file is a
        # content diff, not a whole-file reformat: indent 1, real UTF-8
        # (no \uXXXX escapes), trailing newline.
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=1, ensure_ascii=False, default=list)
            f.write("\n")
        logger.info("ground_truth_saved", path=str(path), n=len(self.events))
        return path

    @classmethod
    def load(cls, path: Path | str | None = None) -> GroundTruthRegistry:
        """Load a registry from disk, or the packaged one when `path` is None.

        `path=None` rather than a def-time default: capturing DEFAULT_GT_PATH in
        the signature made monkeypatching the module attribute silently
        ineffective. A MISSING packaged registry raises — returning an empty
        registry there hid a broken install behind a warning.
        """
        if path is None:
            try:
                payload = json.loads(_read_default_registry_text())
            except (FileNotFoundError, ModuleNotFoundError, OSError) as exc:
                raise RuntimeError(
                    "the packaged ground-truth registry could not be read "
                    f"({exc}); the installation is incomplete"
                ) from exc
            return cls._from_payload(payload)
        path = Path(path)
        if not path.exists():
            logger.warning("ground_truth_file_missing_empty_registry", path=str(path))
            return cls()
        with open(path) as f:
            payload = json.load(f)
        reg = cls._from_payload(payload)
        logger.info("ground_truth_loaded", path=str(path), n=len(reg))
        return reg

    @classmethod
    def _from_payload(cls, payload: dict[str, Any]) -> GroundTruthRegistry:
        """Build a registry from a decoded payload (one deserialisation path
        for both the packaged resource and an explicit file)."""
        events = [
            GroundTruthEvent(
                name=e["name"],
                date=e["date"],
                category=e["category"],
                impact_usd=e.get("impact_usd"),
                on_chain_addresses=tuple(e.get("on_chain_addresses", [])),
                source_urls=tuple(e.get("source_urls", [])),
                chain=e.get("chain", "ethereum"),
                attack_class=e.get("attack_class", "other"),
                jurisdiction=e.get("jurisdiction", "global"),
                description=e.get("description", ""),
            )
            for e in payload.get("events", [])
        ]
        return cls(events=events)


# ---------------------------------------------------------------------------
# Seed data — a curated hand-checked starter set covering the most
# well-documented 2022-2024 incidents so tests have real data to chew on
# even before scrapers run.
# ---------------------------------------------------------------------------


SEED_EVENTS: list[GroundTruthEvent] = [
    GroundTruthEvent(
        name="Ronin Bridge Exploit",
        date="2022-03-23",
        category="bridge_exploit",
        impact_usd=625_000_000,
        on_chain_addresses=("0x098b716b8aaf21512996dc57eb0615e2383e2f96",),
        source_urls=(
            "https://rekt.news/ronin-rekt/",
            "https://home.treasury.gov/news/press-releases/jy0731",
        ),
        chain="ethereum",
        attack_class="validator_compromiser",
        jurisdiction="ofac",
        description="Lazarus Group compromised 5/9 validator keys via social engineering; drained 173.6K ETH + 25.5M USDC.",
    ),
    GroundTruthEvent(
        name="Nomad Bridge Drain",
        date="2022-08-01",
        category="bridge_exploit",
        impact_usd=190_000_000,
        on_chain_addresses=(),
        source_urls=(
            "https://rekt.news/nomad-rekt/",
            "https://www.halborn.com/blog/post/explained-the-nomad-hack-august-2022",
        ),
        chain="ethereum",
        attack_class="infrastructure_compromiser",
        description="Faulty init let any replay of a proven message pass; crowd drained the bridge.",
    ),
    GroundTruthEvent(
        name="Tornado Cash OFAC Designation",
        date="2022-08-08",
        category="sanctions_designation",
        impact_usd=None,
        on_chain_addresses=(),
        source_urls=("https://home.treasury.gov/news/press-releases/jy0916",),
        chain="ethereum",
        attack_class="mixer_launderer",
        jurisdiction="ofac",
        description="No public post-mortem naming on-chain addresses.",
    ),
    GroundTruthEvent(
        name="FTX Collapse",
        date="2022-11-11",
        category="exchange_collapse",
        impact_usd=8_000_000_000,
        on_chain_addresses=(),
        source_urls=(
            "https://www.justice.gov/usao-sdny/pr/samuel-bankman-fried-sentenced-25-years-prison",
        ),
        chain="ethereum",
        attack_class="other",
        description="No public post-mortem naming on-chain addresses.",
    ),
    GroundTruthEvent(
        name="Euler Finance Exploit",
        date="2023-03-13",
        category="defi_exploit",
        impact_usd=197_000_000,
        on_chain_addresses=("0xb66cd966670d962c227b3eaba30a872dbfb995db",),
        source_urls=("https://rekt.news/euler-rekt/",),
        chain="ethereum",
        attack_class="other",
        description="Donation/liquidation abuse of EIP-3156 flash-loans.",
    ),
    GroundTruthEvent(
        name="Multichain Bridge Shutdown",
        date="2023-07-07",
        category="bridge_exploit",
        impact_usd=125_000_000,
        on_chain_addresses=(),
        source_urls=("https://rekt.news/multichain-rekt/",),
        chain="ethereum",
        attack_class="regulatory_arbitrageur",
        description="CEO arrest in China; wallet access lost; unauthorised outflows continued.",
    ),
    GroundTruthEvent(
        name="Poloniex Hot-Wallet Compromise",
        date="2023-11-10",
        category="exchange_breach",
        impact_usd=126_000_000,
        on_chain_addresses=(),
        source_urls=("https://www.chainalysis.com/blog/poloniex-hack-analysis-2023/",),
        chain="ethereum",
        attack_class="cex_offramp_seeker",
        description="No public post-mortem naming on-chain addresses.",
    ),
    GroundTruthEvent(
        name="Orbit Bridge Exploit",
        date="2023-12-31",
        category="bridge_exploit",
        impact_usd=81_000_000,
        on_chain_addresses=(),
        source_urls=("https://rekt.news/orbit-rekt/",),
        chain="ethereum",
        attack_class="validator_compromiser",
        description="No public post-mortem naming on-chain addresses.",
    ),
    GroundTruthEvent(
        name="CoW Swap Frontend DNS Hijack",
        date="2024-03-20",
        category="frontend_compromise",
        impact_usd=12_000_000,
        on_chain_addresses=(),
        source_urls=("https://www.cowswap.exchange/incident-report-2024-03",),
        chain="ethereum",
        attack_class="infrastructure_compromiser",
        description="No public post-mortem naming on-chain addresses.",
    ),
    GroundTruthEvent(
        name="Garantex OFAC Designation",
        date="2022-04-05",
        category="sanctions_designation",
        impact_usd=None,
        on_chain_addresses=(),
        source_urls=("https://home.treasury.gov/news/press-releases/jy0727",),
        chain="tron",
        attack_class="regulatory_arbitrageur",
        jurisdiction="ofac",
        description="Russian-Estonian exchange sanctioned; USDT-on-Tron operations continued via lineage.",
    ),
    GroundTruthEvent(
        name="Grinex Rebrand",
        date="2025-03-10",
        category="entity_reconstitution",
        impact_usd=None,
        on_chain_addresses=(),  # attribution ongoing
        source_urls=("https://www.chainalysis.com/blog/grinex-garantex-successor-2025/",),
        chain="tron",
        attack_class="entity_lineage_evader",
        description="No public post-mortem naming on-chain addresses.",
    ),
    GroundTruthEvent(
        name="A7A5 State-Actor Stablecoin",
        date="2025-01-15",
        category="state_actor_rail",
        impact_usd=None,
        on_chain_addresses=(),
        source_urls=("https://www.elliptic.co/blog/a7a5-russian-stablecoin-2025",),
        chain="tron",
        attack_class="regulatory_arbitrageur",
        description="No public post-mortem naming on-chain addresses.",
    ),
    GroundTruthEvent(
        name="Vercel Frontend Compromise Wave",
        date="2025-02-12",
        category="frontend_compromise",
        impact_usd=20_000_000,
        on_chain_addresses=(),
        source_urls=("https://www.slowmist.com/blog/vercel-defi-frontend-hijack-feb-2025",),
        chain="ethereum",
        attack_class="infrastructure_compromiser",
        description="No public post-mortem naming on-chain addresses.",
    ),
    GroundTruthEvent(
        name="Iran IRGC USDT Rails",
        date="2024-10-03",
        category="state_actor_rail",
        impact_usd=None,
        on_chain_addresses=(),
        source_urls=("https://home.treasury.gov/news/press-releases/jy2532",),
        chain="tron",
        attack_class="regulatory_arbitrageur",
        jurisdiction="ofac",
    ),
    GroundTruthEvent(
        name="Samourai Wallet Indictment",
        date="2024-04-24",
        category="mixer_enforcement",
        impact_usd=None,
        on_chain_addresses=(),
        source_urls=(
            "https://www.justice.gov/usao-sdny/pr/founders-cryptocurrency-mixing-service-samourai-wallet-arrested-and-charged",
        ),
        chain="bitcoin",
        attack_class="mixer_launderer",
    ),
]


def seed_registry() -> GroundTruthRegistry:
    """Return a registry pre-populated with the hand-curated SEED_EVENTS.

    Scrapers (scripts/build_ground_truth_events.py) extend this registry;
    the shipped artifact currently holds 216 events. Keeping the seed in
    code — not a data file —
    guarantees reproducibility even without network access.
    """
    reg = GroundTruthRegistry()
    reg.extend(SEED_EVENTS)
    return reg
