# openabm

An adversarial agent-based model of financial-crime behaviour on real
blockchain state. Reinforcement-learned laundering archetypes act inside a
validator-gated simulator, and a structural fingerprint + replay harness
measures how well the simulated behaviour reproduces documented on-chain
incidents.

Built and used in production by [AI DECISIONS](https://aidecisions.ai/).

## Boundary — what is open here, and what is not

This repository is the **framework** (the adversarial harness), not the
result of running it against proprietary data and models:

**Open (this repo):**
- Simulator + validator (`simulator`, `constraints`): a step-wise FSM
  where agents must pass liquidity / gas / KYC / sanctions gates.
- Eight parametrized policy archetypes (`agents`): MLP and recurrent GRU
  actor/critic networks, behavioural cloning from hand-crafted v1 priors.
- PPO training (`training`, `training_recurrent`, `reward_shaping`):
  clipped PPO, per-archetype adaptive entropy, potential-based dense
  reward shaping, entropy-collapse early stop.
- Measurement (`fingerprint`, `replay`, `calibration`, `walkforward`,
  `baselines`): a 78-dimensional structural fingerprint, replay
  experiments with bootstrap confidence intervals, naive-ABC calibration,
  temporal walk-forward folds, and baseline detectors.
- World state (`world_state`, `bitcoin_snapshot`, `observables`,
  `athena_source`): chain snapshots and real edge bundles built from
  **your own** Athena/S3 warehouse behind a duck-typed source interface.
- A public ground-truth registry (`ground_truth`, packaged at
  `openabm/data/…`): 253
  documented fincrime events. Most carry a dereferenceable public source
  URL (government designations, court records, or vendor incident
  reports); 83 bulk OFAC SDN address designations cite the canonical
  public SDN list itself as their source and carry a **sentinel date**
  (`2020-01-01`), not the real designation date — they are address ground
  truth, not temporal signal, and the locked temporal split therefore
  places all of them in the train cohort. Treat the date field as
  meaningful only for the 133 non-bulk events.

**Not open (deliberately):**
- The trained detector (weights + architecture), the assembled label
  store, the graph substrate and emitted embeddings, and the serving
  infrastructure. Those are the *result* of running this framework plus
  proprietary attribution and training work.

The detector coupling is **injectable**, not bundled: `detector.GnnScorer`
takes any torch model exposing `get_embeddings` + `classifier` via a
`model_factory` you supply. Without one it degrades to a neutral stub, so
every path runs — just without detector pressure in the reward.

## No data, no weights

The repository ships **no warehouse data, no label store, and no model
weights**. Snapshots and observables are built from a warehouse you point
the tools at (`OPENABM_CACHE_BUCKET`, `OPENABM_ATHENA_*`); labels come from
a file you supply (`OPENABM_LABELS_PATH`) or from a live OFAC SDN parse.
The one shipped dataset is the public ground-truth event registry, whose
every row carries public source URLs (see the Boundary note above on the
83 bulk OFAC rows and their sentinel date).

## Install

```bash
pip install -e .              # core: numpy + torch + structlog + networkx
pip install -e .[warehouse]   # + boto3 + pyarrow for Athena/S3 snapshots
pip install -e .[dev]         # + pytest + ruff
```

Python ≥ 3.11.

## Quickstart

```python
from openabm.agents import build, list_archetypes
from openabm.simulator import SimConfig, Simulator
from openabm.fingerprint import fingerprint_from_bundle
from openabm.world_state import EthereumSnapshot

# A snapshot you built from your warehouse (or a hand-made one for a demo).
snap = EthereumSnapshot.load("2024-06-01")          # needs OPENABM_CACHE_BUCKET + Athena
sim = Simulator(snapshot=snap, archetype_counts={"mixer_launderer": 4},
                config=SimConfig(seed=0))
bundles = sim.run(duration_days=5)
fp = fingerprint_from_bundle(bundles[0])
```

Runnable modules:

```bash
python scripts/run_ppo_training.py --help
python scripts/smoke_dense_reward.py      # CPU smoke of the training loop
```

## Coupling a detector (optional)

```python
from openabm.detector import GnnScorer

def my_factory(ck: dict):
    model = MyGraphClassifier(**ck["arch"])   # your architecture
    model.load_state_dict(ck["model_state"])
    return model                              # must expose get_embeddings + classifier

scorer = GnnScorer.load("detector.pt", model_factory=my_factory)
scorer.prime(node_features, edge_index)       # one forward pass; O(1) lookups after
```

## Reproducibility

`tests/test_repro_determinism.py` builds the deterministic paths twice from
fixed, wall-clock-free inputs and asserts byte-identical artefacts, then
prints their sha256 (run `pytest -s`) so two independent CI runs can be
compared. Reference values, reproduced on Python 3.11 and 3.12 CI runners:

```
fingerprint        00d3752efa59c74a64c6486d34d6d5c52163a56a8daac615e67c8ef2c1f79658
registry_split     f395a8ee10df882a18edc79f62973317ec58dac22a11f45d1a70d4cdb5ebbe13
walkforward_folds  ef4f9ff2c09bfdff5d914e03f359323b9e0f26a38aab4c2333171a8d079ebf1e
anchor_fingerprint c3c3a56b636c4e914ecec613bb614931880e0f019d4db8624fa3f017156ab828
```

All four are identical on the 3.11 and 3.12 runners — two independent clean
clones on two interpreters.

The PPO training path is legitimately non-deterministic across machines;
its shas are **not** gated. The CPU training smoke
(`scripts/smoke_dense_reward.py`) instead asserts the loop runs with
finite losses and a non-collapsing entropy trace.

## Contributing

Contributions are accepted under the Developer Certificate of Origin
(sign-off line in commits, `git commit -s`). License: Apache-2.0, see
`LICENSE` and `NOTICE`.
