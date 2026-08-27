"""openabm — adversarial agent-based simulation of financial-crime behaviour
on real blockchain state.

The framework couples four layers:

- **World state** (`world_state`, `bitcoin_snapshot`): immutable per-chain
  snapshots (active addresses, net flows, true BTC UTXO balances) built from
  a user-managed Athena/S3 warehouse, or any duck-typed source.
- **Agents** (`agents`): parametrized policy networks (MLP and recurrent
  GRU actor/critic) for eight laundering archetypes, trained with PPO
  (`training`, `training_recurrent`, `reward_shaping`) and behavioural
  cloning (`agents.bc`).
- **Environment** (`simulator`, `constraints`): a validator-gated FSM —
  agents must pass liquidity/gas/KYC/sanctions gates while minimising
  detectability.
- **Measurement** (`fingerprint`, `replay`, `calibration`, `walkforward`,
  `baselines`, `ground_truth`): a 78-dimensional structural fingerprint,
  replay experiments against a registry of documented fincrime events with
  bootstrap confidence intervals, ABC calibration, and temporal
  walk-forward evaluation.

Detector coupling is injectable (`detector.GnnScorer`): any torch model
exposing embeddings and a classifier head can close the co-evolution loop;
a stub scorer keeps every path runnable without one.
"""
