"""Repo-specific sanitize-gate overrides for openabm (plain data, no logic).

The ground-truth registry legitimately contains the English word "founder"
in public incident names/descriptions ("BTC-e / WEX Founder Indictment",
"Tornado Cash co-founder"); the founder-marker pattern targets internal
process markers, so these two files are exempt from that single pattern
(every other pattern still applies to them).
"""

PATTERN_EXEMPT = {
    "founder-marker": {
        "src/openabm/data/ground_truth_events_v2.json",
        "scripts/build_ground_truth_events.py",
    },
}
