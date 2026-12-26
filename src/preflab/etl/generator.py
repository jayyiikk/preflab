from __future__ import annotations

import hashlib
import random
from pathlib import Path
from typing import Any

import pandas as pd

DOMAINS = ["coding", "sql", "system_design", "reasoning", "summarization"]

TEMPLATES = {
    "coding": [
        "Implement a thread-safe LRU cache in Python with O(1) lookup for service #{i}.",
        "Write an async retry decorator with exponential backoff and jitter for worker #{i}.",
        "Refactor this recursive parser into an iterative stack machine for module #{i}.",
    ],
    "sql": [
        "Write a PostgreSQL window function query for 30-day rolling retention on cohort #{i}.",
        "Optimize a slow join on 50M ledger rows using composite indexing for tenant #{i}.",
        "Compute median order latency per region using percentile_cont for report #{i}.",
    ],
    "system_design": [
        "Design a multi-region rate limiter with Redis sharding and failover for cluster #{i}.",
        "Compare CQRS with event sourcing vs modular monolith for ledger service #{i}.",
        "Architect a zero-downtime schema migration for a 400GB table in service #{i}.",
    ],
    "reasoning": [
        "Derive Bayes theorem and apply it to sequential A/B test stopping for experiment #{i}.",
        "Explain MVCC snapshot isolation vs serializable isolation write-skew for case #{i}.",
        "Prove expected O(n log n) runtime for randomized quicksort in problem #{i}.",
    ],
    "summarization": [
        "Summarize the root cause and remediation steps of incident #{i} concisely.",
        "Distill the SLA latency tradeoffs from architecture RFC #{i} into 3 bullets.",
        "Extract key risk factors and mitigation owners from compliance review #{i}.",
    ],
}

GOOD_CONCISE = (
    "Direct, technically accurate solution with clear edge-case handling, complexity bounds, "
    "and concrete verification steps for {domain} task #{i}."
)
GOOD_VERBOSE = (
    "Certainly! Let us dive deeply into a comprehensive, holistic, multi-faceted exploration of "
    "{domain} task #{i}. First, it is crucial to note that modern systems require careful thought. "
    "Here is the accurate solution with complexity bounds, concrete verification steps, and thorough "
    "background commentary explaining every single concept at great length for completeness."
)
WEAK_CONCISE = (
    "Maybe just try a simple loop or add a cache for {domain} task #{i}; it should probably work fine."
)


def generate_synthetic_dataset(
    n_base: int = 420,
    seed: int = 42,
    out_jsonl: Path | None = None,
) -> pd.DataFrame:
    """Generate a ~500-row preference dataset with realistic injected defects:
    - 5% schema/empty/identical corruption
    - ~12% exact & semantic near-duplicates
    - Strong judge verbosity bias (prefers padded verbose answers)
    - Strong judge position bias (favors position A ~72% of the time)
    - 8% mislabeled / flipped preference pairs
    """
    rng = random.Random(seed)
    rows: list[dict[str, Any]] = []

    for i in range(1, n_base + 1):
        domain = DOMAINS[i % len(DOMAINS)]
        prompt = rng.choice(TEMPLATES[domain]).format(i=i)

        # Inject verbosity bias on 75% of clean rows
        chosen = GOOD_VERBOSE.format(domain=domain, i=i) if rng.random() < 0.72 else GOOD_CONCISE.format(domain=domain, i=i)
        rejected = WEAK_CONCISE.format(domain=domain, i=i)

        # Inject 8% label flips (bad answer labeled as chosen)
        is_flipped = rng.random() < 0.08
        if is_flipped:
            chosen, rejected = rejected, chosen

        # Inject position bias: judge overwhelmingly picked position A
        pos = "A" if rng.random() < 0.74 else "B"
        swapped_agree = False if (pos == "A" and rng.random() < 0.28) else True

        rows.append(
            {
                "record_id": f"pref-{i:04d}",
                "prompt": prompt,
                "chosen": chosen,
                "rejected": rejected,
                "domain": domain,
                "judge_model": "judge-v1",
                "chosen_position": pos,
                "swapped_agreement": swapped_agree,
                "injected_flip": is_flipped,
            }
        )

    # Inject 20 corrupted rows (empty / identical pairs)
    for k in range(10):
        rows.append(
            {
                "record_id": f"bad-empty-{k}",
                "prompt": f"Broken prompt {k}",
                "chosen": "",
                "rejected": "Some answer",
                "domain": "coding",
                "judge_model": "judge-v1",
                "chosen_position": "A",
                "swapped_agreement": False,
                "injected_flip": False,
            }
        )
        rows.append(
            {
                "record_id": f"bad-ident-{k}",
                "prompt": f"Identical pair prompt {k}",
                "chosen": "Exact same answer",
                "rejected": "Exact same answer",
                "domain": "sql",
                "judge_model": "judge-v1",
                "chosen_position": "A",
                "swapped_agreement": False,
                "injected_flip": False,
            }
        )

    # Inject 30 exact duplicates + 30 near-duplicate paraphrases
    for k in range(30):
        src = dict(rows[k])
        src["record_id"] = f"exact-dup-{k}"
        rows.append(src)

        near = dict(rows[k + 30])
        near["record_id"] = f"near-dup-{k}"
        near["prompt"] = near["prompt"] + " Please provide details."
        rows.append(near)

    df = pd.DataFrame(rows)
    if out_jsonl is not None:
        out_jsonl.parent.mkdir(parents=True, exist_ok=True)
        df.to_json(out_jsonl, orient="records", lines=True)
    return df


def stable_prompt_hash(text: str) -> str:
    return hashlib.sha256(" ".join(text.lower().split()).encode("utf-8")).hexdigest()[:16]
