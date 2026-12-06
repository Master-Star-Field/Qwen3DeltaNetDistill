"""Synthetic memory episodes with distinct keys, shuffled queries and masked labels."""

import random

import torch

VOCAB = 128
QUERY = 126
SWAP = 127


def episode(task: str, size: int, changes: int, rng: random.Random):
    keys = rng.sample(range(48), size)
    values = rng.sample(range(48, 96), size)
    facts = dict(zip(keys, values, strict=True))
    queries = keys.copy()
    rng.shuffle(queries)
    if task == "graph":
        nodes = rng.sample(range(96), size * (changes + 1))
        chains = [nodes[i : i + changes + 1] for i in range(0, len(nodes), changes + 1)]
        edges = [edge for chain in chains for edge in zip(chain, chain[1:], strict=False)]
        rng.shuffle(edges)
        facts = {chain[0]: chain[-1] for chain in chains}
        queries = list(facts)
        rng.shuffle(queries)
    else:
        edges = list(facts.items())
    tokens = [token for edge in edges for token in edge]
    if task == "overwrite":
        changed = rng.sample(keys, changes)
        new_values = [facts[key] for key in changed]
        new_values = new_values[1:] + new_values[:1]
        for key, value in zip(changed, new_values, strict=True):
            facts[key] = value
            tokens.extend((key, value))
    if task == "swaps":
        for _ in range(changes):
            a, b = rng.sample(keys, 2)
            tokens.extend((SWAP, a, b))
            facts[a], facts[b] = facts[b], facts[a]
    tokens.append(QUERY)
    indices = list(range(len(tokens), len(tokens) + 2 * len(queries), 2))
    tokens.extend(token for key in queries for token in (key, QUERY))
    return tokens, indices, [facts[key] for key in queries]


def batch(task, size, changes, count, rng, device):
    tokens, positions, targets = zip(
        *(episode(task, size, changes, rng) for _ in range(count)), strict=True
    )
    return tuple(torch.tensor(x, device=device) for x in (tokens, positions, targets))
