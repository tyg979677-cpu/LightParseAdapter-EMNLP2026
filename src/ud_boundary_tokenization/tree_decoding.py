from __future__ import annotations

import math


NEG_INF = -1e12


def find_cycle(parents: list[int]) -> list[int] | None:
    n = len(parents)
    for start in range(1, n):
        seen_at: dict[int, int] = {}
        node = start
        while node != 0 and node not in seen_at:
            seen_at[node] = len(seen_at)
            node = parents[node]
            if node < 0 or node >= n:
                break
        if node in seen_at:
            cycle_nodes = [candidate for candidate, pos in seen_at.items() if pos >= seen_at[node]]
            if cycle_nodes:
                return cycle_nodes
    return None


def _chu_liu_edmonds(weights: list[list[float]], root: int = 0) -> list[int]:
    n = len(weights)
    parents = [-1] * n
    for dep in range(n):
        if dep == root:
            continue
        best_head = max(range(n), key=lambda head: weights[head][dep])
        parents[dep] = best_head

    cycle = find_cycle(parents)
    if cycle is None:
        return parents

    cycle_set = set(cycle)
    outside = [node for node in range(n) if node not in cycle_set]
    cycle_idx = len(outside)
    old_to_new = {node: idx for idx, node in enumerate(outside)}
    for node in cycle:
        old_to_new[node] = cycle_idx
    new_to_old = {idx: node for node, idx in old_to_new.items() if idx != cycle_idx}
    new_n = len(outside) + 1
    new_root = old_to_new[root]
    new_weights = [[NEG_INF for _ in range(new_n)] for _ in range(new_n)]
    enter_choice: dict[int, int] = {}
    exit_choice: dict[int, int] = {}

    for head in outside:
        for dep in outside:
            if head != dep:
                new_weights[old_to_new[head]][old_to_new[dep]] = weights[head][dep]

    for head in outside:
        best_dep = max(cycle, key=lambda dep: weights[head][dep] - weights[parents[dep]][dep])
        new_weights[old_to_new[head]][cycle_idx] = weights[head][best_dep] - weights[parents[best_dep]][best_dep]
        enter_choice[old_to_new[head]] = best_dep

    for dep in outside:
        best_head = max(cycle, key=lambda head: weights[head][dep])
        new_weights[cycle_idx][old_to_new[dep]] = weights[best_head][dep]
        exit_choice[old_to_new[dep]] = best_head

    new_parents = _chu_liu_edmonds(new_weights, root=new_root)
    expanded = parents[:]

    for new_dep, new_head in enumerate(new_parents):
        if new_dep == new_root:
            continue
        if new_dep == cycle_idx:
            if new_head == -1:
                continue
            entering_head = new_to_old[new_head]
            entering_dep = enter_choice[new_head]
            expanded[entering_dep] = entering_head
        else:
            dep = new_to_old[new_dep]
            if new_head == cycle_idx:
                expanded[dep] = exit_choice[new_dep]
            else:
                expanded[dep] = new_to_old[new_head]
    expanded[root] = -1
    return expanded


def mst_heads(score_by_dep: list[list[float]], single_root: bool = True) -> list[int]:
    """Decode maximum spanning dependency heads.

    Args:
        score_by_dep: A list with one row per non-root token. Row i contains
            scores for heads 0..n, where token i has node id i + 1.
        single_root: If true, searches over the best token attached to root and
            prevents other tokens from attaching to root.

    Returns:
        Head ids in UD convention, one per token. Root head is 0.
    """
    n = len(score_by_dep)
    if n == 0:
        return []

    def build_weights(forced_root_dep: int | None = None) -> list[list[float]]:
        weights = [[NEG_INF for _ in range(n + 1)] for _ in range(n + 1)]
        for dep_node in range(1, n + 1):
            dep_idx = dep_node - 1
            for head_node in range(n + 1):
                if head_node == dep_node:
                    continue
                score = score_by_dep[dep_idx][head_node]
                if forced_root_dep is not None:
                    if dep_node == forced_root_dep:
                        score = score if head_node == 0 else NEG_INF
                    elif head_node == 0:
                        score = NEG_INF
                weights[head_node][dep_node] = score
        return weights

    if not single_root:
        parents = _chu_liu_edmonds(build_weights(), root=0)
        return parents[1:]

    best_parents: list[int] | None = None
    best_score = -math.inf
    for root_dep in range(1, n + 1):
        weights = build_weights(forced_root_dep=root_dep)
        parents = _chu_liu_edmonds(weights, root=0)
        if any(parent < 0 for parent in parents[1:]):
            continue
        score = sum(weights[parents[dep]][dep] for dep in range(1, n + 1))
        if score > best_score:
            best_score = score
            best_parents = parents
    if best_parents is None:
        best_parents = _chu_liu_edmonds(build_weights(), root=0)
    return best_parents[1:]
