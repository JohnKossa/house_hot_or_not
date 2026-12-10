"""Comparison-graph utilities shared by the design generator and the scheduler."""

from __future__ import annotations

from collections import defaultdict


def adjacency(n: int, edges) -> list[list[int]]:
    adj = [[] for _ in range(n)]
    for i, j in edges:
        adj[i].append(j)
        adj[j].append(i)
    return adj


def components(n: int, edges) -> list[int]:
    """Component id per node (0 = largest)."""
    adj = adjacency(n, edges)
    comp = [-1] * n
    sizes = []
    for s in range(n):
        if comp[s] != -1:
            continue
        cid, stack, size = len(sizes), [s], 0
        comp[s] = cid
        while stack:
            u = stack.pop()
            size += 1
            for v in adj[u]:
                if comp[v] == -1:
                    comp[v] = cid
                    stack.append(v)
        sizes.append(size)
    order = sorted(range(len(sizes)), key=lambda c: -sizes[c])
    rank = {c: r for r, c in enumerate(order)}
    return [rank[c] for c in comp]


def bridges(n: int, edges) -> list[tuple[int, int]]:
    """Edges whose removal disconnects the graph (Tarjan, iterative).
    Parallel edges are never bridges."""
    edges = list(edges)
    mult = defaultdict(int)
    for i, j in edges:
        mult[frozenset((i, j))] += 1
    adj = [[] for _ in range(n)]
    for idx, (i, j) in enumerate(edges):
        adj[i].append((j, idx))
        adj[j].append((i, idx))
    disc, low = [-1] * n, [0] * n
    t, out = 0, []
    for root in range(n):
        if disc[root] != -1:
            continue
        disc[root] = low[root] = t
        t += 1
        stack = [(root, -1, iter(adj[root]))]
        while stack:
            u, pe, it = stack[-1]
            advanced = False
            for v, eidx in it:
                if eidx == pe:
                    continue
                if disc[v] == -1:
                    disc[v] = low[v] = t
                    t += 1
                    stack.append((v, eidx, iter(adj[v])))
                    advanced = True
                    break
                low[u] = min(low[u], disc[v])
            if advanced:
                continue
            stack.pop()
            if stack:
                p = stack[-1][0]
                low[p] = min(low[p], low[u])
                if low[u] > disc[p] and mult[frozenset((p, u))] == 1:
                    out.append((p, u))
    return out
