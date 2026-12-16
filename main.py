"""Multi-source shortest paths over up to 32 directed road maps.

Each map gets one Dijkstra run seeded with all its hubs at distance 0
(weights are non-negative, zero included, so Dijkstra is exact).
Speed comes from packing: an edge is one int (v << 20 | w, since
w <= 10^6 < 2^20) and a heap entry is one int (dist << 13 | node,
since nodes number under 5000 < 2^13), so the hot loops move plain
ints instead of tuples.  Self-loops can never shorten a path and are
dropped while building the adjacency lists.  The answer per map is
the reachable-node count and the sum of their distances, accumulated
as each node is settled.
"""
import os
from heapq import heappop, heappush, heapify


def solve_map(toks, i):
    n, m, s = toks[i], toks[i + 1], toks[i + 2]
    i += 3
    hubs = toks[i:i + s]
    i += s
    adj = [[] for _ in range(n)]
    for _ in range(m):
        u, v, w = toks[i], toks[i + 1], toks[i + 2]
        i += 3
        if u != v:
            adj[u].append(v << 20 | w)
    inf = 1 << 62
    dist = [inf] * n
    heap = []
    for h in hubs:
        dist[h] = 0
        heap.append(h)
    heapify(heap)
    done = bytearray(n)
    count = 0
    total = 0
    while heap:
        key = heappop(heap)
        u = key & 8191
        if done[u]:
            continue
        done[u] = 1
        d = key >> 13
        count += 1
        total += d
        for e in adj[u]:
            v = e >> 20
            if done[v]:
                continue
            nd = d + (e & 1048575)
            if nd < dist[v]:
                dist[v] = nd
                heappush(heap, nd << 13 | v)
    return i, "%d %d" % (count, total)


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    name = os.listdir(in_dir)[0]
    with open(os.path.join(in_dir, name), "rb") as f:
        toks = list(map(int, f.read().split()))
    lines = []
    i = 1
    for _ in range(toks[0]):
        i, line = solve_map(toks, i)
        lines.append(line)
    with open(os.path.join(out_dir, name.rsplit(".", 1)[0] + ".out"), "w") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
