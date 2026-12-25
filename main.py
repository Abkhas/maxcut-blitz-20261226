# SPDX-License-Identifier: MIT
"""Exact weighted max-cut solver.

Per connected component: strip leaves (their edge is always cut), take the
total weight if the remaining core is bipartite, otherwise meet in the
middle.  The core is split into a head half A and a free half B.  Head
assignments are walked in Gray-code order (one vertex flips per step, with
the first head vertex fixed to break mirror symmetry); all 2^|B| free-half
assignments live simultaneously as 16-bit lanes of one big integer, so a
head flip updates every free assignment with a few C-level big-int ops.
A SWAR threshold test against the incumbent best decides whether the exact
lane maximum needs extracting at all.
"""
import os
from array import array

_MASKS = {}
_GRAY = {}


def _masks(f):
    """Lane constants for 2**f lanes of 16 bits each.

    ones: 1 at every lane base.  bit[j]: 1 at the base of lanes whose
    assignment has bit j set.  bit14: bit 14 of every lane.
    """
    got = _MASKS.get(f)
    if got is not None:
        return got
    lanes = 1 << f
    ones = ((1 << (16 * lanes)) - 1) // 65535
    bit = []
    for j in range(f):
        block = 1 << j
        pat = (((1 << (32 * block)) - 1) - ((1 << (16 * block)) - 1)) // 65535
        if lanes > 2 * block:
            pat *= ((1 << (16 * lanes)) - 1) // ((1 << (32 * block)) - 1)
        bit.append(pat)
    got = (ones, bit, ones << 14)
    _MASKS[f] = got
    return got


def _lane_max(packed, lanes):
    """Exact maximum 16-bit lane value of a packed integer."""
    return max(array("H", packed.to_bytes(2 * lanes, "little")))


def _gray(h):
    """Signed flip sequence for Gray-walking h-1 free head vertices.

    Entry +(p+1) means head vertex p+1 joins side 1 at that step,
    -(p+1) means it leaves; paired with the Gray code after the flip.
    """
    got = _GRAY.get(h)
    if got is None:
        flips = []
        codes = []
        for t in range(1, 1 << (h - 1)):
            p = (t & -t).bit_length() - 1
            gray = t ^ (t >> 1)
            flips.append(p + 1 if (gray >> p) & 1 else -p - 1)
            codes.append(gray)
        got = (flips, codes)
        _GRAY[h] = got
    return got


def _core_max(n, core, edges, deg_total):
    """Exact max cut of one non-bipartite core (list of vertex ids).

    edges: (u, v, w) with u, v in core.  deg_total: per-vertex total
    incident weight inside the whole graph (core vertices have no edges
    outside the core except stripped leaves, already accounted for, so
    callers pass degrees restricted to the core).
    """
    c = len(core)
    # Head = higher-degree half; free half B gets the rest.
    core = sorted(core, key=deg_total.__getitem__, reverse=True)
    h = (c + 1) // 2
    head = core[:h]
    free = core[h:]
    f = c - h
    ones, bit, bit14 = _masks(f)
    lanes = 1 << f

    # Position of each core vertex: head index 0..h-1, or free index.
    where = [0] * n
    for i, v in enumerate(head):
        where[v] = i          # >= 0: head
    for j, v in enumerate(free):
        where[v] = -1 - j     # < 0: free

    packed = 0                # B-internal cut per lane, plus head bias
    deg_head = [0] * f        # weight from free vertex j to all of A
    vec = [0] * (h - 1)       # vec[p] = sum_j w(head[p+1], free[j]) * bit[j]
    head_w = [0] * (h * h)
    for u, v, w in edges:
        iu = where[u]
        iv = where[v]
        if iu < 0:
            if iv < 0:
                packed += w * (bit[-1 - iu] ^ bit[-1 - iv])
            else:
                j = -1 - iu
                deg_head[j] += w
                if iv:
                    vec[iv - 1] += w * bit[j]
        elif iv < 0:
            j = -1 - iv
            deg_head[j] += w
            if iu:
                vec[iu - 1] += w * bit[j]
        else:
            head_w[iu * h + iv] = w
            head_w[iv * h + iu] = w
    for j in range(f):
        if deg_head[j]:
            packed += deg_head[j] * bit[j]

    # K[mask] = cut inside A + cross weight from A's side-1 set to B,
    # for mask over the free head vertices head[1:] (head[0] fixed side 0).
    kvals = [0]
    for p in range(h - 1):
        v = head[p + 1]
        base = (p + 1) * h
        sub = [0]
        for q in range(p):
            wgt = head_w[base + q + 1]
            sub += [x + wgt for x in sub]
        dv = deg_total[v]
        kvals += [k + dv - 2 * s for k, s in zip(kvals, sub)]

    vec2 = [2 * x for x in vec]
    best = _lane_max(packed, lanes)
    thresh = (16383 - best) * ones
    flips, codes = _gray(h)
    deltas = [kvals[g] - kvals[p] for g, p in zip(codes, [0] + codes[:-1])]
    signed = [vec2[s - 1] if s > 0 else -vec2[-s - 1] for s in flips]
    for delta, sv in zip(deltas, signed):
        packed += delta * ones - sv
        if (packed + thresh) & bit14:
            best = _lane_max(packed, lanes)
            thresh = (16383 - best) * ones
    return best


def _general_max(n, edges, adj):
    """Exact max cut via components, leaf stripping, bipartite cores."""
    nbrs = [[] for _ in range(n)]
    for u, v, w in edges:
        nbrs[u].append((v, w))
        nbrs[v].append((u, w))

    answer = 0
    remaining = (1 << n) - 1
    while remaining:
        seed = remaining & -remaining
        comp = seed
        frontier = seed
        while frontier:
            reach = 0
            m = frontier
            while m:
                lsb = m & -m
                reach |= adj[lsb.bit_length() - 1]
                m ^= lsb
            frontier = reach & ~comp
            comp |= frontier
        remaining &= ~comp

        verts = []
        m = comp
        while m:
            lsb = m & -m
            verts.append(lsb.bit_length() - 1)
            m ^= lsb
        if len(verts) == 1:
            continue

        # Strip leaves iteratively: a leaf's only edge is always cut.
        alive = comp
        degree = {v: adj[v].bit_count() for v in verts}
        queue = [v for v in verts if degree[v] <= 1]
        stripped = 0
        while queue:
            v = queue.pop()
            if not (alive >> v) & 1 or degree[v] > 1:
                continue
            alive &= ~(1 << v)
            for to, w in nbrs[v]:
                if (alive >> to) & 1:
                    stripped += w
                    degree[to] -= 1
                    if degree[to] <= 1:
                        queue.append(to)
        answer += stripped
        if not alive:
            continue

        core = [v for v in verts if (alive >> v) & 1]
        if len(core) == 1:
            continue
        core_edges = [(u, v, w) for u, v, w in edges
                      if (alive >> u) & 1 and (alive >> v) & 1]

        # Bipartite core: every edge can be cut.
        seen = 1 << core[0]
        frontier = seen
        bipartite = True
        while frontier:
            reach = 0
            m = frontier
            while m:
                lsb = m & -m
                reach |= adj[lsb.bit_length() - 1] & alive
                m ^= lsb
            if reach & frontier:
                bipartite = False
                break
            frontier = reach & ~seen
            seen |= frontier
        if bipartite and seen == alive:
            answer += sum(w for _, _, w in core_edges)
            continue

        deg_core = [0] * n
        for u, v, w in core_edges:
            deg_core[u] += w
            deg_core[v] += w
        answer += _core_max(n, core, core_edges, deg_core)
    return answer


def _graph_max(n, edges, adj, deg, total):
    """Exact max cut weight of one graph."""
    # Fast path: connected, minimum degree at least 2.  One layered BFS
    # proves connectivity and bipartiteness together; a same-layer edge
    # is an odd cycle.  Anything else takes the general path.
    if len(edges) > (n - 1) * (n - 2) // 2 + 1:
        # Too many edges for a leaf, an isolated vertex, a second
        # component or a bipartition: straight to the core search.
        return _core_max(n, list(range(n)), edges, deg)
    for a in adj:
        if a.bit_count() < 2:
            return _general_max(n, edges, adj)
    seen = 1
    frontier = 1
    bipartite = True
    while frontier:
        reach = 0
        m = frontier
        while m:
            lsb = m & -m
            reach |= adj[lsb.bit_length() - 1]
            m ^= lsb
        if reach & frontier:
            bipartite = False
        frontier = reach & ~seen
        seen |= frontier
    if seen != (1 << n) - 1:
        return _general_max(n, edges, adj)
    if bipartite:
        return total
    return _core_max(n, list(range(n)), edges, deg)


def solve(data):
    nums = list(map(int, data.split()))
    t = nums[0]
    i = 1
    out = []
    for _ in range(t):
        n = nums[i]
        m = nums[i + 1]
        i += 2
        edges = []
        adj = [0] * n
        deg = [0] * n
        total = 0
        for _ in range(m):
            u = nums[i]
            v = nums[i + 1]
            w = nums[i + 2]
            i += 3
            edges.append((u, v, w))
            adj[u] |= 1 << v
            adj[v] |= 1 << u
            deg[u] += w
            deg[v] += w
            total += w
        out.append(str(_graph_max(n, edges, adj, deg, total)))
    return "\n".join(out) + "\n"


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    name = os.listdir(in_dir)[0]
    with open(in_dir + "/" + name, "rb") as fh:
        data = fh.read()
    result = solve(data)
    with open(out_dir + "/" + name[:-3] + ".out", "w") as fh:
        fh.write(result)


main()
