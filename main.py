# SPDX-License-Identifier: MIT
"""Exact weighted max-cut solver.

Per connected component: strip leaves (their edge is always cut), take the
total weight if the remaining core is bipartite, otherwise pack every core
assignment into 15-bit lanes of one big integer by successive doubling.
Fixing the highest-degree core vertex on side 0 breaks mirror symmetry, so
a core of c vertices needs 2**(c-1) lanes.  When vertex k is added, the
low half of the lanes (k on side 0) gains S_k, the weight from k to the
side-1 vertices already placed, and the high half gains D_k - S_k, where
D_k is k's weight to placed vertices plus the fixed vertex.  The linear
forms S_f for future vertices f are maintained alongside, each doubling
step appending the new vertex's contribution to the high half.  A SWAR
max-fold then reduces all lanes to the exact maximum: lane bit 14 is a
guard bit, so adding it before subtracting compares every lane at once.
"""
import os

_ONES = [1]
_GUARDS = [16384]
_LOWMASKS = [32767]


def _ensure_masks(m):
    """Lane constants up to 2**m lanes of 15 bits each, built once.

    _ONES[k]: 1 at every lane base.  _GUARDS[k]: bit 14 of every lane
    (also the comparison bias).  _LOWMASKS[k]: every lane bit.
    """
    ones_list = _ONES
    while len(ones_list) <= m:
        k = len(ones_list)
        ones = ones_list[k - 1]
        ones |= ones << (15 << (k - 1))
        ones_list.append(ones)
        _GUARDS.append(ones << 14)
        _LOWMASKS.append((1 << (15 << k)) - 1)


def _core_max(core, mat, deg, complete=False):
    """Exact max cut of one non-bipartite core.

    core: list of vertex ids.  mat: flat 16-stride weight matrix.
    deg: per-vertex weight inside the core (used only for ordering).
    """
    order = sorted(core, key=deg.__getitem__, reverse=True)
    fixed = order[0]
    enum = order[1:]
    m = len(enum)
    if m == 0:
        return 0
    # forms[f] = S_f over the assignments placed so far, stored over
    # 2**exp[f] lanes; expansion is deferred while the new vertex has
    # no edge to f, since then S_f does not depend on it.
    forms = [0] * m
    exp = [0] * m
    packed = 0
    _ensure_masks(m)
    ones_list = _ONES
    bases = [v << 4 for v in enum]
    for k, v in enumerate(enum):
        s = forms[k]
        if not complete:
            e = exp[k]
            while e < k:
                s |= s << (15 << e)
                e += 1
        base = bases[k]
        d = mat[base | fixed]
        for u in enum[:k]:
            d += mat[base | u]
        ones = ones_list[k]
        shift = 15 << k
        packed = (packed + s) | ((packed + d * ones - s) << shift)
        if complete:
            # Every future form gains a term at every step, so each is
            # always expanded to the current lane count.
            for f in range(k + 1, m):
                lf = forms[f]
                forms[f] = lf | ((lf + mat[bases[f] | v] * ones) << shift)
        else:
            for f in range(k + 1, m):
                w = mat[bases[f] | v]
                if w:
                    lf = forms[f]
                    e = exp[f]
                    while e < k:
                        lf |= lf << (15 << e)
                        e += 1
                    forms[f] = lf | ((lf + w * ones) << shift)
                    exp[f] = k + 1
    # SWAR max-fold: compare the two halves lane by lane, keep winners.
    x = packed
    e = m
    guards = _GUARDS
    lowmasks = _LOWMASKS
    while e > 0:
        e -= 1
        guard = guards[e]
        low = x & lowmasks[e]
        high = x >> (15 << e)
        diff = low + guard - high
        mm = diff & guard
        mask = mm - (mm >> 14)
        x = high ^ ((low ^ high) & mask)
    return x


def _general_max(n, mat, adj, deg):
    """Exact max cut via components, leaf stripping, bipartite cores."""
    answer = 0
    remaining = (1 << n) - 1
    while remaining:
        seed = remaining & -remaining
        comp = seed
        frontier = seed
        while frontier:
            reach = 0
            mm = frontier
            while mm:
                lsb = mm & -mm
                reach |= adj[lsb.bit_length() - 1]
                mm ^= lsb
            frontier = reach & ~comp
            comp |= frontier
        remaining &= ~comp

        verts = []
        mm = comp
        while mm:
            lsb = mm & -mm
            verts.append(lsb.bit_length() - 1)
            mm ^= lsb
        if len(verts) == 1:
            continue

        # Strip leaves iteratively: a leaf's only edge is always cut.
        alive = comp
        degree = {v: adj[v].bit_count() for v in verts}
        queue = [v for v in verts if degree[v] <= 1]
        stripped = 0
        deg_core = deg[:]
        while queue:
            v = queue.pop()
            if not (alive >> v) & 1 or degree[v] > 1:
                continue
            alive &= ~(1 << v)
            nbrs = adj[v] & alive
            while nbrs:
                lsb = nbrs & -nbrs
                to = lsb.bit_length() - 1
                w = mat[(v << 4) | to]
                stripped += w
                deg_core[to] -= w
                degree[to] -= 1
                if degree[to] <= 1:
                    queue.append(to)
                nbrs ^= lsb
        answer += stripped
        if not alive:
            continue

        core = [v for v in verts if (alive >> v) & 1]
        if len(core) == 1:
            continue

        # Bipartite core: every edge can be cut.
        seen = 1 << core[0]
        frontier = seen
        bipartite = True
        while frontier:
            reach = 0
            mm = frontier
            while mm:
                lsb = mm & -mm
                reach |= adj[lsb.bit_length() - 1] & alive
                mm ^= lsb
            if reach & frontier:
                bipartite = False
                break
            frontier = reach & ~seen
            seen |= frontier
        if bipartite and seen == alive:
            answer += sum(deg_core[v] for v in core) // 2
            continue

        answer += _core_max(core, mat, deg_core)
    return answer


def _graph_max(n, m, mat, adj, deg, total):
    """Exact max cut weight of one graph."""
    # Too many edges for a leaf, an isolated vertex, a second component
    # or a bipartition: straight to the core search.
    if m > (n - 1) * (n - 2) // 2 + 1:
        return _core_max(list(range(n)), mat, deg)
    if min(map(int.bit_count, adj)) < 2:
        return _general_max(n, mat, adj, deg)
    # One layered BFS proves connectivity and bipartiteness together;
    # a same-layer edge is an odd cycle.
    seen = 1
    frontier = 1
    bipartite = True
    while frontier:
        reach = 0
        mm = frontier
        while mm:
            lsb = mm & -mm
            reach |= adj[lsb.bit_length() - 1]
            mm ^= lsb
        if reach & frontier:
            bipartite = False
        frontier = reach & ~seen
        seen |= frontier
    if seen != (1 << n) - 1:
        return _general_max(n, mat, adj, deg)
    if bipartite:
        return total
    return _core_max(list(range(n)), mat, deg)


def solve(data):
    nums = list(map(int, data.split()))
    t = nums[0]
    i = 1
    out = []
    for _ in range(t):
        n = nums[i]
        m = nums[i + 1]
        i += 2
        seg = nums[i:i + 3 * m]
        i += 3 * m
        mat = bytearray(256)
        deg = [0] * n
        if m > (n - 1) * (n - 2) // 2 + 1:
            # Too dense for a leaf, isolated vertex, second component or
            # bipartition: matrix and degrees are all the core needs.
            for u, v, w in zip(seg[0::3], seg[1::3], seg[2::3]):
                mat[(u << 4) | v] = w
                mat[(v << 4) | u] = w
                deg[u] += w
                deg[v] += w
            out.append(str(_core_max(list(range(n)), mat, deg,
                                     m == n * (n - 1) // 2)))
            continue
        adj = [0] * n
        total = 0
        for u, v, w in zip(seg[0::3], seg[1::3], seg[2::3]):
            mat[(u << 4) | v] = w
            mat[(v << 4) | u] = w
            adj[u] |= 1 << v
            adj[v] |= 1 << u
            deg[u] += w
            deg[v] += w
            total += w
        out.append(str(_graph_max(n, m, mat, adj, deg, total)))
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
