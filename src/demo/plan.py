import math
def tz(p):
    return (p & -p).bit_length() - 1
def needed_nodes(targets, grid):
    need, stack = set(), [p for p in targets if 0 < p < grid]
    while stack:
        p = stack.pop()
        if p in need:
            continue
        need.add(p)
        low = p & -p
        for q in (p - low, p + low):
            if 0 < q < grid and q not in need:
                stack.append(q)
    return need
def plan_gap(n, max_levels):
    if n <= 1:
        return 0, 1, [], set()
    k = min(max_levels, math.ceil(math.log2(n)))
    grid = 2 ** k
    targets = [int(round(u * grid / n)) for u in range(1, n)]
    return k, grid, targets, needed_nodes(targets, grid)
