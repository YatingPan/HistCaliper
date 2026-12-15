"""Core graph and historical analysis routines. Use one language per call."""

from collections import Counter
from pathlib import Path
import json
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components


def load_silver(folder, language):
    """Return entities and directed edges in public file order."""
    if language not in ("zh", "la"):
        raise ValueError(language)

    def read(kind):
        with (Path(folder) / "silver" / f"{language}_{kind}.jsonl").open(
            encoding="utf8"
        ) as f:
            return list(map(json.loads, f))

    nodes = read("entities")
    edges = read("relations")
    if any(not 0 <= edge[k] < len(nodes) for edge in edges for k in ("head", "tail")):
        raise ValueError("Invalid endpoint")
    return nodes, edges


def communities(n, edges, weights=None, resolution=1.0):
    """Fit the undirected Leiden partition. Parallel edges are retained."""
    import igraph as ig
    import leidenalg as la

    graph = ig.Graph(n=n, edges=[(e["head"], e["tail"]) for e in edges], directed=False)
    if weights is not None:
        weights = list(weights)
    part = la.find_partition(
        graph,
        la.RBConfigurationVertexPartition,
        weights=weights,
        resolution_parameter=resolution,
        seed=4090,
    )
    return np.asarray(part.membership)


def cross_share(labels, edges):
    """Share of edges crossing the fixed partition in a selected window."""
    if not len(edges):
        return None
    return float(np.mean([labels[e["head"]] != labels[e["tail"]] for e in edges]))


def diversity(labels):
    """Entropy divided by log of the occupied cluster count. Ignore noise (-1)."""
    counts = np.array(list(Counter(i for i in labels if i >= 0).values()))
    if not len(counts):
        return None
    if len(counts) == 1:
        return 0.0
    q = counts / counts.sum()
    return float(-q @ np.log(q) / np.log(len(q)))


def _unit(vectors):
    x = np.asarray(vectors, dtype=np.float32)
    if x.ndim != 2 or not len(x) or not np.isfinite(x).all():
        raise ValueError("Expected a finite matrix")
    lengths = np.linalg.norm(x, axis=1, keepdims=True)
    if np.any(lengths == 0):
        raise ValueError("Zero embedding")
    return x / lengths


def clusters(vectors, k=64, restarts=5):
    """Lloyd iterations on unit idea vectors with random initial centers."""
    x = _unit(vectors)
    if not 1 <= k <= len(x) or restarts < 1:
        raise ValueError("Invalid k or restart count")
    rng = np.random.default_rng(4090)
    best = float("inf")
    for _ in range(restarts):
        center = x[rng.choice(len(x), k, replace=False)]
        last = None
        for step in range(250):
            d = -2 * (x @ center.T) + (center**2).sum(1)
            labels = d.argmin(1)
            if np.array_equal(last, labels):
                break
            last = labels
            mask = np.eye(k, dtype=np.float32)[labels]
            sizes = mask.sum(0)
            if np.any(sizes == 0):
                break
            center = (mask.T @ x) / sizes[:, None]
        if np.any(sizes == 0):
            continue
        cost = d.min(1).sum()
        if cost < best:
            best = cost
            result = labels
    if not np.isfinite(best):
        raise ValueError("Empty cluster in every restart")
    return result


def lineages(vectors, authors, cutoff=0.75, block=128):
    """Reconstruct threshold components. authors[i] is an iterable of author names for idea i."""
    x = _unit(vectors)
    n = len(x)
    if len(authors) != n or block < 1 or not -1 <= cutoff <= 1:
        raise ValueError("Invalid authors or threshold settings")
    unknown = {"", "unknown", "anonymous", "anon.", "未知", "佚名", "不詳", "不详"}
    lab = np.arange(n)
    for i in range(0, n, block):
        stop = min(n, i + block)
        dist = x[i:stop] @ x[:stop].T
        a, b = np.nonzero(dist >= cutoff)
        u, v = lab[a + i], lab[b]
        keep = u != v
        if keep.any():
            m = int(lab.max()) + 1
            graph = coo_matrix(
                (np.ones(int(keep.sum())), (u[keep], v[keep])), shape=(m, m)
            )
            lab = connected_components(graph, directed=False)[1][lab]
    order = np.argsort(lab, kind="stable")
    counts = np.bincount(lab)
    start = np.r_[0, counts.cumsum()]
    groups = []
    for j in np.flatnonzero(counts >= 3):
        ids = order[start[j] : start[j + 1]]
        if len(ids) > 30:
            subset = x[ids]
            ids = ids[np.argsort(-(subset @ subset.mean(0)))[:30]]
        names = {a for i in ids for a in authors[i] if a} - unknown
        if len(names) >= 2:
            groups.append(sorted(ids.tolist()))
    return groups


def survival_median(histories, last_year, width=200):
    """Kaplan-Meier median duration. Censor at corpus end for the final occupied time bin."""
    events = Counter()
    total = Counter()
    for years in histories:
        first, last = min(years), max(years)
        if last > last_year:
            raise ValueError("Date after corpus end")
        observed = last // width < last_year // width
        t = (last if observed else last_year) - first
        events[t] += int(observed)
        total[t] += 1
    survival = 1.0
    risk = sum(total.values())
    for t in sorted(total):
        survival *= 1 - events[t] / risk
        if survival <= 0.5:
            return t
        risk -= total[t]
    return None


def recurrence(years, last_year):
    """A return 200–599 years after first occurrence, or None for insufficient follow-up."""
    first = min(years)
    if first + 599 > last_year:
        return None
    return any(200 <= t - first < 600 for t in years)


def dormant_return(years, start, end, width=200):
    """A return during [start,end) after at least two complete empty bins."""
    prev = max((t for t in years if t < start), default=None)
    now = min((t for t in years if start <= t < end), default=None)
    return prev is not None and now is not None and now // width - prev // width >= 3
