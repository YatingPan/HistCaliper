"""One-to-one entity assignment, directed relation scoring and optional evidence F1."""

import re, unicodedata as U
from collections import Counter as C, defaultdict
from functools import lru_cache
from opencc import OpenCC
from scipy.optimize import linear_sum_assignment
import numpy as np

cc = OpenCC("t2s")
K = ("Idea", "Person", "Work")
T = ("Entity", *K, "Relation")


@lru_cache(150000)
def norm(s):
    return "".join(
        c
        for c in cc.convert(U.normalize("NFKC", s).casefold())
        if not c.isspace() and U.category(c)[0] != "P"
    )


def val(e, k):
    v = e.get(k)
    return v.strip() if isinstance(v, str) else ""


def rep(e):
    return val(e, "name") + ". " + val(e, "description")


def texts(e):
    return {rep(e)} if e.get("type") == "Idea" else {val(e, "description")} - {""}


def sim(a, b, V):
    return float(V[a] @ V[b]) if a and b else 0.0


def names(e):
    a = val(e, "original_name")
    n = val(e, "name")
    x = {
        norm(a),
        norm(n),
        norm(re.sub("^(?:quidam|quaedam|quoddam)\\s+", "", a, flags=re.I)),
    }
    roles = {
        "narrator",
        "thenarrator",
        "authornarrator",
        "firstpersonnarrator",
        "historicalnarrator",
        "叙述者",
        "篇章叙述者",
    }
    if x & roles:
        x.add("@narrator")
    return x - {""}


def identity(e, g, V):
    # Independent of evidence, so a quote cannot earn its own H2 match.
    if not (names(e) & names(g)):
        return 0.0
    a = norm(val(e, "original_name"))
    n = norm(val(e, "name"))
    sameA = bool(a and a == norm(val(g, "original_name")))
    sameN = bool(n and n == norm(val(g, "name")))
    d = sim(val(e, "description"), val(g, "description"), V)
    return 0.48 + 0.12 * sameA + 0.12 * sameN + 0.28 * d


def assign(w):
    if not w.size:
        return []
    rr, ccol = linear_sum_assignment(
        np.where(w > 0, 1 + min(w.shape) + w, 0.0), maximize=True
    )
    return [(i, j) for i, j in zip(rr, ccol) if w[i, j] > 0]


def idx(s):
    a = [
        (v, i)
        for i, c in enumerate(s)
        for v in U.normalize("NFKC", c).casefold()
        if not v.isspace() and U.category(v)[0] != "P"
    ]
    return "".join(v for v, i in a), [i for v, i in a]


@lru_cache(100)
def src(s):
    return idx(s)


@lru_cache(40000)
def locate(s, q):
    if not q.strip():
        return "missing", None
    j = s.find(q)
    if j >= 0:
        return (
            ("exact", (j, j + len(q))) if s.find(q, j + 1) < 0 else ("ambiguous", None)
        )
    h, pos = src(s)
    n = idx(q)[0]
    if n and n in h:
        j = h.find(n)
        return (
            ("normalized", (pos[j], pos[j + len(n) - 1] + 1))
            if h.find(n, j + 1) < 0
            else ("ambiguous", None)
        )
    if n and norm(n) and norm(n) in norm(s):
        return "script", None
    return "absent", None


def cite(e, s):
    qs = e.get("quotes")
    x = [
        locate(s, q if isinstance(q, str) else "")
        for q in (qs if isinstance(qs, list) and qs else [""])
    ]
    return [k for k, w in x], (
        {p for k, (i, j) in x for p in range(i, j)} if all(w for k, w in x) else None
    )


def span(a, b):
    g = {p for q in b["evidence"]["spans"] for p in range(q["start"], q["end"])}
    if not a:
        return {"unresolved": 1}
    n = len(a & g)
    k = (
        "equal"
        if a == g
        else (
            "covers" if a > g else "within" if a < g else "partial" if n else "disjoint"
        )
    )
    return {
        k: 1,
        "resolved": 1,
        "spanP": n / len(a),
        "spanR": n / len(g),
        "spanF1": 2 * n / (len(a) + len(g)),
        "IoU": n / len(a | g),
        "anyOverlap": int(n > 0),
    }


def matrices(raw, g, V):
    es = raw["entities"]
    rs = raw["relations"]
    ge = g["entities"]
    cnt = C(val(e, "id") for e in es + rs)
    ok = lambda e: val(e, "id") and cnt[val(e, "id")] == 1
    ev = [cite(e, g["text"]) for e in es + rs] if "text" in g else None
    tab = {}
    for k in K:
        l = [i for i, e in enumerate(es) if e.get("type") == k]
        r = [e for e in ge if e["type"] == k]
        w = np.zeros((len(l), len(r)))
        for ii, i in enumerate(l):
            e = es[i]
            if not ok(e):
                continue
            for j, y in enumerate(r):
                if k == "Idea":
                    x = sim(rep(e), rep(y), V)
                    w[ii, j] = x
                else:
                    w[ii, j] = identity(e, y, V)
        if k != "Idea":
            # Ambiguous aliases: require local description agreement and abstain on a near tie.
            for axis in (w, w.T):
                for row in axis:
                    if (row > 0).sum() > 1:
                        top = np.sort(row)[-2:]
                        if top[1] - top[0] < 0.02:
                            row[:] = 0
                        else:
                            row[row < top[1]] = 0
        tab[k] = (l, r, w)
    return tab, ev, ok


def _score(raw, g, M, theta):
    tab, ev, ok = M
    es = raw["entities"]
    rs = raw["relations"]
    z = defaultdict(C)
    links = {}
    target = {}
    for k in K:
        l, r, w = tab[k]
        z[k].update(pred=len(l), gold=len(r))
        for ii, j in assign(np.where(w >= theta, w, 0) if k == "Idea" else w):
            i = l[ii]
            links[es[i]["id"]] = r[j]["id"]
            target[i] = r[j]
            z[k]["tp"] += 1
    z["Entity"].update(pred=len(es), gold=len(g["entities"]), tp=len(links))
    ref = defaultdict(list)
    Y = []
    X = []
    for r in g["relations"]:
        t = r["head"], r["tail"], r["type"]
        ref[t].append(r)
        Y.append(t)
    for i, e in enumerate(rs):
        k = val(e, "type")
        h = links.get(val(e, "head"))
        t = links.get(val(e, "tail"))
        if not ok(e):
            h = t = None
        X.append((h, t, k))
        if ref[h, t, k]:
            target[len(es) + i] = ref[h, t, k].pop()
    z["Relation"].update(pred=len(X), gold=len(Y), tp=sum((C(X) & C(Y)).values()))
    if ev is not None:
        for i, y in target.items():
            h = span(ev[i][1], y)
            for key in ["Entity", es[i]["type"]] if i < len(es) else ["Relation"]:
                z[key].update(h)
    return z


def _reference(row):
    if "text" in row:
        return row
    # Public Gold uses zero-based positions local to a single graph.
    es = [dict(e, id=str(i)) for i, e in enumerate(row["entities"])]
    rs = [dict(r, head=str(r["head"]), tail=str(r["tail"])) for r in row["relations"]]
    return dict(entities=es, relations=rs)


def evaluate(pairs, encode, theta=0.70):
    """Micro-average (prediction, reference) pairs. encode takes a list of strings."""
    totals = defaultdict(C)
    evidence = None
    for raw, row in pairs:
        g = _reference(row)
        has_text = "text" in g
        if evidence is not None and evidence != has_text:
            raise ValueError("Use one reference format per evaluation")
        evidence = has_text
        keys = sorted({s for e in raw["entities"] + g["entities"] for s in texts(e)})
        vectors = {}
        if keys:
            x = np.asarray(encode(keys), dtype=np.float32)
            if x.ndim != 2 or len(x) != len(keys) or not np.isfinite(x).all():
                raise ValueError("Invalid embeddings")
            lengths = np.linalg.norm(x, axis=1, keepdims=True)
            if np.any(lengths == 0):
                raise ValueError("Zero embedding")
            vectors = dict(zip(keys, x / lengths))
        counts = _score(raw, g, matrices(raw, g, vectors), theta)
        for k in T:
            totals[k].update(counts[k])
    if evidence is None:
        raise ValueError("No paired graphs")
    result = {}
    for k, c in totals.items():
        p, g, t = c["pred"], c["gold"], c["tp"]
        result[k] = dict(
            predicted=p,
            reference=g,
            matched=t,
            precision=t / p if p else None,
            recall=t / g if g else None,
            f1=2 * t / (p + g) if p + g else None,
        )
        if evidence:
            result[k]["joint_f1"] = 2 * c["spanF1"] / (p + g) if p + g else None
    return result
