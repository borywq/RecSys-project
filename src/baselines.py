"""Переходы между корзинами и совместные взаимодействия из проекта команды."""
import numpy as np
from scipy import sparse
from .data import DAY, normalize, bin_days, sample_size


def markov(data):
    # Строка матрицы B — все товары одного пользователя в один момент.
    stop = data["cuts"][2]
    u, i, t = (data[key][:stop] for key in ("u", "i", "t"))
    pos = np.flatnonzero(i >= 0)
    pos = pos[np.argsort(u[pos], kind="stable")]
    start = np.r_[True, (np.diff(u[pos]) != 0) | (np.diff(t[pos]) != 0)]
    user = u[pos[start]]
    n = len(data["names"])
    b = sparse.csr_matrix((np.ones(len(pos), np.float32), (start.cumsum()-1, i[pos])),
                          shape=(len(user), n))
    b.data[:] = 1
    prev = np.flatnonzero(user[1:] == user[:-1])
    counts = (b[prev].T @ b[prev+1]).tocsr()
    total = np.asarray(counts.sum(1)).ravel()
    return counts.multiply((1 / np.maximum(total, 1))[:, None]).tocsr()


def transition(model, basket, pop):
    # При равенстве вероятностей выбираем более популярный товар.
    prob = np.asarray(model[basket].mean(0)).ravel()
    return prob, prob.astype(float) + 1e-10 * pop


def ppmi(data, rank=16):
    # Совместное появление у одного пользователя в одном 30-дневном окне.
    stop = data["cuts"][2]
    u, i, t = (data[key][:stop] for key in ("u", "i", "t"))
    window = (t-t[0]) // (30*DAY)
    keep = i >= 0
    _, groups = np.unique((u.astype(np.int64)*(window[-1]+1)+window)[keep], return_inverse=True)
    n = len(data["names"])
    r = sparse.csr_matrix((np.ones(len(groups), np.float32), (groups, i[keep])),
                          shape=(groups.max()+1, n))
    r.data[:] = 1
    rt = r.T.tocsr()
    mass = rt @ (np.diff(r.indptr).astype(np.float32)-1)
    total = mass.sum(dtype=float)
    # Считаем положительную PMI блоками, оставляем до 100 соседей.
    parts = []
    for first in range(0, n, 512):
        c = (rt[first:first+512] @ r).tocoo()
        a, b = c.row + first, c.col
        value = np.log(np.maximum(c.data * total, 1) / np.maximum(mass[a]*mass[b], 1))
        ok = (a != b) & (value > 0)
        block = sparse.csr_matrix((value[ok].astype(np.float32), (c.row[ok], b[ok])), shape=c.shape)
        for lo, hi in zip(block.indptr[:-1], block.indptr[1:]):
            if hi-lo > 100:
                row = block.data[lo:hi]
                row[np.argpartition(row, -100)[:-100]] = 0
        block.eliminate_zeros()
        parts.append(block)
    p = sparse.vstack(parts)
    # Приближённое SVD без плотной матрицы товар × товар.
    rng = np.random.default_rng(42)
    q = p @ rng.standard_normal((n, rank+10), dtype=np.float32)
    for _ in range(4):
        q, _ = np.linalg.qr(q)
        q = p @ (p.T @ q)
    q, _ = np.linalg.qr(q)
    u, s, _ = np.linalg.svd((p.T @ q).T, full_matrices=False)
    z = (q @ u[:, :rank]) * np.sqrt(s[:rank])
    z[np.diff(p.indptr) == 0] = 0
    return normalize(z)


def time_features(data, rows, baskets, transitions, vectors):
    """Один набор кандидатов для всех трёх вариантов TimeFeat."""
    from .data import stream

    features, targets = [], []
    for q, pop, total, recent in stream(data, rows, details=True):
        _, user, h, _, truth = q
        prob, score = transition(transitions, baskets[user], pop)
        # Берём 50 лидеров по каждому скору и последние товары пользователя.
        candidates = np.unique(np.r_[np.argpartition(pop, -50)[-50:],
                                     np.argpartition(score, -50)[-50:], h])
        freq = (candidates[:, None] == h).sum(1)
        cols = [np.log1p(total[candidates]), np.log1p(recent[candidates]),
                np.log1p(freq), np.isin(candidates, baskets[user]),
                np.log1p(1000 * prob[candidates])]
        for z in vectors:
            profile = z[h].mean(0)
            cols.append(z[candidates] @ profile / max(np.linalg.norm(profile), 1e-12))
        features.append(np.column_stack(cols))
        targets.append(np.isin(candidates, truth))
    return features, targets


def logistic(x, y):
    from scipy.optimize import minimize

    def loss(w):
        logits = x @ w
        error = np.logaddexp(0, logits) - y * logits
        grad = x.T @ (1 / (1 + np.exp(-logits)) - y)
        return error.sum() + .5 * (w @ w), grad + w

    fit = minimize(loss, np.zeros(x.shape[1]), jac=True, method="L-BFGS-B")
    if not fit.success:
        raise RuntimeError(fit.message)
    return fit.x


def timefeat(name):
    """Проверяем добавочную пользу косинуса на одних и тех же кандидатах."""
    import pandas as pd
    from .data import prepare, cohort, matrix, project, DISCOUNT, ROOT, SEEDS
    from .h1 import interval

    data = prepare(name)
    x = matrix(data, bin_days(name))
    vectors = [project(x)] + [project(np.random.default_rng(seed).permuted(x, axis=1)) for seed in SEEDS]
    model = markov(data)
    baskets = {}
    valid = cohort(data, 2, sample_size(name, 2), baskets)
    train, labels = time_features(data, valid, baskets, model, vectors)
    test = cohort(data, 3, sample_size(name, 3), baskets)
    features, truth = time_features(data, test, baskets, model, vectors)
    # Обучаем логистическую регрессию на валидации. Пропущенные цели дают 0.
    train = np.vstack(train)
    scores = {}
    variants = [("TimeFeat", []), ("+Count", [5])]
    variants += [(seed, [6+j]) for j, seed in enumerate(SEEDS)]
    for label, extra in variants:
        cols = [0, 1, 2, 3, 4] + extra
        w = logistic(np.column_stack([np.ones(len(train)), train[:, cols]]),
                     np.concatenate(labels).astype(float))
        values = []
        for f, hit, q in zip(features, truth, test):
            top = np.argsort(-(f[:, cols] @ w[1:]), kind="stable")[:10]
            values.append(hit[top] @ DISCOUNT / DISCOUNT[:len(q[4])].sum())
        scores[label] = np.array(values)
    scores["+Shuffle"] = np.mean([scores.pop(seed) for seed in SEEDS], axis=0)
    result = []
    for label, values in scores.items():
        diff = scores["+Count"] - values
        result.append((name, label, len(test), values.mean(), diff.mean(), *interval(diff)))
    df = pd.DataFrame(result, columns=["dataset","model","users","ndcg","count_minus_model","low","high"])
    folder = ROOT / "results" / "archive" / "h1" / "count" / name
    folder.mkdir(exist_ok=True, parents=True)
    df.to_csv(folder / "timefeat.csv", index=False)
    return df
