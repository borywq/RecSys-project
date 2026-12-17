"""H2. Одна SASRec с разными целями регуляризации."""
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from .data import SEEDS, prepare, cohort, stream, ndcg, matrix, project, normalize
from .h1 import OUT, interval


def training_pairs(data, limit=50000):
    hi = data["cuts"][1]
    users, times, items = data["u"], data["t"], data["i"]
    valid = np.flatnonzero(items[:hi] >= 0)
    pos = valid[np.argsort(users[valid], kind="stable")]
    first = np.r_[True, (times[pos[1:]] != times[pos[:-1]]) | (users[pos[1:]] != users[pos[:-1]])]
    start = np.flatnonzero(first)
    start = start[start > 0]
    start = start[users[pos[start]] == users[pos[start-1]]]
    rng = np.random.default_rng(42)
    selected = rng.choice(start, min(limit, len(start)), replace=False)
    assert np.all(times[pos[selected-1]] < times[pos[selected]])
    assert np.all(times[pos[selected]] < data["bounds"][1])
    # Справа дополняем короткие истории специальным индексом.
    pad = len(data["names"])
    x = np.full((len(selected), 20), pad, dtype=np.int64)
    for k,j in enumerate(selected):
        past = pos[max(0,j-20):j]
        past = past[users[past] == users[pos[j]]]
        x[k,:len(past)] = items[past]
    return torch.from_numpy(x), torch.tensor(items[pos[selected]], dtype=torch.long)


class SASRec(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.item = nn.Embedding(n+1, 32, padding_idx=n, sparse=True)
        self.position = nn.Embedding(20, 32)
        nn.init.normal_(self.item.weight, std=0.1)
        nn.init.normal_(self.position.weight, std=0.02)
        self.block = nn.TransformerEncoderLayer(32, 2, 64, dropout=0.1, batch_first=True)
        self.proj = nn.Linear(16, 32, bias=False)

    def forward(self, ids):
        pos = torch.arange(ids.size(1))
        hidden = self.item(ids) + self.position(pos)
        hidden = self.block(hidden, src_mask=pos[None,:] > pos[:,None])
        last = ids.ne(self.item.padding_idx).sum(1)-1
        return hidden[torch.arange(len(ids)), last]


def fit(pairs, n, z, seed, strength):
    torch.manual_seed(seed)
    net = SASRec(n)
    dense = [p for p in net.parameters() if p is not net.item.weight]
    adam = torch.optim.Adam(dense, lr=0.002)
    sparse = torch.optim.SparseAdam(net.item.parameters(), lr=0.005)
    x,y = pairs
    if z is not None:
        z = torch.from_numpy(z)
    for epoch in range(2):
        losses = []
        for batch in torch.randperm(len(x)).split(512):
            h = net(x[batch])
            target = y[batch,None]
            neg = torch.randint(n-1, (len(batch),64))
            neg += (neg >= target).long()
            candidates = torch.cat([target,neg],dim=1)
            logits = (net.item(candidates)*h[:,None]).sum(-1)
            loss = F.cross_entropy(logits, torch.zeros(len(batch),dtype=torch.long))
            losses.append(loss.item())
            # Одинаковая последовательность случайных чисел у всех моделей.
            ids = torch.randint(n,(2048,))
            if z is not None:
                penalty = (net.item(ids) - net.proj(z[ids])).square().sum(1).mean()
                loss = loss + strength * penalty
            net.zero_grad(set_to_none=True)
            loss.backward()
            adam.step()
            sparse.step()
        print('epoch',epoch+1,'cross entropy',round(np.mean(losses),4),flush=True)
    return net.eval()


@torch.no_grad()
def score(net, data, rows, pop_weights):
    pad = len(data["names"])
    x = torch.full((len(rows),20),pad,dtype=torch.long)
    for k,q in enumerate(rows):
        x[k,:len(q[2])] = torch.as_tensor(q[2])
    profiles = torch.cat([net(batch) for batch in x.split(256)])
    result = []
    queries = stream(data,rows)
    for batch in profiles.split(32):
        logits = (batch @ net.item.weight[:pad].T).numpy()
        assert np.isfinite(logits).all()
        for values in logits:
            q,pop = next(queries)
            for w in pop_weights:
                value, _ = ndcg(values + w*pop, q[4], q[3])
                result.append((q[1],w,value))
    return pd.DataFrame(result,columns=["user","weight","ndcg"])


def h2(name):
    """Матрица и обучение используют первые 80% времени."""
    torch.set_num_threads(2)
    folder = OUT / "h2" / "count80" / name
    folder.mkdir(exist_ok=True, parents=True)
    data = prepare(name)
    x = matrix(data, 1 if name=="retailrocket" else 7, "count")
    print(name, "матрица", x.shape, "событий", int(x.sum(dtype=np.float64)), flush=True)
    pairs = training_pairs(data)
    valid = cohort(data, 1, 3000 if name=="retailrocket" else None)
    test = cohort(data, 2, 15000 if name=="retailrocket" else None)
    print(name,len(pairs[0]),len(valid),len(test),flush=True)
    # Сначала выбираем вес популярности, затем силу штрафа на валидации.
    z = project(x)
    base = fit(pairs, len(x), None, SEEDS[0], 0)
    pop = score(base, data, valid, [0., .01, .1, 1.]).groupby("weight").ndcg.mean()
    pop.to_csv(folder / "pop.csv")
    weight = float(pop.idxmax())
    grid = {0.: pop.max()}
    for strength in [.001, .01, .1]:
        net = fit(pairs, len(x), z, SEEDS[0], strength)
        grid[strength] = score(net, data, valid, [weight]).ndcg.mean()
        print(name, strength, grid[strength], flush=True)
        del net
    val = pd.Series(grid, name="ndcg").rename_axis("lambda")
    val.to_csv(folder / "validation.csv")
    # Даже если победил ноль, показываем лучший ненулевой штраф отдельно.
    penalty = val.iloc[1:].idxmax()
    scores = []
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        controls = {"SASRec": None, "Count": z,
                    "Shuffle": project(rng.permuted(x, axis=1)),
                    "Random": normalize(rng.standard_normal(z.shape, dtype=np.float32))}
        for model, v in controls.items():
            print(name, seed, model, flush=True)
            if model == "SASRec" and seed == SEEDS[0]:
                net = base
            else:
                net = fit(pairs, len(x), v, seed, penalty)
            df = score(net, data, test, [weight])
            scores.append(df.assign(model=model, seed=seed))
            del net
    users = pd.concat(scores)
    users.to_csv(folder / "users.csv.gz", index=False)
    table = users.groupby(["user","model"]).ndcg.mean().unstack()
    result = []
    for model in table:
        diff = table.Count - table[model]
        result.append((name,len(test),model,table[model].mean(),diff.mean(),*interval(diff)))
    df = pd.DataFrame(result,columns=["dataset","users","model","ndcg","count_minus_model","low","high"])
    df["best_lambda"] = val.idxmax()
    df["positive_lambda"] = penalty
    df["pop_weight"] = weight
    df.to_csv(folder/"summary.csv",index=False)
    return df


def summarize_h2():
    root = OUT.parent / "h2"
    root.mkdir(exist_ok=True, parents=True)
    summaries, grids = [], []
    for name in ["retailrocket", "lastfm"]:
        folder = OUT / "h2" / "count80" / name
        summaries.append(pd.read_csv(folder / "summary.csv"))
        for file in ["pop.csv", "validation.csv"]:
            grid = pd.read_csv(folder / file)
            parameter = grid.columns[0]
            grid.columns = ["value", "ndcg"]
            grids.append(grid.assign(dataset=name, parameter=parameter))
    pd.concat(summaries).to_csv(root / "comparison.csv", index=False)
    pd.concat(grids).to_csv(root / "validation.csv", index=False)
