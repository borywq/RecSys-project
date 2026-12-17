"""Отдельный пересчёт таблицы 2 из промежуточного отчёта."""
from pathlib import Path
import numpy as np
import pandas as pd
from .data import ROOT

def paired_ci(per_user, model, control, metric="NDCG@10", *, draws=2000, seed=42):
    pairs = per_user[metric].unstack("model")[[model, control]]
    if pairs.empty or pairs.isna().any().any():
        raise ValueError("Need matched users for both models")
    delta = (pairs[model] - pairs[control]).to_numpy()
    rng = np.random.default_rng(seed)
    samples = [rng.choice(delta, size=len(delta)).mean() for _ in range(draws)]
    return (delta.mean(), *np.quantile(samples, [0.025, 0.975]))


def static_amazon():
    from src.data import load_events, normalize, prepare
    
    # Static Amazon comparison corresponding to table 2 of the progress report.
    out = ROOT/"results"/"archive"/"h1"/"review"/"amazon_static"
    out.mkdir(parents=True, exist_ok=True)
    df = load_events("amazon", start="2018-01-01", end="2023-01-01")
    a, b = pd.to_datetime(prepare("amazon")["bounds"][1:3], unit="ms", utc=True)
    train, test = df[df.timestamp<a], df[df.timestamp>=b]
    print(len(df),df.attrs, a,b, len(train),len(test))
    idx = pd.Index(sorted(train.item_id.unique()))
    def items(frame):
        return frame.groupby("user_id").item_id.agg(set).to_dict()
    truth, history, before = items(test), items(train), items(df[df.timestamp<b])
    repeats=[]
    for label,h in [("train",history),("pretest",before)]:
        rows = [(len(t),len(t & h.get(u,set()))) for u,t in truth.items()]
        n,r = np.array(rows).T
        repeats.append(dict(history=label,users=len(n),targets=n.sum(),repeated=r.sum(),fraction=r.sum()/n.sum(),user_avg=(r/n).mean(),users_with_repeat=(r>0).mean(),only_repeat=(n==r).sum()))
        print(label,len(n),n.sum(),r.sum(),r.sum()/n.sum(),(r/n).mean(),(r>0).mean(),(n==r).sum())
    pd.DataFrame(repeats).to_csv(out/"repeats.csv",index=False)
    print("catalog",len(idx))
    pop = train.item_id.value_counts().reindex(idx).to_numpy()
    recent = train[train.timestamp>=train.timestamp.iloc[int(.8*len(train))]].item_id.value_counts().reindex(idx,fill_value=0).to_numpy()
    month = (train.timestamp.dt.year*12+train.timestamp.dt.month).to_numpy()
    x = np.zeros((len(idx),month.max()-month.min()+1))
    np.add.at(x,(idx.get_indexer(train.item_id),month-month.min()),1)
    u,s,_ = np.linalg.svd(x,full_matrices=False)
    d = min(50,len(s)-1)
    z = normalize(u[:,:d]*np.sqrt(s[:d]))
    print(x.shape,d)
    lookup = dict(zip(idx,range(len(idx))))
    dc = 1/np.log2(np.arange(2,12))
    # Common binary user-category matrix and a shared catalog for all seven models.
    users = pd.Index(sorted(train.user_id.unique()))
    counts = np.zeros((len(users),len(idx)),np.float32)
    np.add.at(counts,(users.get_indexer(train.user_id),idx.get_indexer(train.item_id)),1)
    binary = np.minimum(counts,1)
    gram = (binary.T @ binary).astype(float)
    norm = np.sqrt(np.diag(gram))
    knn = gram / np.outer(norm,norm)
    np.fill_diagonal(knn,0)
    remove = np.argsort(-knn,axis=1,kind="stable")[:,200:]
    np.put_along_axis(knn,remove,0,axis=1)
    inv = np.linalg.inv(gram+200*np.eye(len(idx)))
    ease = -inv/np.diag(inv)
    np.fill_diagonal(ease,0)
    np.fill_diagonal(gram,0)
    mass = gram.sum(0)
    ppmi = np.log(np.maximum(1,gram*gram.sum()/np.maximum(np.outer(mass,mass),1)))
    values,vec = np.linalg.eigh(ppmi)
    best = np.argsort(-np.abs(values))[:64]
    emb = normalize(vec[:,best]*np.sqrt(np.abs(values[best])))
    _,factors = np.linalg.eigh((counts.T @ counts).astype(float))
    factors = factors[:,-50:]
    svd = (counts @ factors) @ factors.T
    scores=[]
    for user,t in truth.items():
        seen = sorted(lookup[i] for i in history.get(user,()))
        actual = {lookup[i] for i in t if i in lookup}
        sim = z @ z[sorted(seen)].mean(0) if seen else pop
        models = {"MostPopular":pop,"RecentPopular":recent,"ItemTimeBase":sim}
        if seen:
            models.update(EASE=ease[seen].sum(0), ItemKNN=knn[seen].sum(0),
                          EmbeddingAvg=emb @ emb[seen].mean(0), SVD=svd[users.get_loc(user)])
        else:
            models.update(dict.fromkeys(["EASE","ItemKNN","EmbeddingAvg","SVD"],pop))
        for mode in ("all","new","mask_only"):
            targets = actual if mode!="new" else actual.difference(seen)
            if not targets: continue
            for model,v in models.items():
                top = np.argsort(-v,kind="stable")
                if mode!="all":
                    mask=np.ones(len(idx),bool)
                    mask[seen]=False
                    top=top[mask[top]]
                hits = np.array([i in targets for i in top[:10]])
                scores.append((user,mode,model,dc[hits].sum()/dc[:len(targets)].sum(),hits.any(),hits.sum()/len(targets)))
    table = pd.DataFrame(scores, columns=["user","mode","model","ndcg","hr","recall"])
    ci=[]
    for mode,block in table.groupby("mode"):
        delta,lo,hi=paired_ci(block.set_index(["user","model"]),"ItemTimeBase","MostPopular","ndcg")
        ci.append(dict(mode=mode,delta=delta,low=lo,high=hi))
    print(ci)
    pd.DataFrame(ci).to_csv(out/"contrasts.csv",index=False)
    result = table.groupby(["mode","model"]).agg(users=("ndcg","size"),ndcg=("ndcg","mean"),hr=("hr","mean"),recall=("recall","mean"))
    print(result)
    result.to_csv(out/"comparison.csv")


