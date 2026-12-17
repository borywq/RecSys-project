"""H4 frozen-embedding comparisons."""
import argparse
from dataclasses import dataclass

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import svds

from .data import (DATASETS, DISCOUNT, ROOT, SEEDS, bin_days, cohort, matrix,
                   normalize, prepare, project, sample_size)
from .h1 import interval, weekly_counts

RANK = 32
OUTPUT = ROOT / "results" / "h4"
ITEM_NAMES = {"gowalla": "places", "amazon": "categories", "lastfm": "artists",
              "movielens": "films"}
METRICS = ("NDCG@10", "Recall@10", "MRR@10")


@dataclass
class Head:
    W: np.ndarray
    user_bias: np.ndarray
    item_bias: np.ndarray


def fit_head(y, users, items):
    """Solve full-matrix OLS with two-way biases using sparse products."""
    user_mean = users.mean(axis=0)
    item_mean = items.mean(axis=0)
    qu, ru = np.linalg.qr(users - user_mean)
    qi, ri = np.linalg.qr(items - item_mean)
    # Centered features are orthogonal to the user and item bias terms.
    cross = qu.T @ (y @ qi)
    W = np.linalg.solve(ri, np.linalg.solve(ru, cross).T).T
    row_mean = np.asarray(y.mean(axis=1)).ravel()
    col_mean = np.asarray(y.mean(axis=0)).ravel()
    user_bias = row_mean - row_mean.mean() - users @ (W @ item_mean)
    item_bias = col_mean - (items - item_mean) @ (W.T @ user_mean)
    return Head(W, user_bias, item_bias)


def ranking_metrics(ranks):
    hits = ranks[ranks <= len(DISCOUNT)]
    ndcg = DISCOUNT[hits - 1].sum() / DISCOUNT[:len(ranks)].sum()
    recall = len(hits) / len(ranks)
    mrr = 1 / hits.min() if len(hits) else 0
    return ndcg, recall, mrr


def evaluate(rows, users, items, head=None):
    results = {"all": [], "new": []}
    for start in range(0, len(rows), 128):
        batch = rows[start:start + 128]
        ids = np.array([q[1] for q in batch])
        vectors = users[ids]
        if head is None:
            scores = vectors @ items.T
        else:
            scores = (vectors @ head.W) @ items.T
            scores += head.user_bias[ids, None] + head.item_bias
        for (_, _, _, seen, targets), score in zip(batch, scores):
            ranks, new_ranks = [], []
            previous = score[seen]
            for item in targets:
                value = score[item]
                rank = 1 + np.count_nonzero(score > value)
                rank += np.count_nonzero(score[:item] == value)
                ranks.append(rank)
                if item not in seen:
                    ahead = (previous > value) | ((previous == value) & (seen < item))
                    new_ranks.append(rank - np.count_nonzero(ahead))
            results["all"].append(ranking_metrics(np.array(ranks)))
            if new_ranks:
                results["new"].append(ranking_metrics(np.array(new_ranks)))
    return {mode: np.asarray(values) for mode, values in results.items()}


def save_results(results, output, dataset, item_name):
    records, contrasts = [], []
    for model, modes in results.items():
        for mode, values in modes.items():
            records.append(dict(model=model, cohort=mode, users=len(values),
                                **dict(zip(METRICS, values.mean(axis=0)))))
            if model.startswith("Random"):
                diff = results["Frozen time"][mode][:, 0] - values[:, 0]
                contrasts.append((mode, model, diff.mean(), *interval(diff)))
    table = pd.DataFrame(records)
    table.to_csv(output / "metrics.csv", index=False)
    pd.DataFrame(contrasts, columns=["cohort", "control", "delta_ndcg", "low", "high"]
                 ).to_csv(output / "contrasts.csv", index=False)

    colors = ["#34465b", "#657b94", "#007e74", "#a9aaa9", "#a9aaa9", "#a9aaa9", "#8b5b28"]
    for mode, title in [("all", f"All held-out {item_name}"), ("new", f"Previously unseen {item_name}")]:
        values = table[table.cohort == mode]
        fig, axes = plt.subplots(1, len(METRICS), figsize=(11, 3.2), layout="constrained")
        for ax, metric in zip(axes, METRICS):
            bars = ax.barh(values.model, values[metric], color=colors)
            ax.bar_label(bars, fmt="%.3f", padding=3, fontsize=8)
            ax.set_xlim(0, values[metric].max() * 1.24)
            ax.invert_yaxis()
            ax.set_title(metric)
            ax.spines[["top", "right", "left"]].set_visible(False)
            ax.tick_params(axis="y", length=0)
        fig.suptitle(f"{dataset.title()} | {title} ({values.users.iloc[0]:,} users)")
        fig.savefig(output / f"{mode}_{item_name}.png", dpi=180)
        plt.close(fig)
    print(table.to_string(index=False), flush=True)



def cross_svd(y, rows):
    """Fit an alignment from source-half users to target-half items."""
    rng = np.random.default_rng(SEEDS[0])
    source, target = (np.sort(group) for group in np.array_split(rng.permutation(y.shape[1]), 2))
    source_matrix = y[:, source]
    supported = np.asarray(source_matrix.getnnz(axis=1) > 0)
    source_u, source_s, _ = svds(source_matrix[supported], k=RANK, random_state=SEEDS[0])
    users = np.zeros((y.shape[0], RANK))
    users[supported] = source_u * np.sqrt(source_s)
    target_matrix = y[:, target]
    _, target_s, target_v = svds(target_matrix, k=RANK, random_state=SEEDS[0])
    items = target_v.T * np.sqrt(target_s)
    head = fit_head(target_matrix[supported], users[supported], items)
    user_bias = np.zeros(y.shape[0])
    user_bias[supported] = head.user_bias
    head.user_bias = user_bias

    mapping = np.full(y.shape[1], -1, dtype=int)
    mapping[target] = np.arange(len(target))
    matched = []
    for time, user, history, seen, targets in rows:
        remapped = mapping[targets]
        remapped = remapped[remapped >= 0]
        if supported[user] and len(remapped):
            previous = mapping[seen]
            matched.append((time, user, history, previous[previous >= 0], remapped))
    print(f"Cross-SVD: {supported.sum()} source users, {len(target)} target items, "
          f"{target_matrix[supported].nnz} alignment pairs, {len(matched)} test users.", flush=True)
    return matched, target, users, items, head


def h4(dataset):
    """Run one dataset with common cohorts for each candidate catalog."""
    output = OUTPUT / dataset
    item_name = ITEM_NAMES.get(dataset, "items")
    output.mkdir(parents=True, exist_ok=True)
    data = prepare(dataset)
    stop = data["cuts"][1]
    users, items = data["u"][:stop], data["i"][:stop]
    keep = items >= 0
    # Compact the user IDs to those with at least one training interaction.
    train_users, encoded = np.unique(users[keep], return_inverse=True)
    n_items = len(data["names"])
    y = csr_matrix((np.ones(len(encoded)), (encoded, items[keep])),
                   shape=(len(train_users), n_items))
    y.data.fill(1)
    svd_u, s, svd_v = svds(y, k=RANK, random_state=SEEDS[0])
    user_vectors = svd_u * np.sqrt(s)
    item_vectors = svd_v.T * np.sqrt(s)
    train_users_set = set(train_users)
    rows = [(time, np.searchsorted(train_users, user), history, seen, targets)
            for time, user, history, seen, targets in cohort(data, 2, sample_size(dataset, 2))
            if user in train_users_set]
    print(f"Train: {y.shape[0]} users, {y.shape[1]} {item_name}, {y.nnz} pairs. "
          f"Test: {len(rows)} users.", flush=True)
    counts = (weekly_counts(data) if dataset == "gowalla"
              else matrix(data, days=bin_days(dataset)))
    time_vectors = project(normalize(np.log1p(counts)), rank=RANK, power=.5)
    results = {"Raw SVD": evaluate(rows, user_vectors, item_vectors)}
    matched, target, cross_users, cross_items, cross_head = cross_svd(y, rows)
    matched_results = {"Raw SVD": evaluate(matched, user_vectors, item_vectors[target])}
    variants = {"Frozen SVD": item_vectors, "Frozen time": time_vectors}
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        variants[f"Random {seed}"] = normalize(rng.standard_normal(time_vectors.shape))
    for model, vectors in variants.items():
        print(f"Fitting {model}", flush=True)
        head = fit_head(y, user_vectors, vectors)
        results[model] = evaluate(rows, user_vectors, vectors, head)
        restricted = Head(head.W, head.user_bias, head.item_bias[target])
        matched_results[model] = evaluate(matched, user_vectors, vectors[target], restricted)
    save_results(results, output, dataset, item_name)
    matched_results["Frozen cross-SVD"] = evaluate(matched, cross_users, cross_items, cross_head)
    cross_output = output / "cross_svd"
    cross_output.mkdir(exist_ok=True)
    save_results(matched_results, cross_output, f"{dataset} target half", item_name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=DATASETS, default="gowalla")
    h4(parser.parse_args().dataset)


if __name__ == "__main__":
    main()
