"""H1 и H3. Все модели получают одинаковые истории и кандидатов."""
import numpy as np
import pandas as pd

from .baselines import markov, transition, ppmi
from .data import bin_days, sample_size, ROOT, SEEDS, prepare, matrix, normalize, project, cohort, stream, ndcg, sims

OUT = ROOT / "results" / "archive"
WEIGHTS = (0, 0.5, 2, 8, 32, 128, 512)


def profiles(x, seed):
    rng = np.random.default_rng(seed)
    z = project(x)
    shuffle = project(rng.permuted(x, axis=1))
    random = normalize(rng.standard_normal(z.shape, dtype=np.float32))

    margin = permute_events(x, rng)
    return {"Count": z, "Shuffle": shuffle, "Random": random, "Margin": project(margin)}


def permute_events(x, rng):
    # Переставляем интервалы между событиями, сохраняя обе суммы.
    row, col = np.nonzero(x)
    times = np.repeat(col, x[row, col].astype(int))
    rng.shuffle(times)
    margin = np.zeros_like(x)
    np.add.at(margin, (np.repeat(row, x[row, col].astype(int)), times), 1)
    assert np.array_equal(margin.sum(0), x.sum(0))
    assert np.array_equal(margin.sum(1), x.sum(1))
    return margin


def tune(data, rows, vectors):
    # Общий вес для всех вариантов. Валидация не пересекается с тестом.
    records = []
    for q, pop in stream(data, rows):
        _, _, history, seen, targets = q
        for model, z in vectors.items():
            sim = sims(z, history)
            for w in WEIGHTS:
                value = ndcg(pop + w * sim, targets, seen)
                records.append((model, w, *value))
    df = pd.DataFrame(records, columns=["model", "weight", "all", "new"])
    return df.groupby(["weight", "model"]).mean().unstack()


def interval(diff):
    # Парный бутстреп по пользователям.
    rng = np.random.default_rng(42)
    means = [rng.choice(diff, (100, len(diff))).mean(axis=1) for _ in range(20)]
    return np.quantile(np.concatenate(means), [.025, .975])


def evaluate(data, rows, vectors, weight, seed, new_weight=None, transitions=None, baskets=None):
    result = []
    for q, pop in stream(data, rows):
        _, user, h, seen, t = q
        if seed == SEEDS[0]:
            repeat = pop.copy()
            items, freq = np.unique(h, return_counts=True)
            repeat[items] += 32 * np.log1p(freq)
            result.append((user, seed, "Pop", *ndcg(pop, t, seen)))
            result.append((user, seed, "RepeatPop", *ndcg(repeat, t, seen)))
            if transitions is not None:
                _, score = transition(transitions, baskets[user], pop)
                result.append((user, seed, "Markov", *ndcg(score, t, seen)))
        for model, z in vectors.items():
            if seed != SEEDS[0] and model in ("Count", "Binary", "Log", "Wide"):
                continue
            sim = sims(z, h)
            w = weight[model] if isinstance(weight, dict) else weight
            all_score, new = ndcg(pop + w * sim, t, seen)
            if new_weight is not None and new_weight[model] != w:
                new = ndcg(pop + new_weight[model] * sim, t, seen)[1]
            result.append((user, seed, model, all_score, new))
    return pd.DataFrame(result, columns=["user", "seed", "model", "all", "new"])


def average(frame, mode):
    return frame.groupby(["user", "model"])[mode].mean().unstack().dropna()


def h1(name):
    data = prepare(name)
    days = bin_days(name)
    x = matrix(data, days, "count")
    valid = cohort(data, 2, sample_size(name, 2))
    baskets = {}
    test = cohort(data, 3, sample_size(name, 3), baskets)
    print(name, "Markov", flush=True)
    transitions = markov(data)
    print(name, "PPMI", flush=True)
    z = ppmi(data)
    folder = OUT / "h1" / "count" / name
    folder.mkdir(parents=True, exist_ok=True)
    scores = []
    for seed in SEEDS:
        print(name, seed, flush=True)
        vectors = profiles(x, seed)
        if seed == SEEDS[0]:
            vectors["PPMI"] = z
            grid = tune(data, valid, vectors)
            weights = {}
            for mode in ("all", "new"):
                file = "validation.csv" if mode == "all" else "validation_new.csv"
                grid[mode].to_csv(folder / file)
                common = grid[mode].drop(columns="PPMI").mean(axis=1).idxmax()
                weights[mode] = dict.fromkeys(vectors, common)
                weights[mode]["PPMI"] = grid[mode].PPMI.idxmax()
            # Count40 участвует только в сравнении, не в выборе веса.
            vectors["Count40"] = project(matrix(data, days, prefix_only=True))
            for mode in ("all", "new"):
                weights[mode]["Count40"] = weights[mode]["Count"]
            print(weights, flush=True)
        scores.append(evaluate(data, test, vectors, weights["all"], seed,
                               weights["new"], transitions, baskets))
    frame = pd.concat(scores, ignore_index=True)
    frame.to_csv(folder / "users.csv.gz", index=False)
    result = []
    for mode in ("all", "new"):
        table = average(frame, mode)
        for model in table:
            diff = table.Count - table[model]
            result.append((name, mode, len(table), weights[mode].get(model), model, table[model].mean(),
                           diff.mean(), *interval(diff)))
    df = pd.DataFrame(result, columns=["dataset", "mode", "users", "weight", "model",
                                       "ndcg", "count_minus_model", "low", "high"])
    df = df.round(13)
    df.loc[df.model.isin(["Count","Shuffle","Margin"]), "profile_cut"] = 0.8
    df.loc[df.model == "Count40", "profile_cut"] = 0.4
    df.to_csv(folder / "summary.csv", index=False)
    return df


def h3(name):
    """Сравниваем сдвиг NDCG между настоящим и перемешанным календарём."""
    source = OUT / "h1" / "count" / name
    path = source / "summary.csv"
    summary = pd.read_csv(path) if path.exists() else pd.DataFrame()
    # В старом расчёте H1 профили строились только по первым 40%.
    current = "profile_cut" in summary and "Count40" in summary.model.values
    if not current or not (source / "users.csv.gz").exists():
        summary = h1(name)
    weight = summary.query("model == 'Count' and mode == 'all'").weight.iloc[0]
    count = average(pd.read_csv(source / "users.csv.gz"), "all")
    data = prepare(name)
    test = cohort(data, 3, sample_size(name, 3))
    days = bin_days(name)
    settings = [("Binary", days, "binary"), ("Log", days, "log_count"), ("Wide", 2*days, "count")]
    frames = []
    for seed in SEEDS:
        print(name, seed, flush=True)
        vectors = {}
        for label, width, mode in settings:
            x = matrix(data, width, mode)
            if seed == SEEDS[0]:
                vectors[label] = project(x)
            rng = np.random.default_rng(seed)
            vectors[label+"Shuffle"] = project(rng.permuted(x, axis=1))
        frames.append(evaluate(data, test, vectors, weight, seed))
    scores = average(pd.concat(frames), "all")
    assert scores.index.equals(count.index)
    base = count.Count - count.Shuffle
    result = [(name, "Count", days, count.Count.mean(), count.Shuffle.mean(), base.mean(), 0, 0, 0)]
    for label, width, _ in settings:
        real, shuffled = scores[label], scores[label+"Shuffle"]
        effect = real - shuffled
        diff = effect - base
        result.append((name, label, width, real.mean(), shuffled.mean(), effect.mean(),
                       diff.mean(), *interval(diff)))
    df = pd.DataFrame(result, columns=["dataset", "variant", "days", "ndcg", "shuffle",
                                       "effect", "vs_count", "low", "high"])
    folder = OUT / "h3" / "count" / name
    folder.mkdir(exist_ok=True, parents=True)
    df = df.round(13)
    df.to_csv(folder / "summary.csv", index=False)
    return df


def gowalla_hours(independent=False):
    """На тех же новых местах сравниваем дни и часы недели в UTC."""
    data = prepare("gowalla")
    folder = OUT / "h3" / "count" / "gowalla"
    folder.mkdir(exist_ok=True, parents=True)
    valid = cohort(data, 2, sample_size("gowalla", 2))
    test = cohort(data, 3, sample_size("gowalla", 3))
    hours = weekly_counts(data)

    def embed(x):
        return project(normalize(np.log1p(x)), rank=32, power=.5)

    result = []
    suffix = "_tuned" if independent else ""
    for label, x in [("Day", matrix(data, 1, prefix_only=True)), ("Hour", hours)]:
        print(label, flush=True)
        real = embed(x)
        scores = []
        for seed in SEEDS:
            rng = np.random.default_rng(seed)
            vectors = {"Profile": real, "Shuffle": embed(rng.permuted(x, axis=1)),
                       "Margin": embed(permute_events(x, rng)),
                       "Random": normalize(rng.standard_normal(real.shape, dtype=np.float32))}
            if seed == SEEDS[0]:
                grid = tune(data, valid, vectors)["new"]
                grid.to_csv(folder / f"{label}_validation.csv")
                common = grid.mean(axis=1).idxmax()
                weight = grid.idxmax().to_dict() if independent else dict.fromkeys(vectors, common)
            scores.append(evaluate(data, test, vectors, weight, seed))
        table = average(pd.concat(scores), "new")
        table.to_csv(folder / f"{label}{suffix}_users.csv.gz")
        for model in ["Profile", "Shuffle", "Margin", "Random", "Pop"]:
            diff = table.Profile - table[model]
            result.append((label, len(table), weight.get(model), model, table[model].mean(),
                           diff.mean(), *interval(diff)))
    df = pd.DataFrame(result, columns=["bins","users","weight","model","ndcg",
                                      "profile_minus_model","low","high"])
    if independent:
        compare_hours()
    df.to_csv(folder / f"hours{suffix}.csv", index=False)
    return df


def diagnostics():
    """RetailRocket. Чувствительность на валидации, ранги и длины историй на тесте."""
    name = "retailrocket"
    data = prepare(name)
    x = matrix(data, 1)
    source = OUT / "h1" / "count" / name
    folder = OUT / "h3" / "count" / name
    weight = pd.read_csv(source / "summary.csv").query("model == 'Count' and mode == 'all'").weight.iloc[0]
    valid = cohort(data, 2, sample_size(name, 2))
    test = cohort(data, 3, sample_size(name, 3))
    scores = []
    for rank, power in [(8, 1), (16, 1), (32, 1), (16, .5), (16, 0)]:
        print(rank, power, flush=True)
        z = project(x, rank, power)
        values = [ndcg(pop + weight*sims(z, q[2]), q[4], q[3])[0] for q, pop in stream(data, valid)]
        scores.append((rank, power, len(valid), np.mean(values)))
    pd.DataFrame(scores, columns=["rank", "power", "users", "ndcg"]).to_csv(folder/"svd.csv", index=False)

    real = project(x)
    shuffled = project(np.random.default_rng(42).permuted(x, axis=1))
    ranks = []
    for q, pop in stream(data, test):
        pair = []
        for z in [real, shuffled]:
            score = pop + weight*sims(z, q[2])
            for j in q[4]:
                pair.append(1 + np.count_nonzero(score > score[j]) + np.count_nonzero(score[:j] == score[j]))
        ranks.extend(np.array(pair).reshape(2, -1).T)
    a, b = np.array(ranks).T
    pd.DataFrame([dict(targets=len(a), changed=(a!=b).mean(), hit_changed=((a<=10)!=(b<=10)).mean())]).to_csv(folder/"ranks.csv",index=False)

    table = average(pd.read_csv(source/"users.csv.gz"), "all")
    lengths = pd.Series({q[1]: len(q[2]) for q in test})
    groups = pd.cut(lengths, [0,4,19,20], labels=["1–4","5–19","20+"])
    history = table.groupby(groups, observed=True)[["Count","Shuffle","RepeatPop"]].mean()
    history["users"] = groups.value_counts()
    history.to_csv(folder/"history.csv", index_label="events")

    # Самый популярный товар и два ближайших соседа до начала валидации.
    anchor = x.sum(axis=1).argmax()
    similarity = real @ real[anchor]
    similarity[anchor] = -1
    items = np.r_[anchor, np.argsort(-similarity)[:2]]
    pd.DataFrame(x[items].T, columns=data["names"][items]).to_csv(folder/"neighbors.csv", index=False)


def weekly_counts(data, *, prefix_only=True):
    stop = data["cuts"][1 if prefix_only else 2]
    ids = data["i"][:stop]
    hour = (data["t"][:stop] // 3600000 + 72) % 168  # 01.01.1970 — четверг
    hours = np.zeros((len(data["names"]), 168), np.float32)
    keep = ids >= 0
    np.add.at(hours, (ids[keep], hour[keep]), 1)

    return hours


def geography():
    """Проверка интерпретации. Предсказываем зону долготы нового места."""
    from .data import FILES
    from .baselines import logistic

    data = prepare("gowalla")
    file = next(ROOT/"data"/p for p in FILES["gowalla"] if (ROOT/"data"/p).exists())
    locations = pd.read_csv(file, header=None, sep="\t", usecols=[3, 4])
    longitude = locations.groupby(4)[3].median().reindex(data["names"].astype(int))
    y = np.digitize(longitude, [-100, -85, -60, -30, 30, 60])
    x = weekly_counts(data)
    rng = np.random.default_rng(42)
    keep = np.flatnonzero(np.bincount(y)[y] >= 50)
    groups = np.array_split(rng.permutation(keep), 5)
    results = []
    for label, counts in [("Hour", x), ("Shuffle", rng.permuted(x, axis=1))]:
        z = project(normalize(np.log1p(counts)), rank=32, power=.5)
        z = np.column_stack([np.ones(len(z)), z])
        predicted = np.zeros(len(y), int)
        baseline = predicted.copy()
        for test in groups:
            train = np.setdiff1d(keep, test)
            classes = np.unique(y[train])
            weights = [logistic(z[train], (y[train] == c).astype(float)) for c in classes]
            predicted[test] = classes[(z[test] @ np.array(weights).T).argmax(1)]
            baseline[test] = np.bincount(y[train]).argmax()
        results.append((label, len(keep), (predicted[keep] == y[keep]).mean(),
                        (baseline[keep] == y[keep]).mean()))
    df = pd.DataFrame(results, columns=["model","places","accuracy","majority"])
    df.to_csv(OUT/"h3"/"count"/"gowalla"/"geo.csv", index=False)
    return df

def positive_weight(name, mode):
    """Если общий вес нулевой, отдельно показываем лучший ненулевой вес по валидации."""
    folder = OUT / "h1" / "count" / name
    file = "validation.csv" if mode == "all" else "validation_new.csv"
    grid = pd.read_csv(folder / file, index_col=0).drop(columns="PPMI")
    weight = grid.loc[grid.index > 0].mean(axis=1).idxmax()
    data = prepare(name)
    x = matrix(data, bin_days(name))
    test = cohort(data, 3, sample_size(name, 3))
    scores = [evaluate(data, test, profiles(x, seed), weight, seed) for seed in SEEDS]
    table = average(pd.concat(scores), mode)
    diff = table.Count - table.Shuffle
    low, high = interval(diff)
    return dict(dataset=name, mode=mode, weight=weight, pop=table.Pop.mean(),
                count=table.Count.mean(), shuffle=table.Shuffle.mean(),
                delta=diff.mean(), low=low, high=high)

def compare_hours():
    folder = OUT/"h3"/"count"/"gowalla"
    day, hour = [pd.read_csv(folder/f"{key}_tuned_users.csv.gz", index_col=0).Profile
                 for key in ["Day", "Hour"]]
    assert day.index.equals(hour.index)
    diff = hour - day
    low, high = interval(diff)
    result = dict(users=len(day), day=day.mean(), hour=hour.mean(),
                  delta=diff.mean(), low=low, high=high)
    pd.DataFrame([result]).to_csv(folder/"hour_vs_day.csv", index=False)
