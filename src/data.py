"""Общие данные, история до прогноза и NDCG@10."""
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

FILES = {
    "beauty": ("raw/beauty/ratings_Beauty.csv",),
    "movielens": ("raw/movielens/ratings.csv", "raw/movielens/ml-20m/ratings.csv"),
    "gowalla": ("raw/gowalla/loc-gowalla_totalCheckins.txt.gz", "raw/gowalla/loc-gowalla_totalCheckins.txt",
                "raw/gowalla/gowalla.txt"),
    "retailrocket": ("raw/retailrocket/events.csv", "events.csv"),
    "amazon": ("raw/amazon/amazon-purchases.csv", "Amazon1.0/amazon-purchases.csv"),
    "lastfm": ("raw/lastfm/userid-timestamp-artid-artname-traid-traname.tsv",),
}


def load_events(dataset, path=None, *, root="data", item_col=None,
                event="view", start=None, end=None):
    """События в интервале [start, end), упорядоченные по времени."""
    if dataset not in FILES:
        raise ValueError(f"Unknown dataset: {dataset}")
    if path is None:
        candidates = [Path(root) / name for name in FILES[dataset]]
        path = next((p for p in candidates if p.is_file()), None)
        if path is None:
            raise FileNotFoundError(f"Expected one of {candidates}")
    if dataset == "gowalla":
        df = pd.read_csv(path, sep="\t", header=None, usecols=[0, 1, 4])
        df.columns = ["user_id", "timestamp", "item_id"]
        df["timestamp"] = pd.to_datetime(df.timestamp, utc=True, errors="coerce")
        df["event_type"] = "checkin"
    elif dataset in ("beauty", "movielens"):
        if dataset == "beauty":
            df = pd.read_csv(path, header=None, usecols=[0, 1, 3], dtype={0: str, 1: str})
        else:
            df = pd.read_csv(path, usecols=["userId", "movieId", "timestamp"])
        df.columns = ["user_id", "item_id", "timestamp"]
        df["timestamp"] = pd.to_datetime(df.timestamp, unit="s", utc=True, errors="coerce")
        df["event_type"] = "rating"
    elif dataset == "retailrocket":
        df = pd.read_csv(path, usecols=["visitorid", "itemid", "timestamp", "event"])
        df = df.loc[df.event.eq(event)].rename(columns={
            "visitorid": "user_id", "itemid": "item_id", "event": "event_type"})
        df["timestamp"] = pd.to_datetime(df.timestamp, unit="ms", errors="coerce", utc=True)
    else:
        if dataset == "amazon":
            names = {"Survey ResponseID": "user_id", item_col or "Category": "item_id",
                     "Order Date": "timestamp"}
            df = pd.read_csv(path, usecols=list(names), dtype="string").rename(columns=names)
            df["event_type"] = "purchase"
        else:
            cols = ["user_id", "timestamp", "artist_id", "artist", "track_id", "track"]
            key = item_col or "artist"
            if key not in cols[2:]:
                raise ValueError(f"Unknown Last.fm item column: {key}")
            df = pd.read_csv(path, sep="\t", header=None, names=cols, quoting=3,
                             usecols=["user_id", "timestamp", key], dtype="string")
            df = df.rename(columns={key: "item_id"})
            df["event_type"] = "listen"
        for col in ("user_id", "item_id"):
            df[col] = df[col].str.strip().replace("", pd.NA)
        df["timestamp"] = pd.to_datetime(df.timestamp, format="mixed", errors="coerce", utc=True)
    df = df[["user_id", "item_id", "timestamp", "event_type"]]
    original = len(df)
    df = df.dropna()
    invalid = original - len(df)
    if start is not None:
        df = df[df.timestamp >= pd.to_datetime(start, utc=True)]
    if end is not None:
        df = df[df.timestamp < pd.to_datetime(end, utc=True)]
    df = df.sort_values("timestamp", kind="stable", ignore_index=True)
    df.attrs.update(invalid=invalid, outside_dates=original - invalid - len(df))
    return df



def normalize(rows):
    return rows / np.maximum(np.linalg.norm(rows, axis=1, keepdims=True), 1e-12)


ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "data" / "h1_cache"
DAY = 86400_000
SEEDS = (42, 43, 44)


def music(path):
    # Читаем 19 млн прослушиваний по частям.
    artists, parts = {}, []
    for part in pd.read_csv(path, sep="\t", header=None, usecols=[0,1,3], quoting=3,
                            chunksize=500000, dtype="string", on_bad_lines="skip"):
        part.columns = ["user", "time", "artist"]
        t = pd.to_datetime(part.time, format="ISO8601", errors="coerce", utc=True)
        a = part.artist.str.strip()
        ok = t.dt.year.between(2005, 2009) & a.notna() & a.ne("") & part.user.notna()
        code, names = pd.factorize(a[ok])
        lookup = np.array([artists.setdefault(k, len(artists)) for k in names], np.int32)
        parts.append(pd.DataFrame(dict(time=t[ok].array.asi8 // 1000000,
                                       user=part.user[ok].str[-6:].to_numpy(dtype=np.int32),
                                       item=lookup[code])))
    events = pd.concat(parts, ignore_index=True).sort_values("time", kind="stable")
    return events, np.array(list(artists), dtype=object)


def prepare(name):
    dataset = "amazon" if name == "asin" else name
    paths = [ROOT / "data" / p for p in FILES[dataset]]
    path = next((p for p in paths if p.exists()), paths[0])
    CACHE.mkdir(parents=True, exist_ok=True)
    file = CACHE / f"{name}.npz"
    with path.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    if file.exists():
        with np.load(file) as saved:
            if str(saved["sha"]) == digest:
                return dict(saved)
    if name == "lastfm":
        events, names = music(path)
    else:
        params = dict(start="2018-01-01", end="2023-01-01") if dataset == "amazon" else {}
        if name == "asin":
            params["item_col"] = "ASIN/ISBN (Product Code)"
        df = load_events(dataset, path, **params)
        ids, names = pd.factorize(df.item_id, sort=True)
        events = pd.DataFrame(dict(time=df.timestamp.array.as_unit("ms").asi8,
                                   item=ids.astype(np.int32),
                                   user=pd.factorize(df.user_id)[0].astype(np.int32)))
        names = np.asarray(names)
        del df
    t = events.time.to_numpy()
    bounds = t[0] + (int(t[-1])-int(t[0])+1)*np.array([0,40,80,90,100])//100
    if name in EXTRA:
        # Из-за редких ранних событий режем по квантилям, не разделяя корзину.
        bounds[1:4] = t[len(t)*np.array([40, 80, 90])//100]
    cuts = t.searchsorted(bounds)
    item = events.item.to_numpy()
    freq = np.bincount(item[:cuts[1]], minlength=len(names))
    cat = np.flatnonzero(freq)
    if name in ("asin", "beauty", "gowalla"):
        cat = np.sort(cat[np.argsort(-freq[cat], kind="stable")[:20000]])
    mapping = np.full(len(names), -1, np.int32)
    mapping[cat] = np.arange(len(cat))
    data = dict(t=t, u=events.user.to_numpy(), i=mapping[item], names=names[cat].astype(str),
                bounds=bounds, cuts=cuts, sha=digest, original_catalog=int((freq>0).sum()))
    np.savez(file, **data)
    return data


def matrix(data, days, mode="count", *, prefix_only=False):
    """H1 использует все события до валидации. Для H2 нужен ранний префикс."""
    boundary = 1 if prefix_only else 2
    stop = data["cuts"][boundary]
    assert data["t"][stop-1] < data["bounds"][boundary]
    bins = (data["t"][:stop]-data["bounds"][0]) // (days*DAY)
    x = np.zeros((len(data["names"]), int(bins.max())+1), np.float32)
    # У товаров вне каталога индекс -1. Их нельзя записывать в последнюю строку.
    ids = data["i"][:stop]
    keep = ids >= 0
    np.add.at(x, (ids[keep], bins[keep].astype(int)), 1)
    assert int(x.sum(dtype=np.float64)) == keep.sum()
    if mode == "binary":
        return np.minimum(x, 1)
    return np.log1p(x) if mode == "log_count" else x


def project(x, rank=16, power=1):
    # XV = UΣ. Собственные векторы XᵀX считаем в пространстве интервалов.
    values, v = np.linalg.eigh(x.astype(float).T @ x)
    basis = v[:, values > values.max() * 1e-12][:, -rank:]
    z = x @ basis
    if power != 1:
        z *= values[-basis.shape[1]:] ** ((power-1)/2)
    return np.ascontiguousarray(normalize(z), dtype=np.float32)


def cohort(data, period, limit, baskets=None):
    """По одному прогнозу на пользователя с историей. 2 — валидация, 3 — тест."""
    time, user, item = data["t"], data["u"], data["i"]
    lo, hi = data["cuts"][period:period + 2]
    users = np.unique(user[lo:hi][item[lo:hi] >= 0])
    if limit and len(users) > limit:
        rng = np.random.default_rng(1727 + period)
        users = rng.choice(users, limit, replace=False)

    # Сортируем по пользователю, сохраняя порядок событий внутри истории.
    valid = np.flatnonzero((item[:hi] >= 0) & np.isin(user[:hi], users))
    pos = valid[np.argsort(user[valid], kind="stable")]
    cuts = np.r_[0, np.flatnonzero(np.diff(user[pos])) + 1, len(pos)]
    rows = []
    for a, b in zip(cuts[:-1], cuts[1:]):
        p = pos[a:b]
        target_time = time[p[-1]]
        j = np.searchsorted(time[p], target_time)
        if j == 0:
            continue
        if baskets is not None:
            last = np.searchsorted(time[p], time[p[j-1]])
            baskets[int(user[p[-1]])] = np.unique(item[p[last:j]])
        history = item[p[max(j-20, 0):j]]
        seen = np.unique(item[p[:j]])
        targets = np.unique(item[p[j:]])
        rows.append((target_time, int(user[p[-1]]), history, seen, targets))
    return sorted(rows, key=lambda row: row[0])


def stream(data, rows, details=False):
    """Считаем популярность по всем событиям строго до момента прогноза."""
    time, item = data["t"], data["i"]
    targets = np.array([row[0] for row in rows])
    stops = time.searchsorted(targets)
    starts = time.searchsorted(targets - 7 * DAY)
    counts = np.zeros(len(data["names"]), np.int32)
    recent = counts.copy()
    last = left = 0
    for row, stop, start in zip(rows, stops, starts):
        if stop != last:
            added = item[last:stop]
            added = added[added >= 0]
            expired = item[left:start]
            np.add.at(counts, added, 1)
            np.add.at(recent, added, 1)
            np.subtract.at(recent, expired[expired >= 0], 1)
            last, left = stop, start
            pop = np.log1p(counts.astype(np.float32)) + np.log1p(recent.astype(np.float32))
        if details:
            yield row, pop, counts, recent
        else:
            yield row, pop


DISCOUNT = 1 / np.log2(np.arange(2, 12))


def ndcg(scores, targets, seen):
    """Возвращаем NDCG@10 для всех целей и отдельно для новых."""
    dcg = new_dcg = 0.
    n_new = 0
    previous = scores[seen]
    for j in targets:
        value = scores[j]
        # При равенстве выше стоит меньший индекс.
        rank = 1 + np.count_nonzero(scores > value) + np.count_nonzero(scores[:j] == value)
        if rank <= 10:
            dcg += DISCOUNT[rank-1]
        if j not in seen:
            n_new += 1
            ahead = (previous > value) | ((previous == value) & (seen < j))
            new_rank = rank - np.count_nonzero(ahead)
            if new_rank <= 10:
                new_dcg += DISCOUNT[new_rank-1]
    all_score = dcg / DISCOUNT[:len(targets)].sum()
    new_score = new_dcg / DISCOUNT[:n_new].sum() if n_new else np.nan
    return all_score, new_score


def sims(z, history):
    profile = z[history].mean(0)
    return z @ (profile / max(np.linalg.norm(profile), 1e-12))


EXTRA = ("beauty", "movielens", "gowalla")
DATASETS = ("retailrocket", "amazon", "asin", "lastfm") + EXTRA


def bin_days(name):
    if name in ("retailrocket", "gowalla"):
        return 1
    return 30 if name in ("beauty", "movielens") else 7


def sample_size(name, period):
    if name in ("retailrocket", "movielens", "gowalla"):
        return 3000 if period == 2 else 15000
    return None


def dataset_stats(name):
    """Доля событий тестового периода внутри каталога и повторы среди целей."""
    data = prepare(name)
    start = data["cuts"][3]
    rows = cohort(data, 3, sample_size(name, 3))
    total = sum(len(q[4]) for q in rows)
    repeats = sum(np.isin(q[4], q[3]).sum() for q in rows)
    return dict(dataset=name, catalog=len(data["names"]), users=len(rows),
                coverage=(data["i"][start:] >= 0).mean(), targets=total,
                repeated=repeats / total, baskets=sum(len(q[4])>1 for q in rows))


def save_tables(folder, names, output):
    """Сохраняем несколько связанных таблиц с разными столбцами в один JSON."""
    import json
    tables = {name: pd.read_csv(folder / f"{name}.csv").astype(object)
              for name in names}
    rows = {key: table.where(table.notna(), None).to_dict("records")
            for key, table in tables.items()}
    output.write_text(json.dumps(rows, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
