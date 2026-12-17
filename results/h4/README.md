# H4. Билинейная модель с фиксированными эмбеддингами

[Ноутбук H4](../../H4.ipynb) использует текущий протокол 80/10/10. Сравнение по полному каталогу включает обычное SVD, Frozen SVD, Frozen time и три случайных контроля. В сравнении по второй половине каталога добавляется Frozen cross-SVD. Внутри каждого сравнения модели используют одинаковых тестовых пользователей, цели и кандидатов.

| Данные | Полный каталог | Вторая половина каталога |
|---|---|---|
| RetailRocket | [Метрики](retailrocket/metrics.csv) · [Все](retailrocket/all_items.png) · [Новые](retailrocket/new_items.png) | [Метрики](retailrocket/cross_svd/metrics.csv) · [Все](retailrocket/cross_svd/all_items.png) · [Новые](retailrocket/cross_svd/new_items.png) |
| Amazon, категории | [Метрики](amazon/metrics.csv) · [Все](amazon/all_categories.png) · [Новые](amazon/new_categories.png) | [Метрики](amazon/cross_svd/metrics.csv) · [Все](amazon/cross_svd/all_categories.png) · [Новые](amazon/cross_svd/new_categories.png) |
| Amazon, ASIN | [Метрики](asin/metrics.csv) · [Все](asin/all_items.png) · [Новые](asin/new_items.png) | [Метрики](asin/cross_svd/metrics.csv) · [Все](asin/cross_svd/all_items.png) · [Новые](asin/cross_svd/new_items.png) |
| Last.fm | [Метрики](lastfm/metrics.csv) · [Все](lastfm/all_artists.png) · [Новые](lastfm/new_artists.png) | [Метрики](lastfm/cross_svd/metrics.csv) · [Все](lastfm/cross_svd/all_artists.png) · [Новые](lastfm/cross_svd/new_artists.png) |
| Beauty | [Метрики](beauty/metrics.csv) · [Все](beauty/all_items.png) · [Новые](beauty/new_items.png) | [Метрики](beauty/cross_svd/metrics.csv) · [Все](beauty/cross_svd/all_items.png) · [Новые](beauty/cross_svd/new_items.png) |
| MovieLens 20M | [Метрики](movielens/metrics.csv) · [Все](movielens/all_films.png) · [Новые](movielens/new_films.png) | [Метрики](movielens/cross_svd/metrics.csv) · [Все](movielens/cross_svd/all_films.png) · [Новые](movielens/cross_svd/new_films.png) |
| Gowalla | [Метрики](gowalla/metrics.csv) · [Все](gowalla/all_places.png) · [Новые](gowalla/new_places.png) | [Метрики](gowalla/cross_svd/metrics.csv) · [Все](gowalla/cross_svd/all_places.png) · [Новые](gowalla/cross_svd/new_places.png) |

## Результаты

На полном каталоге Frozen time опережает все три случайных контроля на Gowalla в обоих режимах и на MovieLens для новых целей. Во всех трёх парных сравнениях для этих режимов нижняя граница 95% бутстреп-интервала выше нуля. Интервалы приведены без поправки на множественные сравнения.

В сравнении на второй половине каталога Frozen cross-SVD получает наибольшее NDCG@10 на Amazon ASIN, Beauty и Last.fm для всех целей и на MovieLens для новых целей.

Для пересчёта установите `rerun = True` в ноутбуке. Один набор можно запустить командой `python3 -m src.frozen_bilinear --dataset gowalla`, заменив `gowalla` на нужный ключ. [Пути к исходным данным](../../README.md#как-запустить)

[Ранние результаты](../frozen_bilinear/README.md) относятся к предыдущему протоколу. H4 использует один временной срез на набор и одну случайную разбивку каталога для cross-SVD.
