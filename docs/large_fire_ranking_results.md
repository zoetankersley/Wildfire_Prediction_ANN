# Large-fire watch list: 2020 replay

We trained on 2016–2018 fires, left 2019 as a gap, and scored 10,200 fires discovered in 2020. Of those, 98 eventually reached 1,000 acres. We used discovery location and season plus landscape and station data, excluding full-day weather, weather normals, satellite greenness, and owner metadata. At the end of each discovery day, we replayed reviewing the top 10%, rounded up to a whole fire. That flagged 1,195 fires overall (11.7%).

| Daily ranking | Large fires caught | Share of large fires caught |
|---|---:|---:|
| Random review at the same daily budget (expected) | ~11 | 10.9% |
| Discovery location and season | ~21 | 21.5% |
| Add terrain and land cover | 30 | 30.6% |
| Add nearby station counts | ~31 | 31.1% |

Terrain and land cover accounted for most of the observed gain over location and season. Station counts added about half a fire in this replay. Fractional counts average over ties at the daily cutoff. About 1 in 39 flags in the full model reached 1,000 acres. This historical replay uses all recorded discoveries for each day and may revisit regions seen in training. Its snapshot of landscape and station data still needs to be checked against what was available in 2020. Live testing would require timestamped incoming reports and feature values available at scoring time.

Run `OMP_NUM_THREADS=1 python -m src.rank_forward` with the rebuilt audited parquet. [Saved forward-test results](../results/large_fire_ranking_forward.json)
