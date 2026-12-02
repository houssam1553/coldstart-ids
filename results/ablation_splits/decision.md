# Pilot decision: **STRONG GO**

Rule: some non-oracle strategy beats dedup-random by >= 0.02 in the primary metric at a budget <= 50 on either dataset.

## nf_ton_iot_v3  (roc_auc) - GO (BH-significant)

Oracle's best gap over dedup-random at <= budget: +0.0333  -> headroom for selection exists
dedup-random single-class labelled sets, by budget: 10: 0%, 20: 0%, 50: 0%, 100: 0%, 200: 0%

| strategy | learner | B | baseline | strategy | Δ mean | 95% CI | wins | q |
|---|---|---|---|---|---|---|---|---|
| typiclust | rf | 20 | 0.7457 | 0.8246 | +0.0789 | [+0.0461, +0.1168] | 10 | 0.0195 |
| kmeans_centroids | rf | 20 | 0.7457 | 0.8118 | +0.0661 | [+0.0323, +0.1065] | 10 | 0.0195 |
| typiclust | rf | 50 | 0.7743 | 0.8277 | +0.0534 | [+0.0191, +0.1019] | 9 | 0.082 |
| kmeans_centroids | rf | 50 | 0.7743 | 0.8201 | +0.0458 | [+0.0032, +0.1030] | 7 | 0.231 |
| typiclust | rf | 10 | 0.7650 | 0.7995 | +0.0346 | [+0.0140, +0.0537] | 7 | 0.137 |

### Secondary metric: pr_auc_attack (best gains, not part of the rule)

| strategy | learner | B | baseline | strategy | Δ mean | 95% CI | wins | q |
|---|---|---|---|---|---|---|---|---|
| typiclust | rf | 20 | 0.7099 | 0.8037 | +0.0938 | [+0.0623, +0.1291] | 10 | 0.0195 |
| kmeans_centroids | rf | 20 | 0.7099 | 0.7840 | +0.0741 | [+0.0354, +0.1203] | 10 | 0.0195 |
| typiclust | rf | 50 | 0.7553 | 0.8133 | +0.0580 | [+0.0278, +0.0891] | 8 | 0.0419 |
| kmeans_centroids | rf | 50 | 0.7553 | 0.7947 | +0.0395 | [+0.0062, +0.0820] | 7 | 0.168 |
| margin | rf | 20 | 0.7099 | 0.7412 | +0.0313 | [-0.0138, +0.0708] | 8 | 0.29 |

### Secondary metric: recall_at_1pct_fpr (best gains, not part of the rule)

| strategy | learner | B | baseline | strategy | Δ mean | 95% CI | wins | q |
|---|---|---|---|---|---|---|---|---|
| kmeans_centroids | rf | 50 | 0.1525 | 0.2140 | +0.0614 | [+0.0093, +0.1235] | 6 | 0.357 |
| margin | rf | 50 | 0.1525 | 0.2059 | +0.0534 | [-0.0150, +0.1242] | 7 | 0.498 |
| kmeans_centroids | rf | 10 | 0.1542 | 0.1932 | +0.0390 | [-0.0048, +0.0858] | 5 | 0.498 |
| kmeans_centroids | rf | 20 | 0.1536 | 0.1802 | +0.0266 | [+0.0032, +0.0482] | 8 | 0.209 |
| typiclust | rf | 20 | 0.1536 | 0.1664 | +0.0128 | [-0.0202, +0.0470] | 7 | 0.777 |

## nf_unsw_nb15_v3  (roc_auc) - GO (BH-significant)

Oracle's best gap over dedup-random at <= budget: +0.3792  -> headroom for selection exists
dedup-random single-class labelled sets, by budget: 10: 65%, 20: 25%, 50: 0%, 100: 0%, 200: 0%

| strategy | learner | B | baseline | strategy | Δ mean | 95% CI | wins | q |
|---|---|---|---|---|---|---|---|---|
| typiclust | rf | 10 | 0.5921 | 0.9750 | +0.3829 | [+0.2448, +0.4790] | 9 | 0.00977 |
| kmeans_centroids | rf | 10 | 0.5921 | 0.9692 | +0.3771 | [+0.2414, +0.4740] | 9 | 0.00977 |
| margin | rf | 10 | 0.5921 | 0.8054 | +0.2133 | [+0.0840, +0.3437] | 7 | 0.0293 |
| typiclust | rf | 20 | 0.8706 | 0.9793 | +0.1087 | [+0.0131, +0.2360] | 7 | 0.0732 |
| kmeans_centroids | rf | 20 | 0.8706 | 0.9770 | +0.1064 | [+0.0052, +0.2413] | 6 | 0.187 |

### Secondary metric: pr_auc_attack (best gains, not part of the rule)

| strategy | learner | B | baseline | strategy | Δ mean | 95% CI | wins | q |
|---|---|---|---|---|---|---|---|---|
| typiclust | rf | 10 | 0.2043 | 0.8458 | +0.6414 | [+0.4080, +0.8109] | 9 | 0.0117 |
| kmeans_centroids | rf | 10 | 0.2043 | 0.7764 | +0.5721 | [+0.3589, +0.7485] | 9 | 0.0117 |
| margin | rf | 10 | 0.2043 | 0.5028 | +0.2985 | [+0.0922, +0.5157] | 5 | 0.123 |
| typiclust | rf | 20 | 0.6303 | 0.8523 | +0.2220 | [+0.0613, +0.4026] | 6 | 0.126 |
| kmeans_centroids | rf | 20 | 0.6303 | 0.8249 | +0.1946 | [+0.0174, +0.4064] | 8 | 0.209 |

### Secondary metric: recall_at_1pct_fpr (best gains, not part of the rule)

| strategy | learner | B | baseline | strategy | Δ mean | 95% CI | wins | q |
|---|---|---|---|---|---|---|---|---|
| typiclust | rf | 10 | 0.1483 | 0.7325 | +0.5842 | [+0.3530, +0.7677] | 8 | 0.0209 |
| kmeans_centroids | rf | 10 | 0.1483 | 0.5592 | +0.4108 | [+0.1807, +0.6126] | 8 | 0.0209 |
| margin | rf | 10 | 0.1483 | 0.3739 | +0.2255 | [-0.0022, +0.4562] | 5 | 0.234 |
| typiclust | rf | 20 | 0.5031 | 0.7094 | +0.2063 | [+0.0296, +0.3751] | 7 | 0.114 |
| kmeans_centroids | rf | 20 | 0.5031 | 0.6363 | +0.1333 | [-0.0722, +0.3476] | 7 | 0.489 |
