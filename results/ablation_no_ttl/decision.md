# Pilot decision: **STRONG GO**

Rule: some non-oracle strategy beats dedup-random by >= 0.02 in the primary metric at a budget <= 50 on either dataset.

## nf_ton_iot_v3  (roc_auc) - GO (BH-significant)

Oracle's best gap over dedup-random at <= budget: +0.0155  -> little headroom: the dataset may be saturated for selection
dedup-random single-class labelled sets, by budget: 10: 5%, 20: 0%, 50: 0%, 100: 0%, 200: 0%

| strategy | learner | B | baseline | strategy | Δ mean | 95% CI | wins | q |
|---|---|---|---|---|---|---|---|---|
| kmeans_centroids | rf | 50 | 0.9418 | 0.9673 | +0.0255 | [+0.0160, +0.0381] | 10 | 0.00732 |
| typiclust | rf | 50 | 0.9418 | 0.9655 | +0.0236 | [+0.0153, +0.0347] | 10 | 0.00732 |
| typiclust | rf | 20 | 0.9486 | 0.9684 | +0.0198 | [+0.0104, +0.0300] | 10 | 0.00732 |
| kmeans_centroids | rf | 20 | 0.9486 | 0.9667 | +0.0182 | [+0.0092, +0.0273] | 9 | 0.0195 |
| typiclust | rf | 10 | 0.9415 | 0.9540 | +0.0124 | [-0.0012, +0.0274] | 5 | 0.509 |

### Secondary metric: pr_auc_attack (best gains, not part of the rule)

| strategy | learner | B | baseline | strategy | Δ mean | 95% CI | wins | q |
|---|---|---|---|---|---|---|---|---|
| typiclust | rf | 10 | 0.8309 | 0.8703 | +0.0394 | [+0.0092, +0.0755] | 8 | 0.0684 |
| kmeans_centroids | rf | 10 | 0.8309 | 0.8687 | +0.0378 | [+0.0071, +0.0774] | 7 | 0.0977 |
| kmeans_centroids | rf | 50 | 0.8620 | 0.8973 | +0.0353 | [+0.0234, +0.0477] | 10 | 0.00837 |
| typiclust | rf | 50 | 0.8620 | 0.8886 | +0.0266 | [+0.0172, +0.0365] | 10 | 0.00837 |
| kmeans_centroids | rf | 20 | 0.8695 | 0.8867 | +0.0172 | [+0.0086, +0.0253] | 9 | 0.0176 |

### Secondary metric: recall_at_1pct_fpr (best gains, not part of the rule)

| strategy | learner | B | baseline | strategy | Δ mean | 95% CI | wins | q |
|---|---|---|---|---|---|---|---|---|
| typiclust | rf | 10 | 0.4174 | 0.5154 | +0.0980 | [+0.0252, +0.1865] | 9 | 0.0651 |
| kmeans_centroids | rf | 10 | 0.4174 | 0.5094 | +0.0920 | [+0.0020, +0.2106] | 9 | 0.146 |
| kmeans_centroids | rf | 50 | 0.5478 | 0.5996 | +0.0518 | [-0.0005, +0.1015] | 8 | 0.176 |
| margin | rf | 10 | 0.4174 | 0.4408 | +0.0234 | [-0.1044, +0.1738] | 5 | 1 |
| kmeans_centroids | rf | 20 | 0.5171 | 0.5072 | -0.0099 | [-0.1130, +0.0846] | 5 | 0.988 |

## nf_unsw_nb15_v3  (roc_auc) - GO

Oracle's best gap over dedup-random at <= budget: +0.2335  -> headroom for selection exists
dedup-random single-class labelled sets, by budget: 10: 65%, 20: 30%, 50: 20%, 100: 15%, 200: 0%

| strategy | learner | B | baseline | strategy | Δ mean | 95% CI | wins | q |
|---|---|---|---|---|---|---|---|---|
| typiclust | rf | 10 | 0.7368 | 0.9561 | +0.2193 | [+0.0758, +0.3640] | 6 | 0.138 |
| typiclust | rf | 20 | 0.8818 | 0.9899 | +0.1081 | [+0.0091, +0.2462] | 8 | 0.105 |
| kmeans_centroids | rf | 20 | 0.8818 | 0.9891 | +0.1073 | [+0.0077, +0.2482] | 6 | 0.126 |
| kmeans_centroids | rf | 10 | 0.7368 | 0.7661 | +0.0294 | [-0.1328, +0.2032] | 4 | 0.875 |
| kmeans_centroids | rf | 50 | 0.9968 | 0.9970 | +0.0002 | [-0.0013, +0.0018] | 5 | 0.875 |

### Secondary metric: pr_auc_attack (best gains, not part of the rule)

| strategy | learner | B | baseline | strategy | Δ mean | 95% CI | wins | q |
|---|---|---|---|---|---|---|---|---|
| typiclust | rf | 20 | 0.6585 | 0.8938 | +0.2354 | [+0.0563, +0.4442] | 7 | 0.114 |
| kmeans_centroids | rf | 20 | 0.6585 | 0.8857 | +0.2272 | [+0.0499, +0.4418] | 6 | 0.126 |
| typiclust | rf | 10 | 0.4194 | 0.6304 | +0.2110 | [-0.0348, +0.4523] | 6 | 0.252 |
| kmeans_centroids | rf | 50 | 0.9567 | 0.9534 | -0.0033 | [-0.0273, +0.0288] | 3 | 0.387 |
| kmeans_centroids | rf | 10 | 0.4194 | 0.3956 | -0.0239 | [-0.3171, +0.2836] | 4 | 0.873 |

### Secondary metric: recall_at_1pct_fpr (best gains, not part of the rule)

| strategy | learner | B | baseline | strategy | Δ mean | 95% CI | wins | q |
|---|---|---|---|---|---|---|---|---|
| typiclust | rf | 20 | 0.4800 | 0.7892 | +0.3092 | [+0.0978, +0.5224] | 8 | 0.0781 |
| kmeans_centroids | rf | 20 | 0.4800 | 0.7656 | +0.2856 | [+0.0890, +0.4980] | 7 | 0.0916 |
| typiclust | rf | 10 | 0.2994 | 0.3931 | +0.0937 | [-0.1514, +0.3304] | 6 | 0.684 |
| kmeans_centroids | rf | 50 | 0.9098 | 0.9096 | -0.0002 | [-0.0517, +0.0635] | 4 | 0.855 |
| kmeans_centroids | rf | 10 | 0.2994 | 0.2430 | -0.0563 | [-0.3134, +0.2318] | 4 | 1 |
