# Pilot decision: **STRONG GO**

Rule: some non-oracle strategy beats dedup-random by >= 0.02 in the primary metric at a budget <= 50 on either dataset.

## nf_bot_iot_v3  (pr_auc_benign) - GO (BH-significant)

Oracle's best gap over dedup-random at <= budget: +0.3879  -> headroom for selection exists
dedup-random single-class labelled sets, by budget: 10: 66%, 20: 44%, 50: 38%, 100: 39%, 200: 22%

| strategy | learner | B | baseline | strategy | Δ mean | 95% CI | wins | q |
|---|---|---|---|---|---|---|---|---|
| kcenter | lr | 50 | 0.0010 | 0.8132 | +0.8122 | [+0.8095, +0.8146] | 25 | 4.97e-07 |
| kcenter | xgb | 50 | 0.0010 | 0.7855 | +0.7846 | [+0.7735, +0.7962] | 25 | 4.51e-05 |
| kcenter | rf | 50 | 0.0012 | 0.7797 | +0.7785 | [+0.7754, +0.7816] | 25 | 4.97e-07 |
| kcenter | lr | 20 | 0.0102 | 0.6607 | +0.6505 | [+0.6255, +0.6735] | 25 | 4.97e-07 |
| kcenter | rf | 10 | 0.0255 | 0.6618 | +0.6363 | [+0.5664, +0.6801] | 24 | 7.45e-07 |

### Secondary metric: pr_auc_attack (best gains, not part of the rule)

| strategy | learner | B | baseline | strategy | Δ mean | 95% CI | wins | q |
|---|---|---|---|---|---|---|---|---|
| kcenter | xgb | 20 | 0.9990 | 0.9998 | +0.0007 | [+0.0007, +0.0008] | 25 | 5.97e-05 |
| kcenter | xgb | 50 | 0.9991 | 0.9997 | +0.0007 | [+0.0007, +0.0007] | 25 | 5.97e-05 |
| kcenter | rf | 10 | 0.9991 | 0.9997 | +0.0006 | [+0.0006, +0.0007] | 25 | 1.12e-06 |
| kcenter | xgb | 10 | 0.9991 | 0.9997 | +0.0006 | [+0.0006, +0.0006] | 25 | 1.14e-05 |
| kcenter | rf | 50 | 0.9991 | 0.9996 | +0.0005 | [+0.0004, +0.0005] | 24 | 1.49e-06 |

### Secondary metric: recall_at_1pct_fpr (best gains, not part of the rule)

| strategy | learner | B | baseline | strategy | Δ mean | 95% CI | wins | q |
|---|---|---|---|---|---|---|---|---|
| typiclust | lr | 50 | 0.0000 | 0.0359 | +0.0359 | [+0.0000, +0.1076] | 5 | 0.0995 |
| anomaly_top | xgb | 50 | 0.0000 | 0.0355 | +0.0355 | [+0.0000, +0.1066] | 1 | 0.421 |
| kmeans_centroids | rf | 50 | 0.0000 | 0.0298 | +0.0298 | [+0.0000, +0.0803] | 3 | 0.221 |
| kcenter | rf | 10 | 0.0332 | 0.0588 | +0.0255 | [-0.0034, +0.0736] | 23 | 0.00443 |
| kcenter | xgb | 20 | 0.0000 | 0.0175 | +0.0175 | [+0.0099, +0.0257] | 25 | 0.000103 |

## nf_ton_iot_v3  (roc_auc) - GO (BH-significant)

Oracle's best gap over dedup-random at <= budget: +0.0347  -> headroom for selection exists
dedup-random single-class labelled sets, by budget: 10: 34%, 20: 21%, 50: 18%, 100: 5%, 200: 1%

| strategy | learner | B | baseline | strategy | Δ mean | 95% CI | wins | q |
|---|---|---|---|---|---|---|---|---|
| typiclust | xgb | 10 | 0.8298 | 0.9267 | +0.0969 | [+0.0383, +0.1602] | 15 | 0.0543 |
| margin | xgb | 10 | 0.8298 | 0.9091 | +0.0792 | [+0.0047, +0.1538] | 17 | 0.132 |
| kmeans_centroids | xgb | 10 | 0.8298 | 0.9061 | +0.0763 | [+0.0127, +0.1437] | 15 | 0.191 |
| kcenter | xgb | 20 | 0.8863 | 0.9596 | +0.0733 | [+0.0337, +0.1227] | 22 | 0.00019 |
| kmeans_centroids | xgb | 20 | 0.8863 | 0.9529 | +0.0666 | [+0.0242, +0.1187] | 18 | 0.00805 |

### Secondary metric: pr_auc_attack (best gains, not part of the rule)

| strategy | learner | B | baseline | strategy | Δ mean | 95% CI | wins | q |
|---|---|---|---|---|---|---|---|---|
| kcenter | lr | 50 | 0.5662 | 0.7382 | +0.1720 | [+0.1066, +0.2391] | 22 | 0.000151 |
| kcenter | xgb | 20 | 0.6622 | 0.8159 | +0.1537 | [+0.0813, +0.2343] | 19 | 0.000902 |
| kmeans_centroids | xgb | 20 | 0.6622 | 0.8056 | +0.1434 | [+0.0621, +0.2360] | 18 | 0.0103 |
| probcover | xgb | 20 | 0.6622 | 0.7926 | +0.1303 | [+0.0497, +0.2215] | 18 | 0.0233 |
| kcenter | lr | 10 | 0.6046 | 0.7132 | +0.1086 | [+0.0416, +0.1827] | 17 | 0.0206 |

### Secondary metric: recall_at_1pct_fpr (best gains, not part of the rule)

| strategy | learner | B | baseline | strategy | Δ mean | 95% CI | wins | q |
|---|---|---|---|---|---|---|---|---|
| kmeans_centroids | xgb | 50 | 0.1250 | 0.2828 | +0.1578 | [+0.0152, +0.2977] | 12 | 0.143 |
| kcenter | xgb | 50 | 0.1250 | 0.2794 | +0.1544 | [+0.0512, +0.2559] | 14 | 0.0545 |
| margin | xgb | 50 | 0.1250 | 0.2653 | +0.1402 | [+0.0258, +0.2475] | 14 | 0.132 |
| probcover | rf | 10 | 0.4549 | 0.5567 | +0.1019 | [+0.0536, +0.1604] | 21 | 0.000777 |
| kmeans_centroids | rf | 50 | 0.4933 | 0.5858 | +0.0926 | [+0.0358, +0.1617] | 17 | 0.0361 |

## nf_unsw_nb15_v3  (roc_auc) - GO (BH-significant)

Oracle's best gap over dedup-random at <= budget: +0.2771  -> headroom for selection exists
dedup-random single-class labelled sets, by budget: 10: 80%, 20: 52%, 50: 25%, 100: 11%, 200: 1%

| strategy | learner | B | baseline | strategy | Δ mean | 95% CI | wins | q |
|---|---|---|---|---|---|---|---|---|
| kcenter | xgb | 10 | 0.5872 | 0.9953 | +0.4081 | [+0.3488, +0.4598] | 25 | 5.94e-05 |
| kcenter | xgb | 20 | 0.6900 | 0.9920 | +0.3020 | [+0.2287, +0.3712] | 22 | 0.000121 |
| kcenter | rf | 10 | 0.7101 | 0.9967 | +0.2866 | [+0.1927, +0.3797] | 23 | 6.95e-06 |
| kmeans_centroids | lr | 10 | 0.7074 | 0.9911 | +0.2838 | [+0.1898, +0.3760] | 19 | 0.000105 |
| typiclust | lr | 10 | 0.7074 | 0.9849 | +0.2775 | [+0.1843, +0.3683] | 21 | 6.85e-05 |

### Secondary metric: pr_auc_attack (best gains, not part of the rule)

| strategy | learner | B | baseline | strategy | Δ mean | 95% CI | wins | q |
|---|---|---|---|---|---|---|---|---|
| kcenter | xgb | 10 | 0.1356 | 0.9824 | +0.8469 | [+0.7660, +0.8976] | 25 | 5.14e-05 |
| kcenter | rf | 10 | 0.4065 | 0.9862 | +0.5797 | [+0.4304, +0.7252] | 24 | 1.12e-06 |
| kmeans_centroids | lr | 10 | 0.3697 | 0.9459 | +0.5762 | [+0.4211, +0.7203] | 19 | 9.08e-05 |
| typiclust | lr | 10 | 0.3697 | 0.9410 | +0.5712 | [+0.4183, +0.7137] | 21 | 7.9e-05 |
| typiclust | xgb | 10 | 0.1356 | 0.7032 | +0.5676 | [+0.4850, +0.6222] | 24 | 4.58e-05 |

### Secondary metric: recall_at_1pct_fpr (best gains, not part of the rule)

| strategy | learner | B | baseline | strategy | Δ mean | 95% CI | wins | q |
|---|---|---|---|---|---|---|---|---|
| kcenter | xgb | 10 | 0.0400 | 0.9688 | +0.9288 | [+0.8430, +0.9806] | 24 | 9.21e-05 |
| kcenter | rf | 10 | 0.3156 | 0.9823 | +0.6667 | [+0.5165, +0.8081] | 24 | 9.44e-05 |
| kmeans_centroids | lr | 10 | 0.2797 | 0.9368 | +0.6571 | [+0.4780, +0.8231] | 20 | 0.000102 |
| typiclust | lr | 10 | 0.2797 | 0.9277 | +0.6479 | [+0.4739, +0.8093] | 20 | 0.000138 |
| typiclust | xgb | 10 | 0.0400 | 0.6813 | +0.6413 | [+0.5480, +0.7078] | 24 | 2.86e-05 |
