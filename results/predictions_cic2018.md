# Predictions for NF-CSE-CIC-IDS2018-v3, written before any selection result (2026-11-09 ~15:55 CET)

Pool balance from the splits (grouped pool, attack fraction): global 0.219, class-temporal 0.127,
arrival 6 h 0.290, arrival 24 h 0.267. By the decision rule of the paper (both classes common -> typicality):

1. Class-temporal: TypiClust (or k-means) beats dedup-random at B=10-20; k-center does not beat TypiClust.
2. Global: every attack class in the test set is absent from the pool (pool: DoS/DDoS/brute force days;
   test: Bot, Infiltration, web attacks). Prediction: all supervised selectors stay near chance on attack
   detection and no selector gains much; this split tests unseen attacks, not selection.
3. Arrival windows: pool is about 27-29% attack, so TypiClust should again lead, but unseen test classes
   (Bot, Infiltration, web) cap every selector.
4. ProbCover does not fail here (no class below 5%).
5. CLAIRE beats dedup-random on class-temporal but trails TypiClust.
