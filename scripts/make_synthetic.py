"""Make a small synthetic NetFlow-v3-shaped CSV to smoke-test the pipeline before touching real data.

It deliberately contains the traps the real protocol must survive:
  * attacks arrive in time bursts (timestamps leak the label under a random split);
  * scans are massive exact duplicates;
  * one class ('xss') only appears in the second half (absent from the pool);
  * a few scan vectors are identical to benign ones with the opposite label (label conflicts).

    python scripts/make_synthetic.py --out data/raw/SYNTH-NF-v3.csv --rows 200000
"""
import argparse

import numpy as np
import pandas as pd

H = 3_600_000


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/raw/SYNTH-NF-v3.csv")
    ap.add_argument("--rows", type=int, default=200_000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    r = np.random.default_rng(a.seed)
    t0 = 1_556_000_000_000
    n = a.rows
    parts = []

    def block(k, cls, hours, dst_port, bytes_mu, pkts_mu, dur_mu, dup_vocab=None):
        start = t0 + r.uniform(hours[0] * H, hours[1] * H, k).astype(np.int64)
        if dup_vocab:  # draw from a small vocabulary of identical vectors
            voc = pd.DataFrame({
                "IN_BYTES": r.integers(40, 80, dup_vocab), "IN_PKTS": np.ones(dup_vocab, int),
                "OUT_BYTES": np.zeros(dup_vocab, int), "OUT_PKTS": np.zeros(dup_vocab, int),
                "FLOW_DURATION_MILLISECONDS": np.zeros(dup_vocab, int),
            })
            f = voc.iloc[r.integers(0, dup_vocab, k)].reset_index(drop=True)
        else:
            f = pd.DataFrame({
                "IN_BYTES": r.lognormal(bytes_mu, 1.0, k).astype(int) + 40,
                "IN_PKTS": r.poisson(pkts_mu, k) + 1,
                "OUT_BYTES": r.lognormal(bytes_mu - 0.5, 1.2, k).astype(int),
                "OUT_PKTS": r.poisson(pkts_mu * 0.8, k),
                "FLOW_DURATION_MILLISECONDS": r.exponential(dur_mu, k).astype(int),
            })
        f["PROTOCOL"] = 6
        f["L7_PROTO"] = r.choice([7.0, 91.0, 0.0], k)
        f["TCP_FLAGS"] = r.choice([2, 18, 27, 30], k)
        f["SRC_TO_DST_AVG_THROUGHPUT"] = (f["IN_BYTES"] * 8000 / (f["FLOW_DURATION_MILLISECONDS"] + 1)).astype(int)
        f["L4_DST_PORT"] = dst_port if np.isscalar(dst_port) else r.choice(dst_port, k)
        f["FLOW_START_MILLISECONDS"] = start
        f["FLOW_END_MILLISECONDS"] = start + f["FLOW_DURATION_MILLISECONDS"]
        f["Label"] = int(cls != "Benign")
        f["Attack"] = cls
        return f

    parts.append(block(int(n * 0.55), "Benign", (0, 48), [80, 443, 53, 1883], 7.0, 8, 800))
    parts.append(block(int(n * 0.20), "scanning", (5, 15), r.integers(1, 1024, 300), 0, 0, 0, dup_vocab=40))
    parts.append(block(int(n * 0.15), "ddos", (20, 30), 80, 5.0, 3, 50))
    parts.append(block(int(n * 0.05), "password", (10, 40), 22, 6.0, 12, 2000))
    parts.append(block(n - sum(map(len, parts)), "xss", (35, 45), 80, 7.2, 9, 900))
    df = pd.concat(parts, ignore_index=True)

    # label conflicts: copy 30 benign feature vectors onto scan rows
    feat_cols = [c for c in df.columns if c not in ("FLOW_START_MILLISECONDS", "FLOW_END_MILLISECONDS", "Label", "Attack")]
    ben = df.index[df.Attack == "Benign"][:30]
    scan = df.index[df.Attack == "scanning"][:30]
    df.loc[scan, feat_cols] = df.loc[ben, feat_cols].to_numpy()

    df["IPV4_SRC_ADDR"] = "192.168.1." + pd.Series(r.integers(1, 255, len(df))).astype(str)
    df["IPV4_DST_ADDR"] = "10.0.0." + pd.Series(r.integers(1, 255, len(df))).astype(str)
    df["L4_SRC_PORT"] = r.integers(1024, 65535, len(df))
    df["DNS_QUERY_ID"] = r.integers(0, 65535, len(df))
    df["SRC_TO_DST_AVG_THROUGHPUT"] = df["SRC_TO_DST_AVG_THROUGHPUT"].astype(float)
    df.loc[r.random(len(df)) < 0.001, "SRC_TO_DST_AVG_THROUGHPUT"] = np.inf  # exercise inf handling
    df = df.sample(frac=1.0, random_state=a.seed).reset_index(drop=True)  # CSV order != time order
    order = ["FLOW_START_MILLISECONDS", "FLOW_END_MILLISECONDS", "IPV4_SRC_ADDR", "L4_SRC_PORT", "IPV4_DST_ADDR",
             "L4_DST_PORT", "PROTOCOL", "L7_PROTO", "IN_BYTES", "IN_PKTS", "OUT_BYTES", "OUT_PKTS", "TCP_FLAGS",
             "FLOW_DURATION_MILLISECONDS", "DNS_QUERY_ID", "SRC_TO_DST_AVG_THROUGHPUT", "Label", "Attack"]
    df[order].to_csv(a.out, index=False)
    print(f"wrote {a.out}: {len(df):,} rows; classes {df.Attack.value_counts().to_dict()}")


if __name__ == "__main__":
    main()
