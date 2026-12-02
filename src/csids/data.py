"""Chunked CSV -> parquet conversion and low-memory column/row access.

Conversion (one pass over the CSV, never the whole file in RAM):
  * identifier columns are dropped and never written to disk;
  * each row gets a stable global index `_row` (its position in the original CSV);
  * each row gets `_gid`, a 64-bit hash of its *model feature vector* computed on the
    exact float64 values BEFORE casting to float32. Two flows share a `_gid` iff they
    are exact duplicates on every model feature. Timestamps are not part of the hash
    (otherwise almost no two flows would be duplicates);
  * features are stored as float32, +/-inf -> NaN (counted in schema.json);
  * timestamps are kept as int64 (needed for the split, never used as features).

Downstream code reads only the columns it needs via pyarrow.dataset.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.dataset as ds
import pyarrow.parquet as pq

from .utils import load_json, save_json

ROW, GID = "_row", "_gid"


def plan_columns(header: list[str], cfg: dict) -> dict:
    c = cfg["columns"]
    label, attack, time_cols = c["label"], c["attack"], list(c["time_cols"])
    missing = [x for x in [label, attack, *time_cols] if x not in header]
    if missing:
        raise ValueError(f"required columns missing from CSV: {missing}")
    ids = [x for x in c["identifiers"] if x in header]
    stored = [h for h in header if h not in ids and h not in (label, attack)]
    extra_drop = [x for x in c.get("extra_drop", []) if x in header]
    model_features = [h for h in stored if h not in time_cols and h not in extra_drop]
    return {
        "label": label,
        "attack": attack,
        "time_cols": time_cols,
        "identifiers_dropped": ids,
        "identifiers_not_found": [x for x in c["identifiers"] if x not in header],
        "stored_numeric": stored,
        "extra_drop": extra_drop,
        "model_features": model_features,
    }


def convert_csv(csv_path: str | Path, out_dir: str | Path, cfg: dict, overwrite: bool = False) -> dict:
    """Convert one NetFlow CSV into parquet parts + schema.json. Returns the schema dict."""
    csv_path, out_dir = Path(csv_path), Path(out_dir)
    schema_path = out_dir / "schema.json"
    if schema_path.exists() and not overwrite:
        schema = load_json(schema_path)
        if schema.get("config_hash_columns") == _columns_hash(cfg):
            print(f"[convert] {out_dir} already converted, skipping (use --overwrite to redo)")
            return schema
        print("[convert] column settings changed since last conversion -> re-converting")
    if not csv_path.exists():
        raise FileNotFoundError(csv_path)

    header = [h.strip() for h in pd.read_csv(csv_path, nrows=0).columns]
    plan = plan_columns(header, cfg)
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("part-*.parquet"):
        old.unlink()

    stored, feats, tcols = plan["stored_numeric"], plan["model_features"], plan["time_cols"]
    non_time = [c for c in stored if c not in tcols]
    n_total = 0
    coerced = {c: 0 for c in stored}
    nan_counts = {c: 0 for c in non_time}
    inf_counts = {c: 0 for c in non_time}
    bad_time = 0
    label_counts: dict = {}
    attack_counts: dict = {}

    reader = pd.read_csv(csv_path, chunksize=int(cfg["conversion"]["chunksize"]), low_memory=False)
    for i, chunk in enumerate(reader):
        chunk.columns = [h.strip() for h in chunk.columns]
        n = len(chunk)
        num = chunk[stored]
        obj_cols = [c for c in stored if num[c].dtype == object]
        if obj_cols:
            num = num.copy()
            for c in obj_cols:
                before = num[c].isna().sum()
                num[c] = pd.to_numeric(num[c], errors="coerce")
                coerced[c] += int(num[c].isna().sum() - before)
        f64 = num.astype("float64")

        # Duplicate-group id: hash of the exact model-feature vector (float64, pre-cast).
        gid = pd.util.hash_pandas_object(f64[feats], index=False).to_numpy(np.uint64)

        arr = f64[non_time].to_numpy()
        inf_mask = np.isinf(arr)
        for j, c in enumerate(non_time):
            inf_counts[c] += int(inf_mask[:, j].sum())
        arr[inf_mask] = np.nan
        for j, c in enumerate(non_time):
            nan_counts[c] += int(np.isnan(arr[:, j]).sum())

        cols = {ROW: np.arange(n_total, n_total + n, dtype=np.int64), GID: gid}
        for t in tcols:
            tv = f64[t]
            bad_time += int(tv.isna().sum())
            cols[t] = tv.fillna(-1).to_numpy(np.int64)
        arr32 = arr.astype(np.float32)
        for j, c in enumerate(non_time):
            cols[c] = arr32[:, j]
        lab = pd.to_numeric(chunk[plan["label"]], errors="coerce").fillna(-1).astype(np.int8)
        att = chunk[plan["attack"]].astype(str).str.strip()
        cols[plan["label"]] = lab.to_numpy()
        cols[plan["attack"]] = att.to_numpy()
        for k, v in lab.value_counts().items():
            label_counts[int(k)] = label_counts.get(int(k), 0) + int(v)
        for k, v in att.value_counts().items():
            attack_counts[k] = attack_counts.get(k, 0) + int(v)

        table = pa.table(cols)
        pq.write_table(table, out_dir / f"part-{i:05d}.parquet", compression="zstd")
        n_total += n
        print(f"[convert] chunk {i:4d}  rows so far {n_total:,}", flush=True)

    schema = {
        "source_csv": str(csv_path),
        "n_rows": n_total,
        **plan,
        "non_time_stored": non_time,
        "coerced_to_nan": {k: v for k, v in coerced.items() if v},
        "nan_counts": {k: v for k, v in nan_counts.items() if v},
        "inf_counts_replaced_by_nan": {k: v for k, v in inf_counts.items() if v},
        "rows_with_bad_timestamp": bad_time,
        "label_counts": label_counts,
        "attack_counts": dict(sorted(attack_counts.items(), key=lambda kv: -kv[1])),
        "config_hash_columns": _columns_hash(cfg),
    }
    save_json(schema, schema_path)
    if set(label_counts) - {0, 1}:
        print(f"[convert] WARNING: unexpected Label values {sorted(label_counts)}")
    return schema


def _columns_hash(cfg: dict) -> str:
    import hashlib, json

    return hashlib.sha256(json.dumps(cfg["columns"], sort_keys=True).encode()).hexdigest()[:12]


def load_schema(conv_dir: str | Path) -> dict:
    p = Path(conv_dir) / "schema.json"
    if not p.exists():
        raise FileNotFoundError(f"{p} not found - run scripts/01_convert.py first")
    return load_json(p)


def _dataset(conv_dir: str | Path) -> ds.Dataset:
    parts = sorted(str(p) for p in Path(conv_dir).glob("part-*.parquet"))
    if not parts:
        raise FileNotFoundError(f"no parquet parts in {conv_dir} - run scripts/01_convert.py first")
    return ds.dataset(parts, format="parquet")


def read_columns(conv_dir, columns: list[str], filter=None) -> pd.DataFrame:
    """Read selected columns of the converted dataset. Strings become pandas categoricals."""
    table = _dataset(conv_dir).to_table(columns=list(columns), filter=filter)
    return table.to_pandas(strings_to_categorical=True)


def take_rows(conv_dir, rows: np.ndarray, columns: list[str] | None = None) -> pd.DataFrame:
    """Fetch specific rows (by global `_row`) without loading the full dataset."""
    rows = np.unique(np.asarray(rows, dtype=np.int64))
    if columns is not None and ROW not in columns:
        columns = [ROW, *columns]
    filt = pc.field(ROW).isin(pa.array(rows))
    df = read_columns(conv_dir, columns or _dataset(conv_dir).schema.names, filter=filt)
    df = df.sort_values(ROW, kind="stable").reset_index(drop=True)
    if len(df) != len(rows):
        raise RuntimeError(f"take_rows: asked for {len(rows)} rows, got {len(df)}")
    return df


def feature_matrix(df: pd.DataFrame, features: list[str]) -> np.ndarray:
    """float32 feature matrix; NaN is kept (RF/XGBoost handle it; LR/one-class need an imputer)."""
    return df[features].to_numpy(np.float32, copy=False)
