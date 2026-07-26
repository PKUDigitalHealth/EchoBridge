# EchoNext Data Layout

EchoBridge training needs three inputs:

1. ECG–text samples (`train` / `val` / `test`)
2. A label CSV indexed by `ECG_Id`
3. A schema JSON defining prototype classes

## Sample Fields

Each sample must contain:

- `filename` (`str`): used to recover `ECG_Id`
- `ecg` (array): 12-lead ECG, usable as `[12, 5000]`
- `echo` (`str`): paired echo report text

`ECG_Id` parsing: take basename; strip trailing `ECG.npy` or `.npy`.

## Storage Formats

Any one of the following is supported.

**Single NPZ per split**

```text
<data_root>/{train,val,test}.npz
# keys: filename, ecg, echo
```

**Sharded NPZ + manifest**

```text
<data_root>/
  train_000.npz
  train_manifest.json
  ...
```

```json
{
  "total_samples": 10000,
  "shards": [
    {"file": "train_000.npz", "num_samples": 5000}
  ]
}
```

**Chunked LMDB**

```text
<data_root>/{train,val,test}/chunk_*.lmdb/
```

Each chunk stores:

- `__meta__` → `{"num_samples": N, "fields": ["filename", "ecg", "echo"]}`
- `sample_00000`, ... → pickled `{filename, ecg, echo}`

## Labels

CSV must include `ECG_Id` and all columns listed in [`echonext_labels.json`](./echonext_labels.json).

Schema format:

```json
{
  "prototype_cols": [
    "Left ventricular systolic dysfunction",
    "Left ventricular hypertrophy",
    "Moderate or severe aortic regurgitation",
    "Moderate or severe aortic stenosis",
    "Moderate or severe tricuspid regurgitation",
    "Moderate or severe mitral regurgitation",
    "Moderate or severe pulmonic regurgitation"
  ]
}
```

## Train

```bash
python engine/train.py \
  --data_path <ECHO_NEXT_DATA_ROOT> \
  --csv_path <ECHO_NEXT_LABEL_CSV> \
  --labels_json data/echonext_labels.json \
  --gpu 0
```

## Checklist

- [ ] `train` / `val` / `test` are ready
- [ ] Samples contain `filename`, `ecg`, `echo`
- [ ] Parsed `ECG_Id` matches the CSV
- [ ] Schema `prototype_cols` match CSV column names
