import json
import os
import pickle
import threading

import lmdb
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

_DEFAULT_LABELS_SCHEMA = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "echonext_labels.json",
)


def _load_labels_schema(path):
    with open(path, "r", encoding="utf-8") as f:
        schema = json.load(f)
    if "prototype_cols" not in schema:
        raise KeyError("labels schema missing key: prototype_cols")
    return schema


class EchoTextDataset(Dataset):
    def __init__(
        self,
        data_path,
        mode="train",
        csv_path="",
        labels_schema_path=None,
    ):
        """
        Args:
            data_path (string): Path to the folder containing train.npz, val.npz.
            mode (string): 'train' or 'val'.
            csv_path (string): Path to the CSV file containing labels.
            labels_schema_path (string): JSON with prototype_cols.
        """
        self.mode = mode
        file_path = os.path.join(data_path, f"{mode}.npz")
        manifest_path = os.path.join(data_path, f"{mode}_manifest.json")
        self.use_lmdb = False
        self.use_manifest = False
        self._samples_index = []
        self._loaded_shard_path = None
        self._loaded_shard = None
        self._preload_thread = None
        self._prefetched_shard_path = None
        self._prefetched_shard = None
        self._prefetch_error = None
        self._lmdb_samples_index = []
        self._loaded_lmdb_path = None
        self._loaded_lmdb_env = None

        data_path_norm = os.path.normpath(data_path)
        if os.path.basename(data_path_norm) == "echonext":
            split_lmdb_dir = os.path.join(data_path_norm, mode)
            if not os.path.isdir(split_lmdb_dir):
                raise FileNotFoundError(
                    f"EchoNext LMDB split dir not found: {split_lmdb_dir}. "
                    f"Please run conversion script first."
                )
            self.use_lmdb = True
            chunk_dirs = sorted(
                d
                for d in os.listdir(split_lmdb_dir)
                if d.startswith("chunk_") and d.endswith(".lmdb")
            )
            if not chunk_dirs:
                raise ValueError(f"No chunk lmdb found in: {split_lmdb_dir}")
            for chunk_dir in chunk_dirs:
                chunk_path = os.path.join(split_lmdb_dir, chunk_dir)
                env = lmdb.open(
                    chunk_path,
                    readonly=True,
                    lock=False,
                    readahead=False,
                    max_readers=256,
                    subdir=True,
                )
                with env.begin(write=False) as txn:
                    meta_raw = txn.get(b"__meta__")
                env.close()
                if meta_raw is None:
                    raise ValueError(f"Missing __meta__ in chunk lmdb: {chunk_path}")
                meta = json.loads(meta_raw.decode("utf-8"))
                num_samples = int(meta["num_samples"])
                for local_idx in range(num_samples):
                    self._lmdb_samples_index.append((chunk_path, local_idx))
            print(f"Loading {mode} lmdb from {split_lmdb_dir}...")
            print(f"Loaded LMDB index with {len(self._lmdb_samples_index)} samples for {mode}.")
        elif os.path.exists(file_path):
            print(f"Loading {mode} data from {file_path}...")
            data = np.load(file_path, allow_pickle=True)
            self.filenames = data["filename"]
            self.ecgs = data["ecg"]
            self.echos = data["echo"]
            print(f"Loaded {len(self.filenames)} samples for {mode}.")
        elif os.path.exists(manifest_path):
            self.use_manifest = True
            print(f"Loading {mode} manifest from {manifest_path}...")
            with open(manifest_path, "r", encoding="utf-8") as f:
                manifest = json.load(f)
            shards = manifest.get("shards", [])
            if not shards:
                raise ValueError(f"Manifest has no shards: {manifest_path}")

            for shard in shards:
                shard_file = shard["file"]
                shard_samples = int(shard["num_samples"])
                shard_path = os.path.join(data_path, shard_file)
                if not os.path.exists(shard_path):
                    raise FileNotFoundError(f"Shard not found: {shard_path}")
                for local_idx in range(shard_samples):
                    self._samples_index.append((shard_path, local_idx))

            self.filenames = None
            self.ecgs = None
            self.echos = None
            print(f"Loaded manifest index with {len(self._samples_index)} samples for {mode}.")
        else:
            raise FileNotFoundError(
                f"Neither data file nor manifest found for mode={mode}: "
                f"{file_path} | {manifest_path}"
            )
        
        # Load CSV for labels
        print(f"Loading labels from {csv_path}...")
        df = pd.read_csv(csv_path)
        df['ECG_Id'] = df['ECG_Id'].astype(str)
        self.df = df.set_index('ECG_Id', drop=False)

        schema_path = labels_schema_path or _DEFAULT_LABELS_SCHEMA
        schema = _load_labels_schema(schema_path)
        self.prototype_cols = list(schema["prototype_cols"])

        csv_cols = set(df.columns)
        missing = [c for c in self.prototype_cols if c not in csv_cols]
        if missing:
            raise ValueError(
                f"CSV missing {len(missing)} prototype column(s) vs schema {schema_path}; "
                f"example: {missing[:3]}"
            )

        print(f"Label schema: {schema_path} | num_prototypes={len(self.prototype_cols)}")
        self._log_label_match_stats(max_check=(20000 if self.use_lmdb else None))

    def _get_ecg_id(self, filename):
        if isinstance(filename, bytes):
            filename = filename.decode('utf-8', errors='replace')
        basename = os.path.basename(filename.strip())
        if basename.endswith("ECG.npy"):
            return basename[: -len("ECG.npy")]
        if basename.endswith(".npy"):
            return basename[: -len(".npy")]
        return basename

    def _iter_filenames_for_match(self, check_n):
        if self.use_lmdb or self.use_manifest:
            for i in range(check_n):
                filename, _, _ = self._get_sample(i)
                yield filename
        else:
            for i in range(check_n):
                yield self.filenames[i]

    def _log_label_match_stats(self, max_check=None):
        n_total = len(self)
        if n_total == 0:
            print(f"[label match] mode={self.mode} empty dataset")
            return

        check_n = n_total if max_check is None else min(n_total, int(max_check))
        matched = 0
        for filename in self._iter_filenames_for_match(check_n):
            if self._get_ecg_id(filename) in self.df.index:
                matched += 1

        unmatched = check_n - matched
        pct = 100.0 * matched / check_n if check_n else 0.0
        sampled = " (sampled)" if check_n < n_total else ""
        print(
            f"[label match] mode={self.mode} matched={matched}/{check_n} ({pct:.1f}%){sampled}, "
            f"unmatched={unmatched}"
        )
        if check_n and matched == 0:
            print(
                "[WARN] No sample matched the label CSV; check csv_path and ECG_Id vs data filename."
            )
        elif check_n and unmatched / check_n > 0.1:
            print(
                "[WARN] Many samples unmatched the CSV; likely wrong csv_path for this data_path."
            )

    def __len__(self):
        if self.use_lmdb:
            return len(self._lmdb_samples_index)
        if self.use_manifest:
            return len(self._samples_index)
        return len(self.filenames)

    def _get_sample(self, idx):
        if self.use_lmdb:
            chunk_path, local_idx = self._lmdb_samples_index[idx]
            if self._loaded_lmdb_path != chunk_path:
                if self._loaded_lmdb_env is not None:
                    self._loaded_lmdb_env.close()
                self._loaded_lmdb_env = lmdb.open(
                    chunk_path,
                    readonly=True,
                    lock=False,
                    readahead=False,
                    max_readers=256,
                    subdir=True,
                )
                self._loaded_lmdb_path = chunk_path
            with self._loaded_lmdb_env.begin(write=False) as txn:
                sample_raw = txn.get(f"sample_{local_idx:05d}".encode("utf-8"))
            if sample_raw is None:
                raise KeyError(f"Missing sample_{local_idx:05d} in {chunk_path}")
            sample = pickle.loads(sample_raw)
            return sample["filename"], sample["ecg"], sample["echo"]

        if not self.use_manifest:
            return self.filenames[idx], self.ecgs[idx], self.echos[idx]

        shard_path, local_idx = self._samples_index[idx]
        if self._loaded_shard_path != shard_path:
            self._ensure_shard_loaded(shard_path)

        shard = self._loaded_shard
        filename = shard["filename"][local_idx]
        ecg = shard["ecg"][local_idx]
        echo = shard["echo"][local_idx]
        self._maybe_preload_next_shard(idx)
        return filename, ecg, echo

    def _ensure_shard_loaded(self, shard_path):
        if self._prefetched_shard_path == shard_path and self._preload_thread is not None:
            self._preload_thread.join()
            if self._prefetch_error is not None:
                raise RuntimeError(f"Failed to preload shard {shard_path}: {self._prefetch_error}")
            self._loaded_shard_path = shard_path
            self._loaded_shard = self._prefetched_shard
            self._prefetched_shard_path = None
            self._prefetched_shard = None
            self._preload_thread = None
            self._prefetch_error = None
            return

        self._loaded_shard_path = shard_path
        self._loaded_shard = np.load(shard_path, allow_pickle=True, mmap_mode="r")

    def _maybe_preload_next_shard(self, idx):
        if not self.use_manifest:
            return
        next_idx = idx + 1
        if next_idx >= len(self._samples_index):
            return
        next_shard_path, _ = self._samples_index[next_idx]
        if next_shard_path == self._loaded_shard_path:
            return
        if self._prefetched_shard_path == next_shard_path and self._preload_thread is not None:
            return
        if self._preload_thread is not None and self._preload_thread.is_alive():
            return

        self._prefetched_shard_path = next_shard_path
        self._prefetched_shard = None
        self._prefetch_error = None

        def _preload():
            try:
                self._prefetched_shard = np.load(next_shard_path, allow_pickle=True, mmap_mode="r")
            except Exception as exc:
                self._prefetch_error = exc

        self._preload_thread = threading.Thread(target=_preload, daemon=True)
        self._preload_thread.start()

    def __getitem__(self, idx):
        try:
            filename, ecg_raw, echo_raw = self._get_sample(idx)
            # Load ECG
            ecg = np.asarray(ecg_raw, dtype=np.float32)
            
            # Ensure shape is (12, 5000)
            if ecg.ndim != 2:
                raise ValueError(f"Unexpected ECG ndim={ecg.ndim}, expected 2D array.")
            if ecg.shape[0] == 5000 and ecg.shape[1] == 12:
                ecg = ecg.T
            if ecg.shape[0] != 12:
                raise ValueError(f"Unexpected ECG shape={ecg.shape}, expected (12, T) or (5000, 12).")
            if ecg.shape[1] > 5000:
                ecg = ecg[:, :5000]
            elif ecg.shape[1] < 5000:
                pad_width = 5000 - ecg.shape[1]
                ecg = np.pad(ecg, ((0, 0), (0, pad_width)), mode='constant')
                
            # Normalize to 0-1
            ecg_min = np.min(ecg)
            ecg_max = np.max(ecg)
            if ecg_max > ecg_min:
                ecg = (ecg - ecg_min) / (ecg_max - ecg_min + 1e-8)
            else:
                ecg = np.zeros_like(ecg)
                
            ecg = torch.from_numpy(ecg).float()
            
            # Switch AVL and AVF
            ecg[[4, 5]] = ecg[[5, 4]]
            
            # Get text
            report = str(echo_raw)
            
            # Extract Labels from CSV
            ecg_id = self._get_ecg_id(filename)
            
            prototype_label = torch.zeros(len(self.prototype_cols), dtype=torch.float32)

            if ecg_id in self.df.index:
                row = self.df.loc[ecg_id]
                if isinstance(row, pd.DataFrame):
                    row = row.iloc[0]

                # 类别原型对应的多标签真值
                prototype_values = [float(row[c]) for c in self.prototype_cols]
                prototype_label = torch.tensor(prototype_values, dtype=torch.float32)

            return {
                'ecg': ecg,
                'raw_text': report,
                'prototype_label': prototype_label,
            }

        except Exception as e:
            print(f"[ERROR] Failed to load data at index {idx}, error: {e}")
            return {
                'ecg': torch.zeros((12, 5000), dtype=torch.float32),
                'raw_text': "",
                'prototype_label': torch.zeros(len(self.prototype_cols), dtype=torch.float32),
            }