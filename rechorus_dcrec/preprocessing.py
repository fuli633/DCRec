"""ReChorus Preprocessing Layer: standardizes .inter files into unified train/dev/test + pop100 negatives."""

import json
import os
from collections import Counter
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd


def _parse_seq(val) -> List[int]:
    if pd.isna(val):
        return []
    s = str(val).strip()
    if not s:
        return []
    return [int(x) for x in s.split()]


def prepare_dataset(
    dataset_name: str,
    raw_dir: str = "dataset",
    out_dir: str = "rechorus_data",
    max_seq_len: int = 50,
    dev_ratio: float = 0.1,
    num_neg_eval: int = 100,
    seed: int = 2020,
    force: bool = False,
) -> str:
    """Convert raw RecBole .inter files into unified ReChorus-format files.

    Generates:
      - train_aug.tsv : prefix-augmented training sequences (user_id, history_items, item_id)
      - train_raw.tsv : unaugmented per-user training sequences (for graph construction)
      - dev.tsv       : held-out validation rows with fixed pop100 neg_items
      - test.tsv      : test rows with fixed pop100 neg_items
      - stats.json    : n_users, n_items, item_freq, tail_threshold, etc.
    """
    target_dir = os.path.join(out_dir, dataset_name)
    stats_path = os.path.join(target_dir, "stats.json")
    if not force and os.path.exists(stats_path) and os.path.exists(os.path.join(target_dir, "test.tsv")):
        return target_dir

    os.makedirs(target_dir, exist_ok=True)
    train_path = os.path.join(raw_dir, dataset_name, f"{dataset_name}.train.inter")
    test_path = os.path.join(raw_dir, dataset_name, f"{dataset_name}.test.inter")

    df_tr = pd.read_csv(train_path, sep="\t")
    df_te = pd.read_csv(test_path, sep="\t")

    # Standardize column names
    uid_col = [c for c in df_tr.columns if "session_id" in c or "user_id" in c][0]
    seq_col = [c for c in df_tr.columns if "item_id_list" in c][0]
    iid_col = [c for c in df_tr.columns if c.startswith("item_id:")][0]

    rng = np.random.default_rng(seed)

    # Identify all users and items; ensure contiguous 1..n_items (0 reserved for padding)
    all_items = set()
    tr_records = []
    for uid, seq_str, target in zip(df_tr[uid_col], df_tr[seq_col], df_tr[iid_col]):
        seq = _parse_seq(seq_str)[-max_seq_len:]
        target_i = int(target)
        all_items.update(seq)
        all_items.add(target_i)
        tr_records.append((int(uid), seq, target_i))

    te_records = []
    for uid, seq_str, target in zip(df_te[uid_col], df_te[seq_col], df_te[iid_col]):
        seq = _parse_seq(seq_str)[-max_seq_len:]
        target_i = int(target)
        all_items.update(seq)
        all_items.add(target_i)
        te_records.append((int(uid), seq, target_i))

    n_items = max(all_items)
    n_users = max(max(r[0] for r in tr_records), max(r[0] for r in te_records)) + 1

    # Select deterministic validation set from users whose train seq len >= 2
    eligible_idx = [i for i, (_, seq, _) in enumerate(tr_records) if len(seq) >= 2]
    n_dev = min(5000, max(500, int(len(tr_records) * dev_ratio)))
    n_dev = min(n_dev, len(eligible_idx))
    dev_idx_set = set(rng.choice(eligible_idx, size=n_dev, replace=False).tolist())

    # Build train_raw (for graph construction) and train_aug (prefix-augmented)
    train_raw_rows = []
    train_aug_rows = []
    dev_rows = []
    user_seen: Dict[int, set] = {}
    item_counter: Counter = Counter()

    for idx, (uid, seq, target_i) in enumerate(tr_records):
        seen = set(seq)
        if idx in dev_idx_set:
            # Hold out (seq -> target_i) for dev; earlier prefixes go to train
            dev_rows.append((uid, seq, target_i))
            train_seq = seq[:-1]
            train_target = seq[-1]
        else:
            seen.add(target_i)
            train_seq = seq
            train_target = target_i
        user_seen[uid] = seen

        # Count frequencies from training interactions only (no dev/test leakage)
        for it in train_seq:
            item_counter[it] += 1
        item_counter[train_target] += 1

        train_raw_rows.append((uid, " ".join(map(str, train_seq)), train_target))

        # Sequential prefix augmentation (matching DCRec run_DCRec.py)
        full_tr = train_seq + [train_target]
        for end_pt in range(1, len(full_tr)):
            hist = full_tr[:end_pt][-max_seq_len:]
            nxt = full_tr[end_pt]
            train_aug_rows.append((uid, " ".join(map(str, hist)), nxt))

    # Build popularity sampling distribution from training item frequencies
    pop_items = np.arange(1, n_items + 1, dtype=np.int64)
    pop_counts = np.array([item_counter.get(int(it), 0) for it in pop_items], dtype=np.float64)
    # Smooth zero-count unseen test items minimally so probability sum is valid
    pop_counts = np.maximum(pop_counts, 1e-6)
    pop_probs = pop_counts / pop_counts.sum()

    def sample_pop_negs(uid: int, seq: List[int], target_i: int) -> str:
        forbidden = set(seq)
        forbidden.add(target_i)
        if uid in user_seen:
            forbidden.update(user_seen[uid])
        negs = []
        negs_set = set()
        while len(negs) < num_neg_eval:
            need = num_neg_eval - len(negs)
            cand = rng.choice(pop_items, size=need * 2, replace=True, p=pop_probs)
            for c in cand:
                ci = int(c)
                if ci not in forbidden and ci not in negs_set:
                    negs.append(ci)
                    negs_set.add(ci)
                    if len(negs) == num_neg_eval:
                        break
        return " ".join(map(str, negs))

    dev_formatted = []
    for uid, seq, target_i in dev_rows:
        negs_str = sample_pop_negs(uid, seq, target_i)
        dev_formatted.append((uid, " ".join(map(str, seq)), target_i, negs_str))

    test_formatted = []
    for uid, seq, target_i in te_records:
        negs_str = sample_pop_negs(uid, seq, target_i)
        test_formatted.append((uid, " ".join(map(str, seq)), target_i, negs_str))

    pd.DataFrame(train_raw_rows, columns=["user_id", "history_items", "item_id"]).to_csv(
        os.path.join(target_dir, "train_raw.tsv"), sep="\t", index=False
    )
    pd.DataFrame(train_aug_rows, columns=["user_id", "history_items", "item_id"]).to_csv(
        os.path.join(target_dir, "train_aug.tsv"), sep="\t", index=False
    )
    pd.DataFrame(dev_formatted, columns=["user_id", "history_items", "item_id", "neg_items"]).to_csv(
        os.path.join(target_dir, "dev.tsv"), sep="\t", index=False
    )
    pd.DataFrame(test_formatted, columns=["user_id", "history_items", "item_id", "neg_items"]).to_csv(
        os.path.join(target_dir, "test.tsv"), sep="\t", index=False
    )

    # Identify tail items (bottom 80% of items sorted by frequency, standard Pareto split)
    freqs_sorted = sorted((int(item_counter.get(i, 0)), i) for i in range(1, n_items + 1))
    cutoff_idx = int(0.8 * len(freqs_sorted))
    tail_freq_threshold = freqs_sorted[cutoff_idx][0] if freqs_sorted else 0

    stats = {
        "dataset": dataset_name,
        "n_users": int(n_users),
        "n_items": int(n_items),
        "n_train_raw": len(train_raw_rows),
        "n_train_aug": len(train_aug_rows),
        "n_dev": len(dev_formatted),
        "n_test": len(test_formatted),
        "max_seq_len": int(max_seq_len),
        "tail_freq_threshold": int(tail_freq_threshold),
        "item_freq": {str(k): int(v) for k, v in item_counter.items()},
    }
    with open(stats_path, "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)
    return target_dir
