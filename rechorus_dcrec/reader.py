"""ReChorus Reader Layer: BaseReader, SeqReader, and DCRecGraphReader (pure PyTorch + SciPy, zero DGL)."""

import json
import os
from collections import Counter, defaultdict
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
from sklearn.metrics.pairwise import cosine_similarity


def _parse_int_list(s) -> List[int]:
    if pd.isna(s):
        return []
    st = str(s).strip()
    if not st:
        return []
    return [int(x) for x in st.split()]


class BaseReader:
    """ReChorus BaseReader: loads formatted train/dev/test TSVs and dataset statistics."""

    def __init__(self, data_dir: str):
        self.data_dir = data_dir
        with open(os.path.join(data_dir, "stats.json"), "r", encoding="utf-8") as f:
            self.stats = json.load(f)

        self.n_users: int = self.stats["n_users"]
        self.n_items: int = self.stats["n_items"]
        self.max_seq_len: int = self.stats["max_seq_len"]
        self.tail_freq_threshold: int = self.stats["tail_freq_threshold"]

        self.item_freq = np.zeros(self.n_items + 1, dtype=np.float32)
        for k, v in self.stats["item_freq"].items():
            idx = int(k)
            if idx <= self.n_items:
                self.item_freq[idx] = float(v)

        self.train_raw_df = pd.read_csv(os.path.join(data_dir, "train_raw.tsv"), sep="\t")
        self.train_df = pd.read_csv(os.path.join(data_dir, "train_aug.tsv"), sep="\t")
        self.dev_df = pd.read_csv(os.path.join(data_dir, "dev.tsv"), sep="\t")
        self.test_df = pd.read_csv(os.path.join(data_dir, "test.tsv"), sep="\t")

        self.data_df = {
            "train": self.train_df,
            "dev": self.dev_df,
            "test": self.test_df,
        }

        # User clicked items (for full-ranking history masking & negative sampling)
        self.user_clicked_set: Dict[int, set] = defaultdict(set)
        for df in [self.train_raw_df]:
            for uid, hist_s, iid in zip(df["user_id"], df["history_items"], df["item_id"]):
                u = int(uid)
                self.user_clicked_set[u].update(_parse_int_list(hist_s))
                self.user_clicked_set[u].add(int(iid))


class SeqReader(BaseReader):
    """ReChorus SeqReader: pre-parses history sequences and neg_items into integer arrays."""

    def __init__(self, data_dir: str):
        super().__init__(data_dir)
        self.parsed = {}
        for phase in ["train", "dev", "test"]:
            df = self.data_df[phase]
            uids = df["user_id"].to_numpy(dtype=np.int64)
            iids = df["item_id"].to_numpy(dtype=np.int64)
            seqs = [_parse_int_list(s)[-self.max_seq_len :] for s in df["history_items"]]
            padded_seqs = np.zeros((len(seqs), self.max_seq_len), dtype=np.int64)
            seq_lens = np.ones(len(seqs), dtype=np.int64)
            for idx, sq in enumerate(seqs):
                if sq:
                    padded_seqs[idx, : len(sq)] = sq
                    seq_lens[idx] = len(sq)
            negs = None
            if "neg_items" in df.columns:
                negs = np.array([_parse_int_list(s) for s in df["neg_items"]], dtype=np.int64)
            self.parsed[phase] = {
                "user_id": uids,
                "item_id": iids,
                "history_items": seqs,
                "history_padded": padded_seqs,
                "seq_len": seq_lens,
                "neg_items": negs,
            }


def _scipy_csr_to_torch(mat: sp.csr_matrix) -> torch.Tensor:
    """Convert SciPy CSR matrix to coalesced PyTorch sparse COO tensor (CUDA-friendly)."""
    coo = mat.tocoo()
    indices = torch.tensor(np.vstack([coo.row, coo.col]), dtype=torch.long)
    values = torch.tensor(coo.data, dtype=torch.float32)
    return torch.sparse_coo_tensor(indices, values, size=coo.shape).coalesce()


def _build_adj_graph_data(df_seqs: pd.DataFrame, n_items: int) -> Tuple[torch.Tensor, Dict[int, Tuple[np.ndarray, np.ndarray]], List[set]]:
    """Build symmetric normalized co-occurrence graph + per-user edge lists + neighbor sets."""
    item_adj_dict: Dict[int, List[int]] = defaultdict(list)
    user_edges: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
    neighbor_sets: List[set] = [set() for _ in range(n_items + 1)]

    for uid, hist_s, iid in zip(df_seqs["user_id"], df_seqs["history_items"], df_seqs["item_id"]):
        u = int(uid)
        seq = _parse_int_list(hist_s)
        edges_a, edges_b = [], []
        L = len(seq)
        for i in range(L):
            if i > 0:
                item_adj_dict[seq[i]].append(seq[i - 1])
                item_adj_dict[seq[i - 1]].append(seq[i])
                edges_a.append(seq[i])
                edges_b.append(seq[i - 1])
            if i + 1 < L:
                item_adj_dict[seq[i]].append(seq[i + 1])
                item_adj_dict[seq[i + 1]].append(seq[i])
                edges_a.append(seq[i])
                edges_b.append(seq[i + 1])
        user_edges[u] = (np.asarray(edges_a, dtype=np.int64), np.asarray(edges_b, dtype=np.int64))

    rows, cols, vals = [], [], []
    for item, nbrs in item_adj_dict.items():
        cnt = Counter(nbrs)
        rows.extend([item] * len(cnt))
        cols.extend(cnt.keys())
        vals.extend(cnt.values())
        neighbor_sets[item] = set(cnt.keys())

    # Add self-loops matching DCRec's GCN(dgl.add_self_loop) + D^-0.5 A D^-0.5
    adj = sp.csr_matrix((vals, (rows, cols)), shape=(n_items + 1, n_items + 1), dtype=np.float32)
    adj = adj.tolil()
    adj.setdiag(np.ones(n_items + 1, dtype=np.float32))
    rowsum = np.array(adj.sum(axis=1)).flatten()
    d_inv = np.power(rowsum, -0.5)
    d_inv[np.isinf(d_inv)] = 0.0
    d_mat = sp.diags(d_inv)
    norm_adj = d_mat.dot(adj).dot(d_mat).tocsr()

    # In DGL GraphConv with add_self_loop, self-loop is added inside GCN; pre-adding self-loop with weight 1
    # on normalized matrix preserves D^-0.5 A D^-0.5 and self-connection cleanly.
    return _scipy_csr_to_torch(norm_adj), user_edges, neighbor_sets


def _build_sim_graph_data(df_seqs: pd.DataFrame, n_users: int, n_items: int, sim_group: int = 4) -> torch.Tensor:
    """Build top-k item-item cosine similarity graph (pure SciPy + PyTorch sparse)."""
    rows, cols = [], []
    for uid, hist_s in zip(df_seqs["user_id"], df_seqs["history_items"]):
        u = int(uid)
        seq = _parse_int_list(hist_s)
        cols.extend(seq)
        rows.extend([u] * len(seq))

    cf_graph = sp.csr_matrix(
        (np.ones(len(rows), dtype=np.float32), (rows, cols)),
        shape=(n_users + 1, n_items + 1),
        dtype=np.float32,
    )
    item_user = cf_graph.T.tocsr()  # [n_items+1, n_users+1]

    # Compute top-(k+1) cosine similarity in chunks to avoid O(N^2) RAM blowup on large item sets
    k = sim_group
    n_tot = n_items + 1
    chunk_size = 512
    sim_rows, sim_cols, sim_vals = [], [], []
    for start in range(0, n_tot, chunk_size):
        end = min(start + chunk_size, n_tot)
        sim_chunk = cosine_similarity(item_user[start:end], item_user, dense_output=True)
        top_idx = np.argpartition(sim_chunk, -(k + 1), axis=1)[:, -(k + 1) :]
        top_w = np.take_along_axis(sim_chunk, top_idx, axis=1)
        w_sum = top_w.sum(axis=1, keepdims=True)
        w_norm = np.divide(top_w, w_sum, out=np.zeros_like(top_w), where=w_sum > 1e-12)
        for r_off in range(end - start):
            r_id = start + r_off
            sim_rows.extend([r_id] * (k + 1))
            sim_cols.extend(top_idx[r_off].tolist())
            sim_vals.extend(w_norm[r_off].tolist())

    sim_mat = sp.csr_matrix((sim_vals, (sim_rows, sim_cols)), shape=(n_tot, n_tot), dtype=np.float32)
    return _scipy_csr_to_torch(sim_mat)


class DCRecGraphReader(SeqReader):
    """ReChorus Helper Reader for DCRec: builds co-occurrence and similarity graphs without DGL."""

    def __init__(self, data_dir: str, sim_group: int = 4, use_cache: bool = True):
        super().__init__(data_dir)
        self.sim_group = sim_group
        cache_path = os.path.join(data_dir, f"graph_cache_k{sim_group}.pt")
        if use_cache and os.path.exists(cache_path):
            cached = torch.load(cache_path, map_location="cpu", weights_only=False)
            self.adj_graph_train = cached["adj_graph_train"]
            self.user_edges_train = cached["user_edges_train"]
            self.adj_neighbors_train = cached["adj_neighbors_train"]
            self.sim_graph_train = cached["sim_graph_train"]
            self.adj_graph_test = cached["adj_graph_test"]
            self.sim_graph_test = cached["sim_graph_test"]
            return

        self.adj_graph_train, self.user_edges_train, self.adj_neighbors_train = _build_adj_graph_data(
            self.train_raw_df, self.n_items
        )
        self.sim_graph_train = _build_sim_graph_data(
            self.train_raw_df, self.n_users, self.n_items, sim_group=sim_group
        )
        # For evaluation, use test sequences (matching DCRec's adj_graph_test / sim_graph_test)
        self.adj_graph_test, _, _ = _build_adj_graph_data(self.test_df, self.n_items)
        self.sim_graph_test = _build_sim_graph_data(
            self.test_df, self.n_users, self.n_items, sim_group=sim_group
        )
        if use_cache:
            torch.save(
                {
                    "adj_graph_train": self.adj_graph_train,
                    "user_edges_train": self.user_edges_train,
                    "adj_neighbors_train": self.adj_neighbors_train,
                    "sim_graph_train": self.sim_graph_train,
                    "adj_graph_test": self.adj_graph_test,
                    "sim_graph_test": self.sim_graph_test,
                },
                cache_path,
            )
