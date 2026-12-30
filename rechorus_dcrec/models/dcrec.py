"""Faithful pure-PyTorch migration of DCRec (WWW'23) into the ReChorus framework (zero DGL)."""

import random
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .base_model import SequentialModel


class CLLayer(nn.Module):
    """Contrastive learning layer matching RecBole DCRec CLLayer."""

    def __init__(self, num_hidden: int, tau: float = 1.0):
        super().__init__()
        self.tau = float(tau)

    @staticmethod
    def sim(z1: torch.Tensor, z2: torch.Tensor) -> torch.Tensor:
        z1 = F.normalize(z1, dim=-1)
        z2 = F.normalize(z2, dim=-1)
        return torch.mm(z1, z2.t())

    def vanilla_loss(self, z1: torch.Tensor, z2: torch.Tensor) -> torch.Tensor:
        sim_mat = torch.exp(self.sim(z1, z2) / self.tau)
        pos_pairs = sim_mat.diag()
        neg_pairs = sim_mat.sum(dim=1)
        return -torch.log(1e-8 + pos_pairs / (neg_pairs + 1e-8))


class SparseGCN(nn.Module):
    """Pure-PyTorch 2-layer residual GCN with edge dropout (equivalent to DGL GraphConv w/o weights)."""

    def __init__(self, dropout_prob: float = 0.5):
        super().__init__()
        self.dropout_prob = float(dropout_prob)

    def forward(
        self,
        indices: torch.Tensor,
        values: torch.Tensor,
        n_nodes: int,
        feature: torch.Tensor,
        edge_drop: bool = True,
    ) -> torch.Tensor:
        if self.training and edge_drop and self.dropout_prob > 0:
            keep_prob = 1.0 - self.dropout_prob
            mask = torch.rand_like(values) < keep_prob
            cur_vals = values * mask.to(values.dtype)
        else:
            cur_vals = values

        adj = torch.sparse_coo_tensor(indices, cur_vals, size=(n_nodes, n_nodes), is_coalesced=True)
        embs = [feature]
        x = feature
        for _ in range(2):
            x = torch.sparse.mm(adj, x)
            embs.append(x)
        return torch.mean(torch.stack(embs, dim=1), dim=1)


def _cal_kl_dcrec(target: torch.Tensor, inp: torch.Tensor) -> torch.Tensor:
    """KL divergence matching original DCRec cal_kl_1."""
    target = torch.clamp(target, min=1e-8)
    target = torch.log(target + 1e-8)
    inp = torch.log_softmax(inp + 1e-8, dim=0)
    return F.kl_div(inp, target, reduction="batchmean", log_target=True)


class DCRec(SequentialModel):
    """DCRec: Debiased Contrastive Learning for Sequential Recommendation (WWW 2023)."""

    def _define_params(self) -> None:
        self.n_layers = int(self.config.get("n_layers", 2))
        self.n_heads = int(self.config.get("n_heads", 2))
        self.inner_size = int(self.config.get("inner_size", self.emb_size * 4))
        self.hidden_dropout_prob = float(self.config.get("hidden_dropout_prob", 0.5))
        self.attn_dropout_prob = float(self.config.get("attn_dropout_prob", 0.5))
        self.graph_dropout = float(self.config.get("graph_dropout_prob", 0.5))
        self.cl_temp = float(self.config.get("cl_temp", 1.0))
        self.graphcl_enable = bool(self.config.get("graphcl_enable", True))
        self.graphcl_coef = float(self.config.get("graphcl_coefficient", 0.1))
        self.kl_weight = float(self.config.get("kl_weight", 0.01))
        self.weight_mean = float(self.config.get("weight_mean", 0.5))
        self.graph_view_fusion = bool(self.config.get("graph_view_fusion", True))

        self.n_nodes = self.n_items + 1
        self.item_embedding = nn.Embedding(self.n_nodes, self.emb_size, padding_idx=0)
        self.position_embedding = nn.Embedding(self.max_seq_len + 1, self.emb_size)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.emb_size,
            nhead=self.n_heads,
            dim_feedforward=self.inner_size,
            dropout=self.hidden_dropout_prob,
            activation="gelu",
            batch_first=True,
            norm_first=False,
        )
        self.trm_encoder = nn.TransformerEncoder(encoder_layer, num_layers=self.n_layers, enable_nested_tensor=False)
        self.emb_ln = nn.LayerNorm(self.emb_size, eps=1e-12)
        self.dropout = nn.Dropout(self.hidden_dropout_prob)

        self.cl_layer = CLLayer(self.emb_size, tau=self.cl_temp)

        # Fusion attention
        self.attn_weights = nn.Parameter(torch.Tensor(self.emb_size, self.emb_size))
        self.attn = nn.Parameter(torch.Tensor(1, self.emb_size))

        # Sparse graph structures registered as buffers for automatic GPU transfer
        self._register_graph_buffers()

        self.gcn = SparseGCN(self.graph_dropout)
        self.graph_ln = nn.LayerNorm(self.emb_size, eps=1e-12)
        self.loss_fct = nn.CrossEntropyLoss()

    def _register_graph_buffers(self) -> None:
        adj_tr = self.reader.adj_graph_train
        sim_tr = self.reader.sim_graph_train
        adj_te = self.reader.adj_graph_test
        sim_te = self.reader.sim_graph_test

        self.register_buffer("adj_tr_idx", adj_tr.indices())
        self.register_buffer("adj_tr_val", adj_tr.values())
        self.register_buffer("sim_tr_idx", sim_tr.indices())
        self.register_buffer("sim_tr_val", sim_tr.values())
        self.register_buffer("adj_te_idx", adj_te.indices())
        self.register_buffer("adj_te_val", adj_te.values())
        self.register_buffer("sim_te_idx", sim_te.indices())
        self.register_buffer("sim_te_val", sim_te.values())

        # Sorted 1D edge keys for one-time user edge index precomputation
        tr_keys = adj_tr.indices()[0] * self.n_nodes + adj_tr.indices()[1]
        sorted_keys, perm = torch.sort(tr_keys)
        non_self = adj_tr.indices()[0] != adj_tr.indices()[1]
        self.register_buffer("adj_tr_non_self", non_self)

        # Precompute flat CSR of adj_tr edge indices per user (eliminates per-batch searchsorted & Python loops)
        sorted_keys_np = sorted_keys.numpy()
        perm_np = perm.numpy()
        u_ptr = np.zeros(self.n_users + 1, dtype=np.int64)
        u_edge_chunks = []
        user_edges = self.reader.user_edges_train
        for u in range(self.n_users):
            pair = user_edges.get(u)
            if pair is not None and len(pair[0]) > 0:
                ea, eb = pair
                q_keys = ea * self.n_nodes + eb
                pos = np.searchsorted(sorted_keys_np, q_keys)
                pos_c = np.clip(pos, 0, len(sorted_keys_np) - 1)
                matched = sorted_keys_np[pos_c] == q_keys
                e_idx = np.unique(perm_np[pos_c[matched]])
                u_edge_chunks.append(e_idx)
                u_ptr[u + 1] = u_ptr[u] + len(e_idx)
            else:
                u_ptr[u + 1] = u_ptr[u]

        self.u_edge_ptr = u_ptr
        self.u_edge_ids = np.concatenate(u_edge_chunks) if u_edge_chunks else np.empty(0, dtype=np.int64)

    def init_weights(self, module: nn.Module) -> None:
        super().init_weights(module)
        if hasattr(self, "attn_weights") and isinstance(module, DCRec):
            nn.init.normal_(self.attn_weights, std=0.02)
            nn.init.normal_(self.attn, std=0.02)

    def gcn_forward(self, indices: torch.Tensor, values: torch.Tensor) -> torch.Tensor:
        item_emb = self.dropout(self.item_embedding.weight)
        light_out = self.gcn(indices, values, self.n_nodes, item_emb, edge_drop=self.training)
        return self.graph_ln(light_out + item_emb)

    def _encode_sequence(self, seq: torch.Tensor, seq_len: torch.Tensor) -> torch.Tensor:
        B, L = seq.shape
        pos_ids = torch.arange(L, dtype=torch.long, device=seq.device).unsqueeze(0).expand(B, L)
        x = self.item_embedding(seq) + self.position_embedding(pos_ids)
        x = self.dropout(self.emb_ln(x))
        # Bidirectional attention over valid sequence tokens (matching DCRec)
        pad_mask = seq == 0
        out = self.trm_encoder(x, src_key_padding_mask=pad_mask)
        return self.gather_indexes(out, seq_len - 1)

    def _fuse_views(
        self,
        seq_out: torch.Tensor,
        iadj_seq: torch.Tensor,
        isim_seq: torch.Tensor,
    ) -> torch.Tensor:
        mixed_x = torch.stack((seq_out, iadj_seq, isim_seq), dim=0)  # [3, B, H]
        weights = (torch.matmul(mixed_x, self.attn_weights.unsqueeze(0)) * self.attn).sum(-1)
        score = F.softmax(weights, dim=0).unsqueeze(-1)
        return (mixed_x * score).sum(0)

    def _build_batch_aug_graph_and_readout(
        self,
        user_ids: torch.Tensor,
        valid_items: torch.Tensor,
        raw_output_all: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Pure-GPU vectorized equivalent of graph_augment + graph_dual_neighbor_readout."""
        uids_np = user_ids.detach().cpu().numpy()
        u_ptr = self.u_edge_ptr
        u_ids = self.u_edge_ids
        slices = [u_ids[u_ptr[u] : u_ptr[u + 1]] for u in uids_np if u_ptr[u + 1] > u_ptr[u]]

        device = raw_output_all.device
        E = self.adj_tr_val.size(0)
        removed_mask = torch.zeros(E, dtype=torch.bool, device=device)
        if slices:
            batch_eidx = torch.from_numpy(np.concatenate(slices)).to(device, non_blocking=True)
            removed_mask[batch_eidx] = True

        aug_vals = self.adj_tr_val.masked_fill(removed_mask, 0.0)

        # Exact row-normalized dual neighbor mean readout via sparse matmul on GPU
        rows = self.adj_tr_idx[0]
        civ_mask = (removed_mask & self.adj_tr_non_self).to(raw_output_all.dtype)
        for_mask = ((~removed_mask) & self.adj_tr_non_self).to(raw_output_all.dtype)

        civ_deg = torch.zeros(self.n_nodes, dtype=raw_output_all.dtype, device=device)
        civ_deg.index_add_(0, rows, civ_mask)
        civ_w = civ_mask / civ_deg[rows].clamp(min=1.0)

        for_deg = torch.zeros(self.n_nodes, dtype=raw_output_all.dtype, device=device)
        for_deg.index_add_(0, rows, for_mask)
        for_w = for_mask / for_deg[rows].clamp(min=1.0)

        civ_adj = torch.sparse_coo_tensor(self.adj_tr_idx, civ_w, size=(self.n_nodes, self.n_nodes), is_coalesced=True)
        for_adj = torch.sparse_coo_tensor(self.adj_tr_idx, for_w, size=(self.n_nodes, self.n_nodes), is_coalesced=True)

        civil_nbr_ro = torch.sparse.mm(civ_adj, raw_output_all)[valid_items]
        foreign_nbr_ro = torch.sparse.mm(for_adj, raw_output_all)[valid_items]
        return aug_vals, civil_nbr_ro, foreign_nbr_ro

    def forward(self, feed_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        seq = feed_dict["history_items"]
        seq_len = feed_dict["seq_len"]
        seq_output = self._encode_sequence(seq, seq_len)

        if self.training and self.graphcl_enable:
            iadj_raw = self.gcn_forward(self.adj_tr_idx, self.adj_tr_val)
            isim_raw = self.gcn_forward(self.sim_tr_idx, self.sim_tr_val)
            last_items = seq.gather(1, (seq_len - 1).unsqueeze(1)).squeeze(1)
            iadj_seq = iadj_raw[last_items]
            isim_seq = isim_raw[last_items]

            aug_vals, civil_ro, foreign_ro = self._build_batch_aug_graph_and_readout(
                feed_dict["user_id"], last_items, iadj_raw
            )
            aug_raw = self.gcn_forward(self.adj_tr_idx, aug_vals)
            aug_seq = aug_raw[last_items]

            # Subgraph agreement (Eq. in DCRec)
            v1 = F.cosine_similarity(iadj_seq, aug_seq, eps=1e-12)
            v2 = F.cosine_similarity(iadj_seq, foreign_ro, eps=1e-12)
            v3 = F.cosine_similarity(civil_ro, foreign_ro, eps=1e-12)
            agreement = torch.sigmoid((v1 + v2 + v3) / 3.0)
            denom = (agreement.max() - agreement.min()).clamp(min=1e-8)
            agreement = (agreement - agreement.min()) / denom
            mean_ag = agreement.mean().clamp(min=1e-8)
            mainstream_w = (self.weight_mean / mean_ag) * agreement
            mainstream_w = mainstream_w.clone()
            mainstream_w[seq_len == 1] = self.weight_mean

            # Second stochastic sequence view (matching DCRec's two forward passes w/ dropout)
            aug_seq_output = self._encode_sequence(seq, seq_len)

            fused_seq = self._fuse_views(seq_output, iadj_seq, isim_seq) if self.graph_view_fusion else seq_output
            return {
                "seq_output": fused_seq,
                "aug_seq_output": aug_seq_output,
                "iadj_seq": iadj_seq,
                "isim_seq": isim_seq,
                "mainstream_w": mainstream_w,
            }

        return {"seq_output": seq_output}

    def loss(self, feed_dict: Dict[str, torch.Tensor], out_dict: Dict[str, torch.Tensor]):
        pos_items = feed_dict["item_id"]
        seq_output = out_dict["seq_output"]
        logits = torch.matmul(seq_output, self.item_embedding.weight.t())
        rec_loss = self.loss_fct(logits + 1e-8, pos_items)

        if not self.graphcl_enable:
            return rec_loss, {"ce": float(rec_loss.detach().item())}

        mainstream_w = out_dict["mainstream_w"]
        expected_dist = torch.normal(self.weight_mean, 0.1, size=mainstream_w.size(), device=mainstream_w.device)
        kl_loss = self.kl_weight * _cal_kl_dcrec(expected_dist.sort()[0], mainstream_w.sort()[0])
        personal_w = mainstream_w.max() - mainstream_w

        cl_adj = self.cl_layer.vanilla_loss(out_dict["aug_seq_output"], out_dict["iadj_seq"])
        cl_a2s = self.cl_layer.vanilla_loss(out_dict["iadj_seq"], out_dict["isim_seq"])
        cl_loss = (self.graphcl_coef * (mainstream_w * cl_adj + personal_w * cl_a2s)).mean()

        self.record_check("w_main", mainstream_w)
        self.record_check("w_pers", personal_w)

        total_loss = rec_loss + cl_loss + kl_loss
        return total_loss, {
            "ce": float(rec_loss.detach().item()),
            "cl": float(cl_loss.detach().item()),
            "kl": float(kl_loss.detach().item()),
        }

    def get_eval_item_embeddings(self) -> Optional[Dict[str, torch.Tensor]]:
        """Cache deterministic test graph embeddings once per evaluation pass for speed."""
        if self.graph_view_fusion:
            iadj_te = self.gcn_forward(self.adj_te_idx, self.adj_te_val)
            isim_te = self.gcn_forward(self.sim_te_idx, self.sim_te_val)
        else:
            iadj_te = None
            isim_te = None
        return {"item_emb": self.item_embedding.weight, "iadj_te": iadj_te, "isim_te": isim_te}

    def _get_eval_seq_repr(
        self, feed_dict: Dict[str, torch.Tensor], eval_cache: Optional[Dict[str, torch.Tensor]]
    ) -> torch.Tensor:
        seq = feed_dict["history_items"]
        seq_len = feed_dict["seq_len"]
        seq_output = self._encode_sequence(seq, seq_len)
        if self.graph_view_fusion and eval_cache is not None and eval_cache["iadj_te"] is not None:
            last_items = seq.gather(1, (seq_len - 1).unsqueeze(1)).squeeze(1)
            iadj_seq = eval_cache["iadj_te"][last_items]
            isim_seq = eval_cache["isim_te"][last_items]
            seq_output = self._fuse_views(seq_output, iadj_seq, isim_seq)
        return seq_output

    def predict_candidates(
        self, feed_dict: Dict[str, torch.Tensor], eval_item_emb: Optional[Dict[str, torch.Tensor]] = None
    ) -> torch.Tensor:
        seq_output = self._get_eval_seq_repr(feed_dict, eval_item_emb)
        item_emb = eval_item_emb["item_emb"] if eval_item_emb is not None else self.item_embedding.weight
        cand_emb = item_emb[feed_dict["cand_items"]]
        return torch.bmm(seq_output.unsqueeze(1), cand_emb.transpose(1, 2)).squeeze(1)

    def predict_full(
        self, feed_dict: Dict[str, torch.Tensor], eval_item_emb: Optional[Dict[str, torch.Tensor]] = None
    ) -> torch.Tensor:
        seq_output = self._get_eval_seq_repr(feed_dict, eval_item_emb)
        item_emb = eval_item_emb["item_emb"] if eval_item_emb is not None else self.item_embedding.weight
        return torch.matmul(seq_output, item_emb.t())
