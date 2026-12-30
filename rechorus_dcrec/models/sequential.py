"""ReChorus Sequential Baselines: GRU4Rec, NARM, Caser, and SASRec."""

import math
from typing import Any, Dict

import torch
import torch.nn as nn
import torch.nn.functional as F

from .base_model import SequentialModel


class GRU4Rec(SequentialModel):
    """Session-based recommendation with GRU (Hidasi et al., ICLR 2016)."""

    def _define_params(self) -> None:
        self.hidden_size = int(self.config.get("hidden_size", self.emb_size))
        self.num_layers = int(self.config.get("num_layers", 1))
        self.dropout_prob = float(self.config.get("dropout", 0.3))

        self.item_embedding = nn.Embedding(self.n_items + 1, self.emb_size, padding_idx=0)
        self.emb_dropout = nn.Dropout(self.dropout_prob)
        self.gru = nn.GRU(
            self.emb_size,
            self.hidden_size,
            num_layers=self.num_layers,
            bias=False,
            batch_first=True,
        )
        self.dense = nn.Linear(self.hidden_size, self.emb_size)
        self.loss_fct = nn.CrossEntropyLoss()

    def forward(self, feed_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        seq = feed_dict["history_items"]
        seq_len = feed_dict["seq_len"]
        emb = self.emb_dropout(self.item_embedding(seq))
        gru_out, _ = self.gru(emb)
        last_out = self.gather_indexes(gru_out, seq_len - 1)
        seq_output = self.dense(last_out)
        return {"seq_output": seq_output}

    def loss(self, feed_dict: Dict[str, torch.Tensor], out_dict: Dict[str, torch.Tensor]):
        logits = torch.matmul(out_dict["seq_output"], self.item_embedding.weight.t())
        loss = self.loss_fct(logits, feed_dict["item_id"])
        return loss, {"ce": float(loss.detach().item())}


class NARM(SequentialModel):
    """Neural Attentive Session-based Recommendation (Li et al., CIKM 2017)."""

    def _define_params(self) -> None:
        self.hidden_size = int(self.config.get("hidden_size", self.emb_size))
        self.dropout_prob = float(self.config.get("dropout", 0.3))

        self.item_embedding = nn.Embedding(self.n_items + 1, self.emb_size, padding_idx=0)
        self.emb_dropout = nn.Dropout(self.dropout_prob)
        self.gru = nn.GRU(self.emb_size, self.hidden_size, batch_first=True)
        self.a_1 = nn.Linear(self.hidden_size, self.hidden_size, bias=False)
        self.a_2 = nn.Linear(self.hidden_size, self.hidden_size, bias=False)
        self.v_t = nn.Linear(self.hidden_size, 1, bias=False)
        self.ct_dropout = nn.Dropout(0.5)
        self.b = nn.Linear(2 * self.hidden_size, self.emb_size, bias=False)
        self.loss_fct = nn.CrossEntropyLoss()

    def forward(self, feed_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        seq = feed_dict["history_items"]
        seq_len = feed_dict["seq_len"]
        emb = self.emb_dropout(self.item_embedding(seq))
        gru_out, _ = self.gru(emb)

        c_global = self.gather_indexes(gru_out, seq_len - 1)  # [B, H]
        q1 = self.a_1(gru_out)
        q2 = self.a_2(c_global).unsqueeze(1)
        mask = (seq > 0).unsqueeze(-1)
        alpha = self.v_t(torch.sigmoid(q1 + q2))  # [B, L, 1]
        alpha = alpha.masked_fill(~mask, -1e9)
        alpha = F.softmax(alpha, dim=1)
        c_local = (alpha * gru_out).sum(dim=1)  # [B, H]

        c_t = self.ct_dropout(torch.cat([c_local, c_global], dim=-1))
        seq_output = self.b(c_t)
        return {"seq_output": seq_output}

    def loss(self, feed_dict: Dict[str, torch.Tensor], out_dict: Dict[str, torch.Tensor]):
        logits = torch.matmul(out_dict["seq_output"], self.item_embedding.weight.t())
        loss = self.loss_fct(logits, feed_dict["item_id"])
        return loss, {"ce": float(loss.detach().item())}


class Caser(SequentialModel):
    """Convolutional Sequence Embedding Recommendation (Tang & Wang, WSDM 2018)."""

    def _define_params(self) -> None:
        self.nv = int(self.config.get("nv", 4))
        self.nh = int(self.config.get("nh", 16))
        self.dropout_prob = float(self.config.get("dropout", 0.4))

        self.item_embedding = nn.Embedding(self.n_items + 1, self.emb_size, padding_idx=0)
        self.user_embedding = nn.Embedding(self.n_users + 1, self.emb_size)

        self.conv_v = nn.Conv2d(1, self.nv, (self.max_seq_len, 1))
        lengths = [i + 1 for i in range(min(self.max_seq_len, 8))]
        self.conv_h = nn.ModuleList([nn.Conv2d(1, self.nh, (i, self.emb_size)) for i in lengths])

        fc1_dim_v = self.nv * self.emb_size
        fc1_dim_h = self.nh * len(lengths)
        self.fc1 = nn.Linear(fc1_dim_v + fc1_dim_h, self.emb_size)
        self.fc2 = nn.Linear(self.emb_size * 2, self.emb_size)
        self.dropout = nn.Dropout(self.dropout_prob)
        self.loss_fct = nn.CrossEntropyLoss()

    def forward(self, feed_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        seq = feed_dict["history_items"]
        uid = feed_dict["user_id"]
        item_embs = self.item_embedding(seq).unsqueeze(1)  # [B, 1, L, H]
        user_emb = self.user_embedding(uid)

        out_v = self.conv_v(item_embs).view(seq.size(0), -1)
        out_hs = []
        for conv in self.conv_h:
            conv_out = F.relu(conv(item_embs).squeeze(3))  # [B, nh, L']
            pool_out = F.max_pool1d(conv_out, conv_out.size(2)).squeeze(2)
            out_hs.append(pool_out)
        out_h = torch.cat(out_hs, dim=1)

        z = F.relu(self.fc1(self.dropout(torch.cat([out_v, out_h], dim=1))))
        seq_output = self.fc2(torch.cat([z, user_emb], dim=1))
        return {"seq_output": seq_output}

    def loss(self, feed_dict: Dict[str, torch.Tensor], out_dict: Dict[str, torch.Tensor]):
        logits = torch.matmul(out_dict["seq_output"], self.item_embedding.weight.t())
        loss = self.loss_fct(logits, feed_dict["item_id"])
        return loss, {"ce": float(loss.detach().item())}


class SASRec(SequentialModel):
    """Self-Attentive Sequential Recommendation (Kang & McAuley, ICDM 2018)."""

    def _define_params(self) -> None:
        self.n_layers = int(self.config.get("n_layers", 2))
        self.n_heads = int(self.config.get("n_heads", 2))
        self.inner_size = int(self.config.get("inner_size", self.emb_size * 4))
        self.hidden_dropout_prob = float(self.config.get("hidden_dropout_prob", 0.3))
        self.attn_dropout_prob = float(self.config.get("attn_dropout_prob", 0.3))

        self.item_embedding = nn.Embedding(self.n_items + 1, self.emb_size, padding_idx=0)
        self.position_embedding = nn.Embedding(self.max_seq_len + 1, self.emb_size)
        self.emb_ln = nn.LayerNorm(self.emb_size, eps=1e-12)
        self.emb_dropout = nn.Dropout(self.hidden_dropout_prob)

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
        self.loss_fct = nn.CrossEntropyLoss()

    def forward(self, feed_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        seq = feed_dict["history_items"]
        seq_len = feed_dict["seq_len"]
        B, L = seq.shape

        pos_ids = torch.arange(L, dtype=torch.long, device=seq.device).unsqueeze(0).expand(B, L)
        x = self.item_embedding(seq) + self.position_embedding(pos_ids)
        x = self.emb_dropout(self.emb_ln(x))

        # Causal + key padding mask
        causal_mask = torch.triu(torch.ones((L, L), device=seq.device, dtype=torch.bool), diagonal=1)
        pad_mask = seq == 0
        out = self.trm_encoder(x, mask=causal_mask, src_key_padding_mask=pad_mask)
        seq_output = self.gather_indexes(out, seq_len - 1)
        return {"seq_output": seq_output}

    def loss(self, feed_dict: Dict[str, torch.Tensor], out_dict: Dict[str, torch.Tensor]):
        logits = torch.matmul(out_dict["seq_output"], self.item_embedding.weight.t())
        loss = self.loss_fct(logits, feed_dict["item_id"])
        return loss, {"ce": float(loss.detach().item())}
