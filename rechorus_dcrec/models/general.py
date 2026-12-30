"""ReChorus General Models: POP and BPRMF."""

from typing import Any, Dict, Optional

import torch
import torch.nn as nn

from .base_model import BaseModel, GeneralModel


class POP(BaseModel):
    """Popularity baseline recommending items by training interaction frequency."""

    def _define_params(self) -> None:
        freq = torch.from_numpy(self.reader.item_freq).float()
        self.register_buffer("item_pop", freq)
        # Dummy parameter so optimizer initialization never fails
        self._dummy = nn.Parameter(torch.zeros(1))

    def _get_feed_dict(self, reader, phase: str, index: int) -> Dict[str, Any]:
        d = reader.parsed[phase]
        uid = int(d["user_id"][index])
        iid = int(d["item_id"][index])
        hist = d["history_items"][index]
        L = reader.max_seq_len
        arr = torch.zeros(L, dtype=torch.long)
        if hist:
            h = hist[-L:]
            arr[: len(h)] = torch.tensor(h, dtype=torch.long)
        feed = {"user_id": uid, "item_id": iid, "history_items": arr}
        if phase != "train":
            import numpy as np
            feed["cand_items"] = np.concatenate([[iid], d["neg_items"][index]])
        return feed

    def forward(self, feed_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        return {}

    def loss(self, feed_dict: Dict[str, torch.Tensor], out_dict: Dict[str, torch.Tensor]):
        return self._dummy.sum() * 0.0

    def predict_candidates(
        self, feed_dict: Dict[str, torch.Tensor], eval_item_emb: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        return self.item_pop[feed_dict["cand_items"]]

    def predict_full(
        self, feed_dict: Dict[str, torch.Tensor], eval_item_emb: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        B = feed_dict["user_id"].size(0)
        return self.item_pop.unsqueeze(0).expand(B, -1).clone()


class BPRMF(GeneralModel):
    """Bayesian Personalized Ranking Matrix Factorization (ReChorus generalized multi-neg BPR)."""

    def _define_params(self) -> None:
        self.user_embedding = nn.Embedding(self.n_users + 1, self.emb_size)
        self.item_embedding = nn.Embedding(self.n_items + 1, self.emb_size, padding_idx=0)

    def forward(self, feed_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        u_emb = self.user_embedding(feed_dict["user_id"])  # [B, H]
        pos_emb = self.item_embedding(feed_dict["item_id"])  # [B, H]
        pos_scores = (u_emb * pos_emb).sum(dim=-1)
        out = {"u_emb": u_emb, "pos_scores": pos_scores}
        if "neg_items" in feed_dict:
            neg_emb = self.item_embedding(feed_dict["neg_items"])  # [B, N, H]
            neg_scores = torch.bmm(neg_emb, u_emb.unsqueeze(-1)).squeeze(-1)  # [B, N]
            out["neg_scores"] = neg_scores
        return out

    def loss(self, feed_dict: Dict[str, torch.Tensor], out_dict: Dict[str, torch.Tensor]):
        loss = self.generalized_bpr_loss(out_dict["pos_scores"], out_dict["neg_scores"])
        return loss, {"bpr": float(loss.detach().item())}

    def predict_candidates(
        self, feed_dict: Dict[str, torch.Tensor], eval_item_emb: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        u_emb = self.user_embedding(feed_dict["user_id"])  # [B, H]
        cand_emb = self.item_embedding(feed_dict["cand_items"])  # [B, 101, H]
        return torch.bmm(u_emb.unsqueeze(1), cand_emb.transpose(1, 2)).squeeze(1)

    def predict_full(
        self, feed_dict: Dict[str, torch.Tensor], eval_item_emb: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        u_emb = self.user_embedding(feed_dict["user_id"])
        return torch.matmul(u_emb, self.item_embedding.weight.t())
