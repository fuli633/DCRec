"""ReChorus BaseModel, GeneralModel, and SequentialModel with inner Dataset class (Paper Section 2.3)."""

from typing import Any, Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset as TorchDataset


class BaseModel(nn.Module):
    """ReChorus BaseModel following Table 1 interface."""

    def __init__(self, reader, config: Dict[str, Any]):
        super().__init__()
        self.reader = reader
        self.config = config
        self.n_users: int = reader.n_users
        self.n_items: int = reader.n_items
        self.emb_size: int = int(config.get("emb_size", 64))
        self.check_list: Dict[str, List[float]] = {}
        self._define_params()
        self.apply(self.init_weights)

    def _define_params(self) -> None:
        raise NotImplementedError

    def init_weights(self, module: nn.Module) -> None:
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if hasattr(module, "bias") and module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.LayerNorm):
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)

    def forward(self, feed_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        raise NotImplementedError

    def loss(self, feed_dict: Dict[str, torch.Tensor], out_dict: Dict[str, torch.Tensor]):
        raise NotImplementedError

    def customize_parameters(self):
        return None

    def actions_before_train(self) -> None:
        pass

    def actions_before_epoch(self, epoch: int) -> None:
        self.check_list.clear()

    def record_check(self, name: str, val: torch.Tensor) -> None:
        """Record intermediate tensor mean for ReChorus check_list debugging (Section 2.5)."""
        if self.training:
            self.check_list.setdefault(name, []).append(float(val.detach().mean().item()))

    def get_check_summary(self) -> str:
        if not self.check_list:
            return ""
        parts = [f"{k}={np.mean(v):.3f}" for k, v in self.check_list.items()]
        return ", ".join(parts)

    def get_eval_item_embeddings(self) -> Optional[torch.Tensor]:
        return None

    def predict_candidates(
        self, feed_dict: Dict[str, torch.Tensor], eval_item_emb: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        raise NotImplementedError

    def predict_full(
        self, feed_dict: Dict[str, torch.Tensor], eval_item_emb: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        raise NotImplementedError

    class Dataset(TorchDataset):
        """ReChorus inner Dataset class converting reader rows into dict batches."""

        def __init__(self, reader, phase: str, model: "BaseModel"):
            self.reader = reader
            self.phase = phase
            self.model = model
            self.data = reader.parsed[phase]
            self.n_samples = len(self.data["user_id"])

        def __len__(self) -> int:
            return self.n_samples

        def __getitem__(self, index: int) -> Dict[str, Any]:
            return self.model._get_feed_dict(self.reader, self.phase, index)

        @staticmethod
        def collate_batch(batch: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
            out: Dict[str, torch.Tensor] = {}
            keys = batch[0].keys()
            for k in keys:
                vals = [b[k] for b in batch]
                if isinstance(vals[0], torch.Tensor):
                    out[k] = torch.stack(vals, dim=0)
                elif isinstance(vals[0], np.ndarray):
                    out[k] = torch.from_numpy(np.stack(vals, axis=0))
                else:
                    out[k] = torch.tensor(vals, dtype=torch.long)
            return out


class GeneralModel(BaseModel):
    """ReChorus GeneralModel: implements multi-negative generalized BPR loss (Paper Eq. 1)."""

    def __init__(self, reader, config: Dict[str, Any]):
        self.num_neg = int(config.get("num_neg", 4))
        super().__init__(reader, config)

    def _get_feed_dict(self, reader, phase: str, index: int) -> Dict[str, Any]:
        d = reader.parsed[phase]
        uid = int(d["user_id"][index])
        iid = int(d["item_id"][index])
        hist = d["history_items"][index]
        # Pad history for full-ranking evaluation masking
        L = reader.max_seq_len
        arr = np.zeros(L, dtype=np.int64)
        if hist:
            h = hist[-L:]
            arr[: len(h)] = h

        feed = {
            "user_id": uid,
            "item_id": iid,
            "history_items": arr,
        }
        if phase == "train":
            # Sample num_neg negatives avoiding user's seen set
            seen = reader.user_clicked_set.get(uid, set())
            negs = []
            while len(negs) < self.num_neg:
                cand = int(np.random.randint(1, self.n_items + 1))
                if cand != iid and cand not in seen:
                    negs.append(cand)
            feed["neg_items"] = np.array(negs, dtype=np.int64)
        else:
            cand_items = np.concatenate([[iid], d["neg_items"][index]])
            feed["cand_items"] = cand_items
        return feed

    def generalized_bpr_loss(self, pos_scores: torch.Tensor, neg_scores: torch.Tensor) -> torch.Tensor:
        """ReChorus Eq. (1): -log sigma(y_ui - sum_j alpha_j * y_uj), alpha = softmax(y_uj)."""
        alpha = F.softmax(neg_scores, dim=-1)
        weighted_neg = (alpha * neg_scores).sum(dim=-1)
        return -F.logsigmoid(pos_scores - weighted_neg).mean()


class SequentialModel(BaseModel):
    """ReChorus SequentialModel: handles padded history sequences, lengths, and CE/BPR losses."""

    def __init__(self, reader, config: Dict[str, Any]):
        self.max_seq_len: int = reader.max_seq_len
        super().__init__(reader, config)

    def _get_feed_dict(self, reader, phase: str, index: int) -> Dict[str, Any]:
        d = reader.parsed[phase]
        uid = int(d["user_id"][index])
        iid = int(d["item_id"][index])

        feed = {
            "user_id": uid,
            "item_id": iid,
            "history_items": d["history_padded"][index],
            "seq_len": int(d["seq_len"][index]),
        }
        if phase != "train":
            feed["cand_items"] = np.concatenate([[iid], d["neg_items"][index]])
        return feed

    @staticmethod
    def gather_indexes(output: torch.Tensor, gather_index: torch.Tensor) -> torch.Tensor:
        """Gather representation at last valid sequence position: [B, L, H] -> [B, H]."""
        gather_index = gather_index.view(-1, 1, 1).expand(-1, -1, output.shape[-1])
        return output.gather(dim=1, index=gather_index).squeeze(1)

    def get_eval_item_embeddings(self) -> Optional[torch.Tensor]:
        if hasattr(self, "item_embedding"):
            return self.item_embedding.weight
        return None

    def predict_candidates(
        self, feed_dict: Dict[str, torch.Tensor], eval_item_emb: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        out = self.forward(feed_dict)
        seq_output = out["seq_output"]  # [B, H]
        cand_items = feed_dict["cand_items"]  # [B, 101]
        if eval_item_emb is None:
            cand_emb = self.item_embedding(cand_items)
        else:
            cand_emb = eval_item_emb[cand_items]
        return torch.bmm(seq_output.unsqueeze(1), cand_emb.transpose(1, 2)).squeeze(1)

    def predict_full(
        self, feed_dict: Dict[str, torch.Tensor], eval_item_emb: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        out = self.forward(feed_dict)
        seq_output = out["seq_output"]  # [B, H]
        item_emb = eval_item_emb if eval_item_emb is not None else self.item_embedding.weight
        return torch.matmul(seq_output, item_emb.t())
