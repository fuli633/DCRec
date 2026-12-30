"""AdaDCRec: Adaptive False-Negative-Debiased & Multi-Scale Graph DCRec (Proposed Innovation)."""

from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .dcrec import DCRec


class DebiasedCLLayer(nn.Module):
    """False-Negative Masked & Popularity-Calibrated Symmetric InfoNCE."""

    def __init__(self, tau: float = 0.8, pop_gamma: float = 0.2):
        super().__init__()
        self.tau = float(tau)
        self.pop_gamma = float(pop_gamma)

    def forward(
        self,
        z1: torch.Tensor,
        z2: torch.Tensor,
        anchor_items: torch.Tensor,
        pos_items: torch.Tensor,
        item_freq: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        z1 = F.normalize(z1, dim=-1)
        z2 = F.normalize(z2, dim=-1)
        B = z1.size(0)
        sim = torch.mm(z1, z2.t()) / self.tau  # [B, B]

        # Mask off-diagonal false negatives sharing the same anchor or target item
        same_anchor = anchor_items.unsqueeze(1) == anchor_items.unsqueeze(0)
        same_pos = pos_items.unsqueeze(1) == pos_items.unsqueeze(0)
        eye = torch.eye(B, dtype=torch.bool, device=z1.device)
        fn_mask = (same_anchor | same_pos) & (~eye)

        # Gentle inverse-popularity calibration weight on negative logits (log-space)
        if item_freq is not None and self.pop_gamma > 0:
            freqs = item_freq[anchor_items].clamp(min=1.0)
            avg_f = freqs.mean().clamp(min=1.0)
            # Negative propensity weight in [0.5, 2.0]
            neg_w = torch.clamp((avg_f / freqs) ** self.pop_gamma, min=0.5, max=2.0)
            log_w = torch.log(neg_w).unsqueeze(0).expand(B, B)
            # Keep diagonal unweighted (weight=1 -> log_w=0)
            log_w = log_w.masked_fill(eye, 0.0)
        else:
            log_w = 0.0

        def _dir_loss(logits_mat: torch.Tensor) -> torch.Tensor:
            pos_logit = logits_mat.diag()
            denom_logits = (logits_mat + log_w).masked_fill(fn_mask, -1e9)
            log_denom = torch.logsumexp(denom_logits, dim=1)
            return -(pos_logit - log_denom)

        return 0.5 * (_dir_loss(sim) + _dir_loss(sim.t()))


class AdaDCRec(DCRec):
    """Proposed improved DCRec with modular ablation flags:
      - use_fnm: False-Negative Masked & Popularity-Calibrated Symmetric CL
      - use_msgp: Multi-Scale Sequence-Aware Graph Pooling
      - use_stable_gate: Bounded Z-score/Sigmoid Disentanglement + Proper Normalized KL
      - use_debiased_head: Graph-Enhanced Cosine-Normalized Prediction Head
    """

    def _define_params(self) -> None:
        super()._define_params()
        self.use_fnm = bool(self.config.get("use_fnm", True))
        self.use_msgp = bool(self.config.get("use_msgp", True))
        self.use_stable_gate = bool(self.config.get("use_stable_gate", True))
        self.use_debiased_head = bool(self.config.get("use_debiased_head", True))
        self.pop_gamma = float(self.config.get("pop_gamma", 0.2))

        self.debiased_cl = DebiasedCLLayer(tau=self.cl_temp, pop_gamma=self.pop_gamma)

        # Register item frequency buffer on device for FNM-DCL
        self.register_buffer("item_freq_buf", torch.from_numpy(self.reader.item_freq).float())

        # Multi-scale sequence graph pooling parameters
        if self.use_msgp:
            self.msgp_q_proj = nn.Linear(self.emb_size, self.emb_size, bias=False)
            self.msgp_recency = nn.Parameter(torch.linspace(-1.0, 0.0, self.max_seq_len))
            self.msgp_gate_adj = nn.Parameter(torch.tensor(0.5))
            self.msgp_gate_sim = nn.Parameter(torch.tensor(0.5))

        # Debiased cosine head parameters
        if self.use_debiased_head:
            init_scale = float(self.config.get("logit_scale", 14.0))
            self.logit_scale = nn.Parameter(torch.tensor(float(torch.log(torch.tensor(init_scale)))))
            self.proto_graph_alpha = nn.Parameter(torch.tensor(-1.5))  # sigmoid(-1.5) ~ 0.18 graph residual

    def _sequence_graph_pool(
        self,
        seq: torch.Tensor,
        seq_len: torch.Tensor,
        seq_output: torch.Tensor,
        graph_raw: torch.Tensor,
        gate_param: Optional[nn.Parameter],
    ) -> torch.Tensor:
        """Aggregate sequence-wide graph signals guided by seq_output and recency, fused with last item."""
        last_items = seq.gather(1, (seq_len - 1).unsqueeze(1)).squeeze(1)
        last_g = graph_raw[last_items]  # [B, H]
        if not self.use_msgp or gate_param is None:
            return last_g

        B, L = seq.shape
        g_seq = graph_raw[seq]  # [B, L, H]
        q = self.msgp_q_proj(seq_output).unsqueeze(1)  # [B, 1, H]
        attn_logits = torch.bmm(q, g_seq.transpose(1, 2)).squeeze(1) / (self.emb_size ** 0.5)  # [B, L]
        # Recency bias aligned to sequence tail
        pos_idx = torch.arange(L, device=seq.device).unsqueeze(0).expand(B, L)
        dist_from_end = (seq_len.unsqueeze(1) - 1 - pos_idx).clamp(min=0, max=self.max_seq_len - 1)
        rec_idx = (self.max_seq_len - 1) - dist_from_end
        attn_logits = attn_logits + self.msgp_recency[rec_idx]

        pad_mask = seq == 0
        attn_logits = attn_logits.masked_fill(pad_mask, -1e9)
        alpha = F.softmax(attn_logits, dim=1).unsqueeze(-1)  # [B, L, 1]
        pooled_g = (alpha * g_seq).sum(dim=1)  # [B, H]

        lam = torch.sigmoid(gate_param)
        return lam * last_g + (1.0 - lam) * pooled_g

    def _compute_stable_weights(self, agreement: torch.Tensor, seq_len: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Bounded Z-score + sigmoid disentanglement around weight_mean."""
        if not self.use_stable_gate:
            denom = (agreement.max() - agreement.min()).clamp(min=1e-8)
            ag = (agreement - agreement.min()) / denom
            mean_ag = ag.mean().clamp(min=1e-8)
            mw = ((self.weight_mean / mean_ag) * ag).clone()
            mw[seq_len == 1] = self.weight_mean
            pw = mw.max() - mw
            return mw, pw

        ag_std = agreement.std(unbiased=False).clamp(min=1e-4)
        z = (agreement - agreement.mean()) / ag_std
        # Smoothly map into (0.05 * 2 * mu, 0.95 * 2 * mu), centered at mu
        mw = (2.0 * self.weight_mean) * torch.sigmoid(z)
        mw = mw.clone()
        mw[seq_len == 1] = self.weight_mean
        pw = (2.0 * self.weight_mean) - mw
        return mw, pw

    def _compute_item_prototypes(self, iadj_raw: torch.Tensor, isim_raw: torch.Tensor) -> torch.Tensor:
        if not self.use_debiased_head:
            return self.item_embedding.weight
        alpha = torch.sigmoid(self.proto_graph_alpha)
        graph_proto = 0.5 * (iadj_raw + isim_raw)
        return (1.0 - alpha) * self.item_embedding.weight + alpha * graph_proto

    def forward(self, feed_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        seq = feed_dict["history_items"]
        seq_len = feed_dict["seq_len"]
        seq_output = self._encode_sequence(seq, seq_len)

        if self.training and self.graphcl_enable:
            iadj_raw = self.gcn_forward(self.adj_tr_idx, self.adj_tr_val)
            isim_raw = self.gcn_forward(self.sim_tr_idx, self.sim_tr_val)
            last_items = seq.gather(1, (seq_len - 1).unsqueeze(1)).squeeze(1)

            iadj_seq = self._sequence_graph_pool(seq, seq_len, seq_output, iadj_raw, getattr(self, "msgp_gate_adj", None))
            isim_seq = self._sequence_graph_pool(seq, seq_len, seq_output, isim_raw, getattr(self, "msgp_gate_sim", None))

            aug_vals, civil_ro, foreign_ro = self._build_batch_aug_graph_and_readout(
                feed_dict["user_id"], last_items, iadj_raw
            )
            aug_raw = self.gcn_forward(self.adj_tr_idx, aug_vals)
            aug_seq = aug_raw[last_items]
            iadj_last = iadj_raw[last_items]

            v1 = F.cosine_similarity(iadj_last, aug_seq, eps=1e-12)
            v2 = F.cosine_similarity(iadj_last, foreign_ro, eps=1e-12)
            v3 = F.cosine_similarity(civil_ro, foreign_ro, eps=1e-12)
            agreement = (v1 + v2 + v3) / 3.0 if self.use_stable_gate else torch.sigmoid((v1 + v2 + v3) / 3.0)

            mainstream_w, personal_w = self._compute_stable_weights(agreement, seq_len)
            aug_seq_output = self._encode_sequence(seq, seq_len)

            fused_seq = self._fuse_views(seq_output, iadj_seq, isim_seq) if self.graph_view_fusion else seq_output
            item_proto = self._compute_item_prototypes(iadj_raw, isim_raw)

            return {
                "seq_output": fused_seq,
                "aug_seq_output": aug_seq_output,
                "iadj_seq": iadj_seq,
                "isim_seq": isim_seq,
                "last_items": last_items,
                "mainstream_w": mainstream_w,
                "personal_w": personal_w,
                "item_proto": item_proto,
            }

        return {"seq_output": seq_output}

    def loss(self, feed_dict: Dict[str, torch.Tensor], out_dict: Dict[str, torch.Tensor]):
        pos_items = feed_dict["item_id"]
        seq_output = out_dict["seq_output"]
        item_proto = out_dict.get("item_proto", self.item_embedding.weight)

        if self.use_debiased_head:
            scale = torch.clamp(torch.exp(self.logit_scale), min=1.0, max=30.0)
            q_norm = F.normalize(seq_output, dim=-1)
            k_norm = F.normalize(item_proto, dim=-1)
            logits = scale * torch.matmul(q_norm, k_norm.t())
            rec_loss = self.loss_fct(logits, pos_items)
        else:
            logits = torch.matmul(seq_output, item_proto.t())
            rec_loss = self.loss_fct(logits + 1e-8, pos_items)

        if not self.graphcl_enable:
            return rec_loss, {"ce": float(rec_loss.detach().item())}

        mainstream_w = out_dict["mainstream_w"]
        personal_w = out_dict["personal_w"]

        if self.use_stable_gate:
            expected_dist = torch.normal(self.weight_mean, 0.1, size=mainstream_w.size(), device=mainstream_w.device)
            p_target = F.softmax(expected_dist.sort()[0] / 0.1, dim=0)
            log_p_pred = F.log_softmax(mainstream_w.sort()[0] / 0.1, dim=0)
            kl_loss = self.kl_weight * F.kl_div(log_p_pred, p_target, reduction="sum")
        else:
            from .dcrec import _cal_kl_dcrec
            expected_dist = torch.normal(self.weight_mean, 0.1, size=mainstream_w.size(), device=mainstream_w.device)
            kl_loss = self.kl_weight * _cal_kl_dcrec(expected_dist.sort()[0], mainstream_w.sort()[0])

        if self.use_fnm:
            last_items = out_dict["last_items"]
            cl_adj = self.debiased_cl(out_dict["aug_seq_output"], out_dict["iadj_seq"], last_items, pos_items, self.item_freq_buf)
            cl_a2s = self.debiased_cl(out_dict["iadj_seq"], out_dict["isim_seq"], last_items, pos_items, self.item_freq_buf)
        else:
            cl_adj = self.cl_layer.vanilla_loss(out_dict["aug_seq_output"], out_dict["iadj_seq"])
            cl_a2s = self.cl_layer.vanilla_loss(out_dict["iadj_seq"], out_dict["isim_seq"])

        cl_loss = (self.graphcl_coef * (mainstream_w * cl_adj + personal_w * cl_a2s)).mean()

        self.record_check("w_main", mainstream_w)
        self.record_check("w_pers", personal_w)
        if self.use_debiased_head:
            self.record_check("scale", torch.exp(self.logit_scale))

        total_loss = rec_loss + cl_loss + kl_loss
        return total_loss, {
            "ce": float(rec_loss.detach().item()),
            "cl": float(cl_loss.detach().item()),
            "kl": float(kl_loss.detach().item()),
        }

    def get_eval_item_embeddings(self) -> Optional[Dict[str, torch.Tensor]]:
        iadj_te = self.gcn_forward(self.adj_te_idx, self.adj_te_val)
        isim_te = self.gcn_forward(self.sim_te_idx, self.sim_te_val)
        item_proto = self._compute_item_prototypes(iadj_te, isim_te)
        return {"item_emb": item_proto, "iadj_te": iadj_te, "isim_te": isim_te}

    def _get_eval_seq_repr(
        self, feed_dict: Dict[str, torch.Tensor], eval_cache: Optional[Dict[str, torch.Tensor]]
    ) -> torch.Tensor:
        seq = feed_dict["history_items"]
        seq_len = feed_dict["seq_len"]
        seq_output = self._encode_sequence(seq, seq_len)
        if self.graph_view_fusion and eval_cache is not None and eval_cache["iadj_te"] is not None:
            iadj_seq = self._sequence_graph_pool(seq, seq_len, seq_output, eval_cache["iadj_te"], getattr(self, "msgp_gate_adj", None))
            isim_seq = self._sequence_graph_pool(seq, seq_len, seq_output, eval_cache["isim_te"], getattr(self, "msgp_gate_sim", None))
            seq_output = self._fuse_views(seq_output, iadj_seq, isim_seq)
        return seq_output

    def predict_candidates(
        self, feed_dict: Dict[str, torch.Tensor], eval_item_emb: Optional[Dict[str, torch.Tensor]] = None
    ) -> torch.Tensor:
        seq_output = self._get_eval_seq_repr(feed_dict, eval_item_emb)
        item_emb = eval_item_emb["item_emb"] if eval_item_emb is not None else self.item_embedding.weight
        cand_emb = item_emb[feed_dict["cand_items"]]
        if self.use_debiased_head:
            seq_output = F.normalize(seq_output, dim=-1)
            cand_emb = F.normalize(cand_emb, dim=-1)
        return torch.bmm(seq_output.unsqueeze(1), cand_emb.transpose(1, 2)).squeeze(1)

    def predict_full(
        self, feed_dict: Dict[str, torch.Tensor], eval_item_emb: Optional[Dict[str, torch.Tensor]] = None
    ) -> torch.Tensor:
        seq_output = self._get_eval_seq_repr(feed_dict, eval_item_emb)
        item_emb = eval_item_emb["item_emb"] if eval_item_emb is not None else self.item_embedding.weight
        if self.use_debiased_head:
            seq_output = F.normalize(seq_output, dim=-1)
            item_emb = F.normalize(item_emb, dim=-1)
        return torch.matmul(seq_output, item_emb.t())
