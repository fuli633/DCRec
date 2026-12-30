"""ReChorus Runner Layer: unified training, early stopping, sampled & full-ranking evaluation, and debiasing metrics."""

import copy
import logging
import os
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader

from .models.base_model import BaseModel


def _compute_metrics_from_ranks(
    ranks: np.ndarray,
    topks: List[int],
    prefix: str = "",
) -> Dict[str, float]:
    """ReChorus vectorized Top-K metric calculation (Paper Eq. 3): HR@K, NDCG@K, MRR."""
    metrics: Dict[str, float] = {}
    for k in topks:
        hit = (ranks <= k).astype(np.float64)
        ndcg = np.where(ranks <= k, 1.0 / np.log2(ranks + 1.0), 0.0)
        metrics[f"{prefix}HR@{k}"] = float(hit.mean())
        metrics[f"{prefix}NDCG@{k}"] = float(ndcg.mean())
    metrics[f"{prefix}MRR"] = float((1.0 / ranks).mean())
    return metrics


class BaseRunner:
    """ReChorus BaseRunner: standardized fit, train, predict, and evaluate pipeline."""

    def __init__(
        self,
        model: BaseModel,
        reader,
        device: torch.device,
        lr: float = 1e-3,
        weight_decay: float = 0.0,
        epochs: int = 100,
        batch_size: int = 256,
        eval_batch_size: int = 256,
        early_stop: int = 10,
        topks: Tuple[int, ...] = (1, 5, 10),
        main_metric: str = "NDCG@10",
        save_dir: str = "rechorus_saved",
        exp_name: str = "exp",
        logger: Optional[logging.Logger] = None,
        eval_full: bool = False,
        num_workers: int = 0,
        grad_clip: float = 5.0,
    ):
        self.model = model.to(device)
        self.reader = reader
        self.device = device
        self.lr = lr
        self.weight_decay = weight_decay
        self.epochs = epochs
        self.batch_size = batch_size
        self.eval_batch_size = eval_batch_size
        self.early_stop = early_stop
        self.topks = list(topks)
        self.main_metric = main_metric
        self.save_dir = save_dir
        self.exp_name = exp_name
        self.logger = logger
        self.eval_full = eval_full
        self.num_workers = num_workers
        self.grad_clip = grad_clip

        os.makedirs(self.save_dir, exist_ok=True)
        self.ckpt_path = os.path.join(self.save_dir, f"{self.exp_name}.pt")
        self.optimizer = self._build_optimizer()

    def _log(self, msg: str) -> None:
        if self.logger is not None:
            self.logger.info(msg)
        else:
            print(msg)

    def _build_optimizer(self) -> torch.optim.Optimizer:
        params = self.model.customize_parameters()
        if params is None:
            params = self.model.parameters()
        return torch.optim.Adam(params, lr=self.lr, weight_decay=self.weight_decay)

    def _make_loader(self, phase: str, shuffle: bool) -> DataLoader:
        ds = self.model.Dataset(self.reader, phase, self.model)
        bs = self.batch_size if phase == "train" else self.eval_batch_size
        return DataLoader(
            ds,
            batch_size=bs,
            shuffle=shuffle,
            num_workers=self.num_workers,
            collate_fn=ds.collate_batch,
            pin_memory=(self.device.type == "cuda"),
        )

    def _to_device(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        out = {}
        for k, v in batch.items():
            if isinstance(v, torch.Tensor):
                out[k] = v.to(self.device, non_blocking=True)
            else:
                out[k] = v
        return out

    def fit(self, train_loader: DataLoader) -> Tuple[float, Dict[str, float]]:
        """Run one training epoch and return total average loss and component averages."""
        self.model.train()
        total_loss = 0.0
        comp_sums: Dict[str, float] = {}
        n_batches = 0

        for batch in train_loader:
            batch = self._to_device(batch)
            self.optimizer.zero_grad(set_to_none=True)
            out_dict = self.model(batch)
            loss_res = self.model.loss(batch, out_dict)

            if isinstance(loss_res, tuple):
                loss = loss_res[0]
                comps = loss_res[1]
            else:
                loss = loss_res
                comps = {"loss": float(loss.detach().item())}

            loss.backward()
            if self.grad_clip and self.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
            self.optimizer.step()

            total_loss += float(loss.detach().item())
            for ck, cv in comps.items():
                comp_sums[ck] = comp_sums.get(ck, 0.0) + float(cv)
            n_batches += 1

        n_batches = max(1, n_batches)
        comp_avgs = {k: v / n_batches for k, v in comp_sums.items()}
        return total_loss / n_batches, comp_avgs

    @torch.no_grad()
    def evaluate(self, phase: str = "test", compute_full: Optional[bool] = None) -> Tuple[Dict[str, float], float]:
        """Evaluate on dev or test under pop100 sampled ranking (and optionally full-catalog ranking)."""
        self.model.eval()
        t0 = time.perf_counter()
        use_full = self.eval_full if compute_full is None else compute_full
        loader = self._make_loader(phase, shuffle=False)

        sampled_ranks: List[np.ndarray] = []
        sampled_top10_items: List[np.ndarray] = []
        full_ranks: List[np.ndarray] = []
        full_top10_items: List[np.ndarray] = []
        target_items_all: List[np.ndarray] = []
        seq_lens_all: List[np.ndarray] = []

        # Precompute item embedding table for fast scoring if supported
        eval_item_emb = self.model.get_eval_item_embeddings()

        for batch in loader:
            batch_dev = self._to_device(batch)
            # Sampled evaluation (pos at col 0, 100 pop negs at cols 1..100)
            scores_sampled = self.model.predict_candidates(batch_dev, eval_item_emb=eval_item_emb)
            # Positive item is column 0; rank = 1 + number of negatives strictly greater (tie-safe with >= minus 1)
            pos_scores = scores_sampled[:, :1]
            # Standard tie-aware rank: 1 + count(neg > pos) + 0.5*count(neg == pos) or strict > + 1
            ranks_s = (scores_sampled[:, 1:] >= pos_scores).sum(dim=1).cpu().numpy() + 1
            sampled_ranks.append(ranks_s)

            # Collect top-10 predicted item IDs for AvgPop@10
            _, top10_idx = torch.topk(scores_sampled, k=min(10, scores_sampled.size(1)), dim=1)
            cand_ids = batch_dev["cand_items"]  # [B, 101]
            top10_ids = torch.gather(cand_ids, 1, top10_idx).cpu().numpy()
            sampled_top10_items.append(top10_ids)

            pos_items = batch["item_id"].numpy()
            target_items_all.append(pos_items)
            if "seq_len" in batch:
                seq_lens_all.append(batch["seq_len"].numpy())

            if use_full:
                full_scores = self.model.predict_full(batch_dev, eval_item_emb=eval_item_emb)
                # Mask padding item 0 and seen history items (except target) to -inf (ReChorus Section 2.4)
                full_scores[:, 0] = -1e9
                if "history_items" in batch_dev:
                    hist = batch_dev["history_items"]  # [B, L]
                    valid_mask = hist > 0
                    row_idx = torch.arange(hist.size(0), device=hist.device).unsqueeze(1).expand_as(hist)
                    full_scores[row_idx[valid_mask], hist[valid_mask]] = -1e9
                pos_ids_dev = batch_dev["item_id"]
                pos_full_scores = full_scores.gather(1, pos_ids_dev.unsqueeze(1))
                ranks_f = (full_scores >= pos_full_scores).sum(dim=1).cpu().numpy()  # includes pos itself -> >=1
                full_ranks.append(ranks_f)
                _, top10_f = torch.topk(full_scores, k=10, dim=1)
                full_top10_items.append(top10_f.cpu().numpy())

        eval_time = time.perf_counter() - t0
        sampled_ranks_arr = np.concatenate(sampled_ranks, axis=0)
        targets_arr = np.concatenate(target_items_all, axis=0)
        top10_s_arr = np.concatenate(sampled_top10_items, axis=0)

        results = _compute_metrics_from_ranks(sampled_ranks_arr, self.topks, prefix="")

        # Popularity & Long-Tail debiasing metrics
        item_freq = self.reader.item_freq
        tail_thresh = self.reader.tail_freq_threshold
        target_freqs = item_freq[targets_arr]
        tail_mask = target_freqs <= tail_thresh
        head_mask = ~tail_mask
        if tail_mask.sum() > 0:
            tail_m = _compute_metrics_from_ranks(sampled_ranks_arr[tail_mask], [5, 10], prefix="Tail_")
            results.update(tail_m)
        if head_mask.sum() > 0:
            head_m = _compute_metrics_from_ranks(sampled_ranks_arr[head_mask], [5, 10], prefix="Head_")
            results.update(head_m)
        results["AvgPop@10"] = float(item_freq[top10_s_arr].mean())

        if use_full and full_ranks:
            full_ranks_arr = np.concatenate(full_ranks, axis=0)
            top10_f_arr = np.concatenate(full_top10_items, axis=0)
            results.update(_compute_metrics_from_ranks(full_ranks_arr, self.topks, prefix="Full_"))
            if tail_mask.sum() > 0:
                results.update(_compute_metrics_from_ranks(full_ranks_arr[tail_mask], [5, 10], prefix="Full_Tail_"))
            results["Full_AvgPop@10"] = float(item_freq[top10_f_arr].mean())

        return results, eval_time

    def train(self) -> Dict[str, object]:
        """Full training loop with validation early stopping, timing, and best checkpoint restoration."""
        self.model.actions_before_train()
        train_loader = self._make_loader("train", shuffle=True)

        best_val = -1.0
        best_epoch = 0
        best_dev_metrics: Dict[str, float] = {}
        patience_cnt = 0
        epoch_times: List[float] = []
        history: List[Dict[str, float]] = []

        if self.epochs == 0:
            # Non-parametric models like POP
            dev_metrics, _ = self.evaluate("dev")
            test_metrics, eval_time = self.evaluate("test", compute_full=self.eval_full)
            return {
                "best_epoch": 0,
                "train_time_per_epoch": 0.0,
                "eval_time": eval_time,
                "dev_metrics": dev_metrics,
                "test_metrics": test_metrics,
                "history": [],
            }

        for epoch in range(1, self.epochs + 1):
            self.model.actions_before_epoch(epoch)
            t0 = time.perf_counter()
            avg_loss, comp_avgs = self.fit(train_loader)
            ep_time = time.perf_counter() - t0
            epoch_times.append(ep_time)

            dev_metrics, dev_eval_time = self.evaluate("dev", compute_full=False)
            cur_val = dev_metrics.get(self.main_metric, dev_metrics["NDCG@10"])

            row = {"epoch": epoch, "loss": avg_loss, "train_time": ep_time, **comp_avgs, **dev_metrics}
            history.append(row)

            # Check intermediate variables (ReChorus Section 2.5)
            check_summary = self.model.get_check_summary()
            check_str = f" | {check_summary}" if check_summary else ""

            self._log(
                f"Epoch {epoch:03d} | loss={avg_loss:.4f} | "
                f"dev HR@5={dev_metrics['HR@5']:.4f} NDCG@5={dev_metrics['NDCG@5']:.4f} "
                f"HR@10={dev_metrics['HR@10']:.4f} NDCG@10={dev_metrics['NDCG@10']:.4f} | "
                f"t={ep_time:.2f}s{check_str}"
            )

            if cur_val > best_val + 1e-6:
                best_val = cur_val
                best_epoch = epoch
                best_dev_metrics = copy.deepcopy(dev_metrics)
                patience_cnt = 0
                torch.save(self.model.state_dict(), self.ckpt_path)
            else:
                patience_cnt += 1
                if patience_cnt >= self.early_stop:
                    self._log(f"Early stopping triggered at epoch {epoch} (best epoch={best_epoch}, {self.main_metric}={best_val:.4f}).")
                    break

        if os.path.exists(self.ckpt_path):
            self.model.load_state_dict(torch.load(self.ckpt_path, map_location=self.device, weights_only=True))

        test_metrics, eval_time = self.evaluate("test", compute_full=self.eval_full)
        self._log(
            f"[TEST @ best_epoch={best_epoch}] "
            + " | ".join(f"{k}={v:.4f}" for k, v in test_metrics.items())
            + f" | eval_time={eval_time:.2f}s"
        )
        return {
            "best_epoch": best_epoch,
            "train_time_per_epoch": float(np.mean(epoch_times)) if epoch_times else 0.0,
            "eval_time": eval_time,
            "dev_metrics": best_dev_metrics,
            "test_metrics": test_metrics,
            "history": history,
        }
