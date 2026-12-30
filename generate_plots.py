"""Generate publication-quality matplotlib figures from ReChorus JSON experiment logs."""

import glob
import json
import os
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from matplotlib.patches import FancyBboxPatch

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 180

OUT_DIR = "report_assets"
os.makedirs(OUT_DIR, exist_ok=True)


def plot_architecture() -> None:
    """Draw architecture diagram combining ReChorus 4-layer pipeline and AdaDCRec innovations."""
    fig, ax = plt.subplots(figsize=(14, 6.2))
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 6.2)
    ax.axis("off")

    def box(x, y, w, h, text, fc="#eff6ff", ec="#2563eb", fs=9, bold=False):
        p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.08,rounding_size=0.12", facecolor=fc, edgecolor=ec, linewidth=1.6)
        ax.add_patch(p)
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, fontweight=("bold" if bold else "normal"), color="#111827")

    def arrow(x1, y1, x2, y2, color="#374151"):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="->", color=color, lw=1.6))

    ax.text(7.0, 5.9, "基于 ReChorus 轻量级框架的 DCRec 与 AdaDCRec 系统架构", ha="center", va="center", fontsize=13, fontweight="bold", color="#0f172a")

    # Left: ReChorus Pipeline
    box(0.3, 4.3, 3.0, 1.0, "1. Preprocessing 层\n留一法切分 + 序列前缀增强\n固定 pop100 负样本集", fc="#f0fdf4", ec="#16a34a", fs=9, bold=True)
    box(0.3, 2.7, 3.0, 1.1, "2. Reader 层\nBaseReader / SeqReader\nDCRecGraphReader (纯PyTorch\n构建共现图 + 余弦Top-K相似图)", fc="#ecfeff", ec="#0891b2", fs=8.5, bold=True)
    box(0.3, 0.5, 3.0, 1.6, "4. Runner & Utils 层\nfit / train / predict / evaluate\n采样(pop100) + 全量(Full-Rank)\nTail_HR / AvgPop / 多种子统计", fc="#fefce8", ec="#ca8a04", fs=8.5, bold=True)

    arrow(1.8, 4.3, 1.8, 3.85)
    arrow(1.8, 2.7, 1.8, 2.15)

    # Right: Model Layer (AdaDCRec)
    outer = FancyBboxPatch((3.9, 0.4), 9.8, 5.0, boxstyle="round,pad=0.1,rounding_size=0.15", facecolor="#fafafa", edgecolor="#64748b", linewidth=1.4, linestyle="--")
    ax.add_patch(outer)
    ax.text(8.8, 5.2, "3. Model 层: AdaDCRec (继承 ReChorus SequentialModel + inner Dataset)", ha="center", va="center", fontsize=10, fontweight="bold", color="#334155")

    box(4.2, 3.8, 2.7, 1.0, "序列编码器分支\nTransformer Encoder\n输出序列表示 h_seq", fc="#eff6ff", ec="#2563eb", fs=8.8)
    box(4.2, 2.3, 2.7, 1.1, "共现转移图分支 (Adj)\nSparseGCN (2层残差)\n+ [创新2] MSGP 序列池化", fc="#fff7ed", ec="#ea580c", fs=8.5)
    box(4.2, 0.7, 2.7, 1.1, "语义相似图分支 (Sim)\nSparseGCN (Top-k 相似)\n+ [创新2] MSGP 序列池化", fc="#fff7ed", ec="#ea580c", fs=8.5)

    box(7.5, 2.9, 2.8, 1.7, "[创新3] 稳健自适应解耦\n批量去边子图一致性评分\nZ-score + Sigmoid 门控\nw_main + w_pers = 2μ\n归一化分布 KL 正则", fc="#fdf2f8", ec="#db2777", fs=8.3)
    box(7.5, 0.7, 2.8, 1.7, "[创新1] FNM-DCL 对比学习\n同锚点/同目标假阴性掩码\n逆流行度校准负样本权重\n对称 InfoNCE (Seq / Adj / Sim)", fc="#fef2f2", ec="#dc2626", fs=8.3)

    box(10.8, 2.0, 2.6, 2.1, "多视角注意力融合\n&\n[创新4] 去偏余弦预测头\n图增强原型 E* + L2归一化\n温度缩放 CrossEntropy", fc="#f5f3ff", ec="#7c3aed", fs=8.5, bold=True)

    arrow(3.35, 3.25, 4.15, 4.3)
    arrow(3.35, 3.25, 4.15, 2.85)
    arrow(3.35, 3.25, 4.15, 1.25)

    arrow(6.95, 4.3, 7.45, 3.7)
    arrow(6.95, 2.85, 7.45, 3.4)
    arrow(6.95, 2.65, 7.45, 1.7)
    arrow(6.95, 1.25, 7.45, 1.4)

    arrow(8.9, 2.85, 8.9, 2.45)
    # Route seq_output -> fusion head cleanly above [创新3], and prediction -> Runner cleanly along bottom
    ax.plot([6.95, 12.1, 12.1], [4.75, 4.75, 4.15], color="#374151", lw=1.6)
    arrow(12.1, 4.25, 12.1, 4.12)
    arrow(10.35, 1.55, 10.75, 2.55)
    arrow(10.35, 3.6, 10.75, 3.1)
    ax.plot([12.1, 12.1, 1.8, 1.8], [1.95, 0.16, 0.16, 0.45], color="#374151", lw=1.6)
    arrow(1.8, 0.35, 1.8, 0.48)

    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "fig0_architecture.png"), bbox_inches="tight")
    plt.close()


def load_results(results_dir: str = "rechorus_results") -> List[Dict]:
    items = []
    for p in sorted(glob.glob(os.path.join(results_dir, "*.json"))):
        with open(p, "r", encoding="utf-8") as f:
            items.append(json.load(f))
    return items


def find_rec(results: List[Dict], dataset: str, model: str, seed: int = 2020, tag: str = "") -> Dict:
    for r in results:
        if r["dataset"] == dataset and r["model"] == model and r["seed"] == seed and r.get("exp_tag", "") == tag:
            return r
    return {}


def plot_main_benchmark(results: List[Dict]) -> None:
    datasets = ["reddit", "beauty", "sports"]
    ds_titles = {"reddit": "Reddit (稠密社区序列)", "beauty": "Amazon-Beauty (稀疏电商)", "sports": "Amazon-Sports (大型稀疏电商)"}
    models = ["POP", "BPRMF", "GRU4Rec", "NARM", "Caser", "SASRec", "DCRec", "AdaDCRec"]
    colors = ["#95a5a6", "#7f8c8d", "#5dade2", "#3498db", "#2e86c1", "#f39c12", "#e67e22", "#c0392b"]

    fig, axes = plt.subplots(2, 3, figsize=(15.5, 8.8))
    for col, ds in enumerate(datasets):
        hr10 = [find_rec(results, ds, m)["test_metrics"].get("HR@10", 0) for m in models]
        ndcg10 = [find_rec(results, ds, m)["test_metrics"].get("NDCG@10", 0) for m in models]
        full_hr10 = [find_rec(results, ds, m)["test_metrics"].get("Full_HR@10", 0) for m in models]
        full_ndcg10 = [find_rec(results, ds, m)["test_metrics"].get("Full_NDCG@10", 0) for m in models]

        x = np.arange(len(models))
        w = 0.38

        ax = axes[0, col]
        b1 = ax.bar(x - w / 2, hr10, width=w, color="#3b82f6", label="HR@10 (pop100)")
        b2 = ax.bar(x + w / 2, ndcg10, width=w, color="#ef4444", label="NDCG@10 (pop100)")
        ax.set_title(f"{ds_titles[ds]} - 采样排序", fontsize=11, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(models, rotation=30, ha="right", fontsize=9)
        ax.set_ylim(0, max(hr10) * 1.14)
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        if col == 0:
            ax.set_ylabel("Score")
            ax.legend(fontsize=8, loc="upper left")
        for bar in [b1[-1], b2[-1], b1[-2], b2[-2]]:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + max(hr10) * 0.015, f"{h:.3f}", ha="center", va="bottom", fontsize=7.5)

        ax2 = axes[1, col]
        b3 = ax2.bar(x - w / 2, full_hr10, width=w, color="#10b981", label="Full HR@10")
        b4 = ax2.bar(x + w / 2, full_ndcg10, width=w, color="#8b5cf6", label="Full NDCG@10")
        ax2.set_title(f"{ds_titles[ds]} - 全量排序 (ReChorus Full-Rank)", fontsize=11, fontweight="bold")
        ax2.set_xticks(x)
        ax2.set_xticklabels(models, rotation=30, ha="right", fontsize=9)
        ax2.set_ylim(0, max(full_hr10) * 1.15)
        ax2.grid(axis="y", linestyle="--", alpha=0.4)
        if col == 0:
            ax2.set_ylabel("Score")
            ax2.legend(fontsize=8, loc="upper left")
        for bar in [b3[-1], b4[-1], b3[-2], b4[-2]]:
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, h + max(full_hr10) * 0.015, f"{h:.3f}", ha="center", va="bottom", fontsize=7.5)

    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "fig1_main_benchmark.png"), bbox_inches="tight")
    plt.close()


def plot_convergence(results: List[Dict]) -> None:
    datasets = ["reddit", "beauty", "sports"]
    ds_titles = {"reddit": "Reddit", "beauty": "Amazon-Beauty", "sports": "Amazon-Sports"}
    models = [("SASRec", "#2563eb", "--"), ("DCRec", "#f59e0b", "-."), ("AdaDCRec", "#dc2626", "-")]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.3))
    for i, ds in enumerate(datasets):
        ax = axes[i]
        for m, c, ls in models:
            rec = find_rec(results, ds, m)
            hist = rec.get("history", [])
            if hist:
                ep = [h["epoch"] for h in hist]
                val = [h["NDCG@10"] for h in hist]
                ax.plot(ep, val, label=f"{m} (best={max(val):.4f})", color=c, linestyle=ls, linewidth=2.1, marker="o", markersize=3)
        ax.set_title(f"{ds_titles[ds]} 验证集收敛曲线 (dev NDCG@10)", fontsize=11, fontweight="bold")
        ax.set_xlabel("Epoch")
        if i == 0:
            ax.set_ylabel("dev NDCG@10")
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.legend(fontsize=8.5)

    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "fig2_convergence_curves.png"), bbox_inches="tight")
    plt.close()


def plot_ablation(results: List[Dict]) -> None:
    variants = [
        ("DCRec (Baseline)", "DCRec", ""),
        ("w/o MSGP", "AdaDCRec", "no_msgp"),
        ("w/o DebiasedHead", "AdaDCRec", "no_head"),
        ("w/o StableGate", "AdaDCRec", "no_gate"),
        ("w/o FNM-DCL", "AdaDCRec", "no_fnm"),
        ("AdaDCRec (Full)", "AdaDCRec", ""),
    ]
    labels = [v[0] for v in variants]
    hr10, ndcg10, tail_hr10, full_hr10 = [], [], [], []
    for _, m, tag in variants:
        tm = find_rec(results, "reddit", m, tag=tag).get("test_metrics", {})
        hr10.append(tm.get("HR@10", 0))
        ndcg10.append(tm.get("NDCG@10", 0))
        tail_hr10.append(tm.get("Tail_HR@10", 0))
        full_hr10.append(tm.get("Full_HR@10", 0))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 4.8))
    x = np.arange(len(labels))
    w = 0.36
    b1 = ax1.bar(x - w / 2, hr10, width=w, color="#3b82f6", label="HR@10 (pop100)")
    b2 = ax1.bar(x + w / 2, ndcg10, width=w, color="#ef4444", label="NDCG@10 (pop100)")
    ax1.set_title("Reddit 消融实验: 总体排序性能", fontsize=11, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=22, ha="right", fontsize=9)
    ax1.set_ylim(0.35, 0.645)
    ax1.grid(axis="y", linestyle="--", alpha=0.4)
    ax1.legend(fontsize=8.5, loc="upper left", ncol=2)
    for b in list(b1) + list(b2):
        ax1.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.004, f"{b.get_height():.3f}", ha="center", va="bottom", fontsize=7.5)

    b3 = ax2.bar(x - w / 2, tail_hr10, width=w, color="#10b981", label="Tail HR@10 (pop100)")
    b4 = ax2.bar(x + w / 2, full_hr10, width=w, color="#8b5cf6", label="Full HR@10")
    ax2.set_title("Reddit 消融实验: 长尾与全量推荐性能", fontsize=11, fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, rotation=22, ha="right", fontsize=9)
    ax2.set_ylim(0.0, 0.53)
    ax2.grid(axis="y", linestyle="--", alpha=0.4)
    ax2.legend(fontsize=8.5, loc="upper left", ncol=2)
    for b in list(b3) + list(b4):
        ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.006, f"{b.get_height():.3f}", ha="center", va="bottom", fontsize=7.5)

    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "fig3_ablation_reddit.png"), bbox_inches="tight")
    plt.close()


def plot_debiasing(results: List[Dict]) -> None:
    datasets = ["reddit", "beauty", "sports"]
    ds_titles = {"reddit": "Reddit", "beauty": "Amazon-Beauty", "sports": "Amazon-Sports"}
    models = ["POP", "GRU4Rec", "SASRec", "DCRec", "AdaDCRec"]
    colors = ["#95a5a6", "#3b82f6", "#f59e0b", "#ea580c", "#dc2626"]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    for i, ds in enumerate(datasets):
        ax = axes[i]
        tail_vals = [find_rec(results, ds, m)["test_metrics"].get("Tail_HR@10", 0) for m in models]
        avg_pop = [find_rec(results, ds, m)["test_metrics"].get("AvgPop@10", 0) for m in models]

        ax_twin = ax.twinx()
        x = np.arange(len(models))
        bars = ax.bar(x - 0.18, tail_vals, width=0.35, color="#10b981", alpha=0.88, label="Tail HR@10 (越高越好)")
        bars2 = ax_twin.bar(x + 0.18, avg_pop, width=0.35, color="#6366f1", alpha=0.75, label="AvgPop@10 (越低越去偏)")
        ax.set_title(f"{ds_titles[ds]}: 长尾命中率 vs 推荐流行度", fontsize=10.5, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(models, rotation=20, ha="right", fontsize=9)
        ax.set_ylim(0, max(tail_vals) * 1.15)
        ax_twin.set_ylim(0, max(avg_pop) * 1.15)
        ax.set_ylabel("Tail HR@10 (越高越好)", color="#059669", fontsize=9)
        ax_twin.set_ylabel("AvgPop@10 (越低越去偏)", color="#4f46e5", fontsize=9)
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + max(tail_vals) * 0.015, f"{b.get_height():.3f}", ha="center", va="bottom", fontsize=7.5, color="#065f46")
        if i == 0:
            h1, l1 = ax.get_legend_handles_labels()
            h2, l2 = ax_twin.get_legend_handles_labels()
            ax.legend(h1 + h2, l1 + l2, loc="upper center", fontsize=7.5, frameon=True)

    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "fig4_debiasing_analysis.png"), bbox_inches="tight")
    plt.close()


def plot_sensitivity(results: List[Dict]) -> None:
    taus = [0.5, 0.8, 1.0, 1.5]
    tau_tags = {0.5: "tau_0.5", 0.8: "tau_0.8", 1.0: "", 1.5: "tau_1.5"}
    gammas = [0.0, 0.1, 0.2, 0.4]
    gamma_tags = {0.0: "gamma_0.0", 0.1: "gamma_0.1", 0.2: "", 0.4: "gamma_0.4"}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.3))

    t_hr, t_ndcg, t_tail = [], [], []
    valid_taus = []
    for t in taus:
        rec = find_rec(results, "beauty", "AdaDCRec", tag=tau_tags[t])
        if rec:
            valid_taus.append(t)
            t_hr.append(rec["test_metrics"]["HR@10"])
            t_ndcg.append(rec["test_metrics"]["NDCG@10"])
            t_tail.append(rec["test_metrics"]["Tail_HR@10"])
    if valid_taus:
        ax1.plot(valid_taus, t_hr, "o-", label="HR@10", color="#2563eb", linewidth=2)
        ax1.plot(valid_taus, t_ndcg, "s-", label="NDCG@10", color="#dc2626", linewidth=2)
        ax1.plot(valid_taus, t_tail, "^--", label="Tail HR@10", color="#10b981", linewidth=2)
        for xv, y1, y2, y3 in zip(valid_taus, t_hr, t_ndcg, t_tail):
            ax1.text(xv, y1 + 0.005, f"{y1:.4f}", ha="center", fontsize=7.5, color="#1d4ed8")
            ax1.text(xv, y2 + 0.005, f"{y2:.4f}", ha="center", fontsize=7.5, color="#b91c1c")
            ax1.text(xv, y3 + 0.005, f"{y3:.4f}", ha="center", fontsize=7.5, color="#047857")
        ax1.set_ylim(0.145, 0.328)
        ax1.set_title("对比温度 τ 敏感性分析 (Amazon-Beauty)", fontsize=11, fontweight="bold")
        ax1.set_xlabel("Temperature τ")
        ax1.set_ylabel("Score")
        ax1.grid(True, linestyle="--", alpha=0.4)
        ax1.legend()

    g_hr, g_ndcg, g_tail = [], [], []
    valid_gammas = []
    for g in gammas:
        rec = find_rec(results, "beauty", "AdaDCRec", tag=gamma_tags[g])
        if rec:
            valid_gammas.append(g)
            g_hr.append(rec["test_metrics"]["HR@10"])
            g_ndcg.append(rec["test_metrics"]["NDCG@10"])
            g_tail.append(rec["test_metrics"]["Tail_HR@10"])
    if valid_gammas:
        ax2.plot(valid_gammas, g_hr, "o-", label="HR@10", color="#2563eb", linewidth=2)
        ax2.plot(valid_gammas, g_ndcg, "s-", label="NDCG@10", color="#dc2626", linewidth=2)
        ax2.plot(valid_gammas, g_tail, "^--", label="Tail HR@10", color="#10b981", linewidth=2)
        for xv, y1, y2, y3 in zip(valid_gammas, g_hr, g_ndcg, g_tail):
            ax2.text(xv, y1 + 0.005, f"{y1:.4f}", ha="center", fontsize=7.5, color="#1d4ed8")
            ax2.text(xv, y2 + 0.005, f"{y2:.4f}", ha="center", fontsize=7.5, color="#b91c1c")
            ax2.text(xv, y3 + 0.005, f"{y3:.4f}", ha="center", fontsize=7.5, color="#047857")
        ax2.set_ylim(0.145, 0.328)
        ax2.set_title("流行度校准指数 γ 敏感性分析 (Amazon-Beauty)", fontsize=11, fontweight="bold")
        ax2.set_xlabel("Popularity Calibration γ")
        ax2.set_ylabel("Score")
        ax2.grid(True, linestyle="--", alpha=0.4)
        ax2.legend()

    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "fig5_hyperparam_sensitivity.png"), bbox_inches="tight")
    plt.close()


if __name__ == "__main__":
    res = load_results()
    plot_architecture()
    plot_main_benchmark(res)
    plot_convergence(res)
    plot_ablation(res)
    plot_debiasing(res)
    plot_sensitivity(res)
    print("Generated all figures in", OUT_DIR)
