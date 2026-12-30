# ReChorus-DCRec & AdaDCRec: Debiased Contrastive Learning for Sequential Recommendation

> **Core Paper**: *Debiased Contrastive Learning for Sequential Recommendation* (WWW 2023, DCRec)  
> **Framework**: Lightweight 4-layer benchmark built following the design paradigm of *ReChorus* (Journal of Software, 2022)  
> **Repository**: [https://github.com/fuli633/DCRec](https://github.com/fuli633/DCRec)

---

## 1. 项目简介

本项目针对序列推荐中的**数据稀疏性**与**流行度偏差 / 从众效应混淆**问题，遵循 **ReChorus** 轻量级实验框架（`Preprocessing → Reader → Model → Runner & Utils`）的设计范式，构建了**零 DGL 图库依赖、纯 PyTorch GPU 稀疏张量加速**的统一实验平台 `rechorus_dcrec/`：

1. **统一公平基准复现**：在一致的留一法切分、前缀序列增强、固定流行度负采样（`pop100`）与**全量排序（Full-Ranking）**双评测协议下，统一复现 **DCRec** 及 6 个对比基线（`POP`、`BPRMF`、`GRU4Rec`、`NARM`、`Caser`、`SASRec`），在 **Reddit**、**Amazon-Beauty**、**Amazon-Sports** 三大公开数据集上完成系统评测。
2. **改进模型 AdaDCRec**：针对原版 DCRec 的 4 项结构性局限，提出 **AdaDCRec（Adaptive False-Negative-Debiased & Multi-Scale Graph DCRec）**：
   - **FNM-DCL（假阴性掩码与流行度校准对称对比学习）**：屏蔽同批次共享末位锚点或下一跳目标的假阴性样本，并引入温和逆流行度负样本校准权重与对称 InfoNCE。
   - **MSGP（多尺度序列感知图池化）**：突破原版仅取末位单物品图嵌入的局限，基于序列主表征与近因位置偏置对完整历史序列图嵌入执行注意力池化与残差融合。
   - **StableGate（稳健有界解耦门控与合法分布 KL 正则）**：通过批内 Z-score + Sigmoid 互补映射解决原版个性化分支权重坍缩问题，并修正 KL 散度目标归一化。
   - **DebiasedHead（图增强物品原型与余弦温度去偏预测头）**：融合 ID 与双图高阶语义构建物品原型，并通过 $L_2$ 归一化与可学习温度消除物品向量模长带来的流行度偏置。
3. **多维度实验验证**：提供主实验双协议对比、长尾推荐与去偏评估（`Tail_HR@10` / `AvgPop@10`）、逐项消融实验、3 随机种子稳定性检验及超参数敏感性分析脚本与原始 JSON 日志。

<p align="center">
  <img src="report_assets/fig0_architecture.png" alt="ReChorus-DCRec & AdaDCRec Architecture" width="92%"/>
</p>

---

## 2. 项目目录结构

```text
DCRec/
├── rechorus_dcrec/                 # ReChorus 范式轻量级推荐框架（纯 PyTorch，零 DGL 依赖）
│   ├── preprocessing.py            # Preprocessing 层：留一法切分、前缀增强、固定 pop100 负例与长尾统计
│   ├── reader.py                   # Reader 层：BaseReader / SeqReader / DCRecGraphReader（稀疏共现图 & Top-k 相似图）
│   ├── runner.py                   # Runner 层：统一训练、早停、pop100 与 Full-Ranking 双协议评测、长尾/流行度指标
│   ├── utils.py                    # Utils 层：随机种子固定、日志记录、JSON 结果保存
│   └── models/
│       ├── base_model.py           # BaseModel / GeneralModel / SequentialModel 与内嵌 Dataset / check_list
│       ├── general.py              # 常规推荐基线：POP, BPRMF
│       ├── sequential.py           # 序列推荐基线：GRU4Rec, NARM, Caser, SASRec
│       ├── dcrec.py                # DCRec (WWW 2023) 纯 PyTorch 稀疏向量化复现
│       └── adadcrec.py             # 改进模型：AdaDCRec（支持 4 大模块独立消融开关）
├── run_rechorus.py                 # 统一实验入口 CLI（支持全部 8 个模型、3 个数据集与消融/超参配置）
├── analyze_results.py              # 实验日志聚合与 CSV 汇总表生成脚本
├── generate_plots.py               # 实验分析图表生成脚本（fig0 ~ fig5）
├── dataset/                        # 原始交互数据（reddit / beauty / sports / ml-20m）
├── rechorus_results/               # 全部主实验、消融、多种子与超参实验的 JSON 原始日志
├── report_assets/                  # 实验汇总表（summary_metrics.csv）与 6 张分析图表
├── requirements.txt                # Python 依赖清单
└── recbole/                        # 原版 DCRec 参考实现（保留供对照）
```

---

## 3. 运行环境与安装

推荐环境：Python 3.10+、PyTorch 2.0+（已在 NVIDIA GeForce RTX 4060 Laptop GPU 8GB + Python 3.10.20 + PyTorch 2.6.0+cu124 下验证通过，**无需安装 DGL**）。

```bash
# 安装核心运行依赖（请先根据本机 CUDA 版本安装对应 PyTorch）
pip install -r requirements.txt
```

---

## 4. 快速复现指南

### 4.1 运行主实验（采样 + 全量双协议）

首次运行时会自动调用 `rechorus_dcrec/preprocessing.py` 对 `dataset/` 下的原始数据完成统一预处理并缓存至 `rechorus_data/`，随后自动训练并在测试集上输出 `pop100` 与 `Full-Ranking` 双协议指标。

```bash
# 在 Reddit / Amazon-Beauty / Amazon-Sports 上运行 AdaDCRec 与原版 DCRec
python run_rechorus.py --dataset reddit --model AdaDCRec --early_stop 6 --eval_full
python run_rechorus.py --dataset reddit --model DCRec --early_stop 6 --eval_full

python run_rechorus.py --dataset beauty --model AdaDCRec --early_stop 5 --eval_full
python run_rechorus.py --dataset sports --model AdaDCRec --early_stop 5 --eval_full

# 运行框架内置的其他 6 个对比基线（POP / BPRMF / GRU4Rec / NARM / Caser / SASRec）
python run_rechorus.py --dataset beauty --model SASRec --early_stop 5 --eval_full
python run_rechorus.py --dataset beauty --model GRU4Rec --early_stop 5 --eval_full
python run_rechorus.py --dataset beauty --model NARM --early_stop 5 --eval_full
python run_rechorus.py --dataset beauty --model Caser --early_stop 5 --eval_full
python run_rechorus.py --dataset beauty --model BPRMF --early_stop 5 --eval_full
python run_rechorus.py --dataset beauty --model POP --eval_full
```

### 4.2 运行消融实验（Reddit）

```bash
python run_rechorus.py --dataset reddit --model AdaDCRec --use_msgp 0 --exp_tag no_msgp --early_stop 6 --eval_full
python run_rechorus.py --dataset reddit --model AdaDCRec --use_debiased_head 0 --exp_tag no_head --early_stop 6 --eval_full
python run_rechorus.py --dataset reddit --model AdaDCRec --use_stable_gate 0 --exp_tag no_gate --early_stop 6 --eval_full
python run_rechorus.py --dataset reddit --model AdaDCRec --use_fnm 0 --exp_tag no_fnm --early_stop 6 --eval_full
```

### 4.3 多种子稳定性检验与超参数敏感性实验（Amazon-Beauty）

```bash
# 多种子复现
for seed in 2020 2021 2022; do
  python run_rechorus.py --dataset beauty --model AdaDCRec --seed $seed --early_stop 5 --eval_full
done

# 对比温度 τ 与流行度校准指数 γ 敏感性
python run_rechorus.py --dataset beauty --model AdaDCRec --cl_temp 0.5 --exp_tag tau_0.5 --early_stop 5
python run_rechorus.py --dataset beauty --model AdaDCRec --pop_gamma 0.1 --exp_tag gamma_0.1 --early_stop 5
```

### 4.4 结果聚合与图表生成

```bash
python analyze_results.py   # 汇总 rechorus_results/*.json -> report_assets/summary_metrics.csv
python generate_plots.py    # 生成 report_assets/fig0_*.png ~ fig5_*.png
```

---

## 5. 核心实验结果汇总

下表给出 `seed=2020` 下三大数据集的主实验对比结果（完整指标见 [`report_assets/summary_metrics.csv`](report_assets/summary_metrics.csv)）：

| 数据集 | 模型 | HR@10 (pop100) | NDCG@10 (pop100) | Tail HR@10 (↑) | Full HR@10 | Full NDCG@10 | AvgPop@10 (↓) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Reddit** | SASRec | 0.5106 | 0.3759 | 0.1209 | 0.3837 | 0.2671 | 2723.54 |
| **Reddit** | DCRec | 0.5359 | 0.3953 | 0.1423 | 0.4005 | **0.2818** | 2617.51 |
| **Reddit** | **AdaDCRec (Ours)** | **0.5842 (+9.0%)** | **0.4406 (+11.5%)** | **0.1991 (+39.9%)** | **0.4172 (+4.2%)** | 0.2811 | **2479.33** |
| **Beauty** | SASRec | 0.2728 | 0.1846 | 0.1189 | 0.0673 | 0.0425 | 74.19 |
| **Beauty** | DCRec | 0.2859 | 0.1964 | 0.1383 | 0.0711 | 0.0438 | 64.86 |
| **Beauty** | **AdaDCRec (Ours)** | **0.3058 (+7.0%)** | **0.2068 (+5.3%)** | **0.1626 (+17.6%)** | **0.0762 (+7.2%)** | **0.0471 (+7.5%)** | **57.11** |
| **Sports** | SASRec | 0.2549 | 0.1519 | 0.0752 | 0.0391 | 0.0233 | 132.46 |
| **Sports** | DCRec | 0.2751 | 0.1661 | 0.1042 | 0.0380 | 0.0222 | 100.18 |
| **Sports** | **AdaDCRec (Ours)** | **0.2970 (+8.0%)** | **0.1759 (+5.9%)** | **0.1249 (+19.9%)** | **0.0394 (+3.7%)** | **0.0234 (+5.4%)** | **91.01** |

---

## 6. 参考文献

[1] Yang Y, Huang C, Xia L, et al. Debiased Contrastive Learning for Sequential Recommendation[C]//Proceedings of the ACM Web Conference 2023 (WWW '23). 2023: 1063–1073.  
[2] 王晨阳, 任一, 马为之, 张敏, 刘奕群, 马少平. ReChorus：综合高效易扩展的轻量级推荐算法框架[J]. 软件学报, 2022, 33(4): 1430–1438.  
[3] Kang W C, McAuley J. Self-Attentive Sequential Recommendation[C]//2018 IEEE International Conference on Data Mining (ICDM). IEEE, 2018: 197–206.  
[4] Qiu R, Huang Z, Yin H, et al. Contrastive Learning for Representation Degeneration Problem in Sequential Recommendation[C]//Proceedings of the Fifteenth ACM International Conference on Web Search and Data Mining (WSDM '22). 2022: 813–823.
