# CLG-CBM: Language Guided Concept Bottleneck Models for Interpretable Continual Learning

## 论文详细中文讲解与改进方案

> 论文出处: CVPR 2025  
> 作者: Lu Yu, Haoyu Han, Zhe Tao, Hantao Yao, Changsheng Xu  
> 代码仓库: https://github.com/FisherCats/CLGCBM

---

## 目录

1. [论文核心思想](#1-论文核心思想)
2. [问题定义与背景](#2-问题定义与背景)
3. [整体框架概览](#3-整体框架概览)
4. [详细模块解析](#4-详细模块解析)
5. [训练流程详解（含数据维度）](#5-训练流程详解)
6. [推理流程详解（含数据维度）](#6-推理流程详解)
7. [损失函数](#7-损失函数)
8. [实验结果摘要](#8-实验结果摘要)
9. [代码与论文的对应关系](#9-代码与论文的对应关系)
10. [改进方案](#10-改进方案)

---

## 1. 论文核心思想

本文提出了一种**语言引导的概念瓶颈模型（CLG-CBM）**，用于解决持续学习中的两大挑战：

- **灾难性遗忘（Catastrophic Forgetting）**: 学习新任务时丢失旧知识
- **可解释性（Interpretability）**: 模型决策过程对人类透明可理解

核心创新在于：将**概念瓶颈模型（CBM）**与**CLIP预训练模型**结合，在持续学习框架下，通过人类可理解的概念作为中间表示进行分类，同时利用语义知识缓解遗忘。

---

## 2. 问题定义与背景

### 2.1 类增量学习（Class-Incremental Learning, CIL）

- 学习过程分为 n 个任务: T = {1, 2, ..., n}
- 第 t 个任务的数据: D_t = {(x_i, y_i)}, x_i 属于 X_t, y_i 属于 Y_t
- 不同任务的类别**不重叠**: Y_i 和 Y_j 的交集 = 空集 (i != j)
- 训练第 t 个任务时，只能访问 D_t，但需要预测所有已学类别 Y_{1:t}

### 2.2 概念瓶颈模型（CBM）

传统深度学习模型：`输入图像 -> 特征提取 -> 分类`（黑箱）

CBM模型：`输入图像 -> 特征提取 -> 概念瓶颈层(CBL) -> 概念分数 -> 分类`（可解释）

CBL中的每个神经元代表一个人类可理解的概念（如"红色的""有条纹的"），概念分数量化图像与预定义概念的匹配程度。

---

## 3. 整体框架概览

```
新任务到达
    │
    ▼
[ChatGPT 生成概念描述] ──────────────────────────────────┐
    │                                                     │
    ▼                                                     ▼
[CLIP Text Encoder]                              [CLIP Image Encoder]
编码概念文本 → 概念嵌入                           编码图像 → 图像特征
    │                                                     │
    ▼                                                     │
[概念选择模块(Learning-to-Search)]                        │
选择最具表达力的概念 → 形成任务特定瓶颈 C_t                 │
    │                                                     │
    ▼                                                     ▼
[概念瓶颈层 CBL]  ←──── 概念对齐(L_sim) ────→  [CLIP 概念激活矩阵]
图像特征 × CBL权重 = 概念分数矩阵 E                        │
    │                                                     │
    ▼                                                     │
[分类器 Classifier]                                       │
概念分数 → 类别预测 ŷ                                      │
    │                                                     │
    ▼                                                     │
[语义引导原型增强]  ←─────────────────────────────────────┘
为旧类生成伪特征，缓解灾难性遗忘
```

**关键设计**：
1. CLIP 的图像编码器和文本编码器**全程冻结**，不参与训练
2. 可训练部分：CBL（概念瓶颈层，即一个线性层）+ 分类器（稀疏线性层）
3. 每个任务学习新的概念瓶颈，累积保存所有已学瓶颈

---

## 4. 详细模块解析

### 4.1 概念生成与选择

**步骤1: 概念生成**

使用 ChatGPT 为每个类别生成人类可理解的视觉概念描述。例如：
- "clownfish": ["has bright orange and white stripes", "has a small rounded body", ...]
- "bear": ["has thick fur", "has a large body", ...]

这些概念存储在 `data/<dataset>/concepts.json` 中。

**对应代码**: `data_manager.py:268-330` 的 `get_attributes()` 方法

**步骤2: 概念选择（Learning-to-Search）**

从候选概念池中选择最具信息量和表达力的概念子集：

1. 用 CLIP Text Encoder 编码所有概念 → 概念嵌入矩阵
2. 训练一个轻量级 Gateway 网络（Linear + BN + Linear）来学习概念的重要性
3. 使用 Mahalanobis 距离正则化，确保选出的概念在语义空间中具有代表性
4. 选择与学习到的权重中心最近的概念

**对应代码**: `clgcbm.py:101-167` 的 `cluster()` 方法

**数据维度（以 CIFAR-100, B-10 Inc-10, ViT-B/16 为例）**：

| 数据 | 维度 | 说明 |
|------|------|------|
| 所有候选概念嵌入 | `[N_cpt, 512]` | N_cpt 为该任务所有类别概念总数 |
| 选定概念嵌入 | `[pool, 512]` | pool = task_size × 10，即 100 |
| Gateway 输入 | `[batch, 512]` | 图像 CLIP 特征 |
| Gateway 输出 | `[batch, task_size]` | task_size = 10 |

### 4.2 概念瓶颈层（Concept Bottleneck Layer, CBL）

CBL 本质上是一个**线性层**，将图像特征投影到概念空间：

```
E = f_I(X_t) · W_C^T,  E 属于 R^{N_t × |C_{1:t}|}
```

- `f_I(X_t)`: CLIP 图像编码器输出的图像特征
- `W_C`: CBL 的权重矩阵（可训练）
- `E`: 概念分数矩阵，每行是一张图像在所有概念上的激活分数

**对应代码**: `inc_net.py:273-297` 的 `PrototypicalNet` 类中 `update_explainer()` 和 `forward_explainer()`

**CBL 扩展机制**：随着新任务到来，CBL 会扩展以容纳新概念：

```
Task 0: explainer = Linear(512, 100)      # 100 个概念
Task 1: explainer = Linear(512, 200)      # 扩展到 200 个概念
Task 2: explainer = Linear(512, 300)      # 扩展到 300 个概念
...
```

旧权重会被复制保留，新权重随机初始化。

### 4.3 分类器（Sparse Linear Classifier）

分类器由多个独立线性头（`unity`）组成，每个任务一个头：

```python
# Task 0: unity[0] = Linear(100, 10)     # 100概念 → 10类
# Task 1: unity[0] = Linear(200, 10)     # 扩展输入维度
#          unity[1] = Linear(200, 10)     # 新任务头
```

**前向传播**：
```python
logits = concat([unity[0](csv), unity[1](csv), ...])
```

其中 `csv` 是 CBL 输出的概念分数向量。

**对应代码**: `inc_net.py:299-314` 的 `forward_explainer()` 方法

### 4.4 概念对齐（Concept Alignment）

将 CBL 学习到的概念分数与 CLIP 原始概念激活分数对齐：

**CLIP 概念激活矩阵**：
```
E_clip = f_I(X) · f_T(C)^T
```
即图像特征与概念文本特征的点积。

**CBL 概念分数矩阵**：
```
E = f_I(X) · W_C^T
```
即图像特征经过 CBL 线性层的投影。

**对齐损失**（Similarity Loss）：
```
L_sim = -1/|C_{1:t}| * sum_i cos(E_hat^i, E_hat_clip^i)
```
其中 `E_hat = E^3` 和 `E_hat_clip = E_clip^3`（三次方锐化分布）。

**对应代码**: `clgcbm.py:306-319` 的 `_similarity_loss()` 方法

**数据维度**：

| 数据 | 维度 | 说明 |
|------|------|------|
| 图像特征 `f_I(X)` | `[batch, 512]` | L2 归一化后的 CLIP 图像特征 |
| 概念瓶颈 bottleneck | `[|C_{1:t}|, 512]` | 所有已学概念的文本嵌入（累积） |
| E_clip = 图像特征 × bottleneck^T | `[batch, |C_{1:t}|]` | CLIP 概念激活矩阵 |
| E (CBL 输出, csv) | `[batch, |C_{1:t}|]` | CBL 学习到的概念分数 |
| E^3 (锐化后) | `[batch, |C_{1:t}|]` | 三次方锐化 |

### 4.5 语义引导原型增强（Semantic-guided Prototype Augmentation）

**核心假设**：语义上相似的类别具有相似的嵌入分布。

**步骤**：

1. **构建原型**：对当前任务每个类的所有图像特征取均值和协方差
   ```
   p_i = mean(f_I(X_i)),   Sigma_i = cov(f_I(X_i))
   ```

2. **寻找语义最相似类**：对旧类 j，在新类中找到语义最相似的类 h
   ```
   h = argmax_{i in Y_t} cos(f_T(y^j), p_i)
   ```
   其中 `y^j` 是旧类名的文本嵌入，`p_i` 是新类的原型。

3. **生成伪特征**：
   ```
   V_tilde_j = p_j + V_h - p_h
   ```
   即：旧类原型 + 新类实际特征 - 新类原型 = 旧类伪特征

**对应代码**:
- 原型构建: `clgcbm.py:63-77` 的 `building_protos()`
- 语义关系计算: `clgcbm.py:50-61` 的 `_compute_relations()`
- 伪特征构建: `clgcbm.py:364-385` 的 `_build_feature_set()`

**数据维度**：

| 数据 | 维度 | 说明 |
|------|------|------|
| 类原型 p_i | `[512]` | 单类图像特征均值 |
| 类协方差 Sigma_i | `[512, 512]` | 单类图像特征协方差矩阵 |
| 类名文本嵌入 f_T(y^j) | `[512]` | CLIP 文本编码器输出 |
| 伪特征 V_tilde_j | `[N_h, 512]` | N_h 为新类 h 的样本数 |

---

## 5. 训练流程详解

### 5.1 整体训练循环

```
for task in range(nb_tasks):
    1. 准备当前任务数据集
    2. 概念选择阶段（Stage 0）
    3. 构建原型
    4. 语义引导原型增强，构建伪特征
    5. CBL + 分类器训练阶段（Stage 1）
    6. 评估
```

**对应代码**: `clgcbm.py:173-214` 的 `incremental_train()` 方法

### 5.2 Stage 0: 概念选择

**输入**：
| 数据 | 维度 | 说明 |
|------|------|------|
| 训练图像 | `[N_train, 3, 224, 224]` | RGB 图像，CLIP 预处理 |
| 概念文本 | 字符串列表 | ChatGPT 生成的概念描述 |

**中间数据**：
| 数据 | 维度 | 说明 |
|------|------|------|
| 图像 CLIP 特征 | `[N_train, 512]` | 冻结的 CLIP ViT-B/16 输出 |
| 概念 CLIP 嵌入 | `[N_all_cpt, 512]` | 所有候选概念的文本嵌入 |
| Gateway 权重 | `[pool, 512]` | pool = task_size × 10 |

**训练目标**：学习 Gateway 的权重，使得选出的概念最具判别性。

**训练配置**：
- 优化器: Adam, lr = 0.01
- Epochs: 31
- 正则化: Mahalanobis 距离约束

**输出**：
| 数据 | 维度 | 说明 |
|------|------|------|
| 选定概念嵌入 | `[pool, 512]` | 最终选出的概念特征向量 |
| 类名嵌入 | `[task_size, 512]` | 当前任务类名的 CLIP 文本嵌入 |

### 5.3 Stage 1: CBL + 分类器训练

**输入**：
| 数据 | 维度 | 说明 |
|------|------|------|
| 当前任务图像特征 | `[N_train, 512]` | CLIP 提取（L2 归一化） |
| 旧类伪特征 | `[N_pseudo, 512]` | 语义引导增强生成 |
| 标签 | `[N_train + N_pseudo]` | 类别标签 [0, total_classes) |

**可训练参数**：
| 模块 | 参数维度 | 说明 |
|------|----------|------|
| CBL (explainer) | `[|C_{1:t}|, 512]` | 概念瓶颈层线性权重 |
| unity[0] | `[task_0_size, |C_{1:t}|]` | 任务 0 分类头 |
| unity[1] | `[task_1_size, |C_{1:t}|]` | 任务 1 分类头 |
| ... | ... | ... |

**训练配置**：
- 优化器: Adam, lr = 0.001
- Epochs: 61 (首任务) / 61 (增量任务)
- 学习率调度: MultiStepLR, milestones=[30, 40, 50]

**每个 batch 的前向传播**：
```
1. 图像特征: x (可能包含高斯采样的旧类伪样本)
   维度: [batch + sg_num*2, 512]

2. L2 归一化: x = x / ||x||
   维度: [batch + sg_num*2, 512]

3. CBL 投影: csv = explainer(x)
   维度: [batch + sg_num*2, |C_{1:t}|]

4. 分类: logits = concat([unity[i](csv) for i in tasks])
   维度: [batch + sg_num*2, total_classes]

5. 损失计算:
   L = L_ce(logits, targets) + lambda * L_sim + sigma * L_sparse
```

**高斯采样旧类数据**（`_sample_gaussian`）：
- 每个 batch 从旧类原型中采样 `sg_num` 个伪样本
- 使用 Cholesky 分解从多维高斯分布采样:
  ```
  vec ~ N(0, I), vec = vec @ sqrt(Sigma)^T + mu
  ```

### 5.4 数据维度示例（CIFAR-100, B-10 Inc-10）

**任务 0**：
| 项目 | 值 |
|------|-----|
| 训练样本数 | 5000 (10类 × 500张/类) |
| 图像尺寸 | [3, 224, 224] |
| CLIP 特征维度 | 512 |
| 候选概念数 | ~150 (10类 × ~15概念/类) |
| 选定概念数 (pool) | 100 (10 × 10) |
| CBL 维度 | Linear(512, 100) |
| 分类器 | Linear(100, 10) |

**任务 1**：
| 项目 | 值 |
|------|-----|
| 新类训练样本数 | 5000 |
| 伪特征数 | ~5000 (10旧类的伪特征) |
| 累积概念数 | 200 |
| CBL 维度 | Linear(512, 200) |
| 分类器 unity[0] | Linear(200, 10) |
| 分类器 unity[1] | Linear(200, 10) |

**最终任务（Task 9）**：
| 项目 | 值 |
|------|-----|
| 累积概念数 | 1000 |
| CBL 维度 | Linear(512, 1000) |
| 分类器 | 10 个 Linear(1000, 10) |
| 总类别数 | 100 |

---

## 6. 推理流程详解

### 6.1 推理过程

```
输入图像 x: [1, 3, 224, 224]
        │
        ▼
[CLIP Image Encoder (冻结)]
图像特征: [1, 512]
        │
        ▼
[L2 归一化]
x = x / ||x||: [1, 512]
        │
        ▼
[CBL (explainer)]
概念分数 csv: [1, |C_{1:n}|]   # 例如 [1, 1000]
        │
        ├──→ [unity[0](csv)] → logits_0: [1, task_0_size]
        ├──→ [unity[1](csv)] → logits_1: [1, task_1_size]
        ├──→ ...
        └──→ [unity[n](csv)] → logits_n: [1, task_n_size]
                    │
                    ▼
            [concat all logits]
            final_logits: [1, total_classes]
                    │
                    ▼
            [argmax] → 预测类别
```

### 6.2 可解释性分析

对于每个预测，可以计算每个概念对分类结果的贡献：

```
Con_{i,k} = f_I(x) · (W_C^i)^T · W_l^{k,i}
```

- `W_C^i`: CBL 权重矩阵的第 i 行（对应概念 i）
- `W_l^{k,i}`: 分类器中类别 k 与概念 i 的连接权重
- 正值表示正相关，负值表示负相关
- 绝对值越大，该概念对分类结果的影响越大

**对应代码**: `utils/show_concept.py`（概念可视化工具）

---

## 7. 损失函数

### 7.1 总损失

```
L = L_ce(y_hat, y) + lambda * L_sim + sigma * L_sparse
```

- `lambda = 1`: 相似性损失权重
- `sigma = 0.001`: 稀疏性损失权重

### 7.2 交叉熵损失 L_ce

标准交叉熵，用于分类任务。

### 7.3 概念对齐损失 L_sim

```
L_sim = -1/|C_{1:t}| * sum cos(E^3_col_i, E_clip^3_col_i)
```

按列（每个概念维度）计算 cosine 相似度，三次方锐化后 L2 归一化。

**对应代码**: `clgcbm.py:306-319`

### 7.4 稀疏性损失 L_sparse（Elastic-Net）

```
L_sparse = phi * ||W_l||_1 + 0.5 * (1-phi) * ||W_l||_F^2
```

- `phi = 0.99`: 偏向 L1 正则化，促进权重稀疏
- 目的: 使分类器仅依赖少量关键概念，提升可解释性

**对应代码**: `clgcbm.py:321-327`

### 7.5 概念选择阶段的 Mahalanobis 正则化

```
L_mahal = |mahal(W_gate, mu, Sigma_inv) - mean_distance| / mean_distance^p
```

约束 Gateway 学到的权重不偏离概念嵌入的分布太远。

**对应代码**: `clgcbm.py:388-396`

---

## 8. 实验结果摘要

### 8.1 粗粒度数据集

| 数据集 | 设置 | A_bar | A_last |
|--------|------|-------|--------|
| CIFAR-100 | B-10 Inc-10 | 84.49 | 76.82 |
| CIFAR-100 | B-50 Inc-5 | 79.07 | 75.91 |
| Tiny-ImageNet | B-10 Inc-10 | 79.28 | 71.98 |
| ImageNet-subset | B-10 Inc-10 | **86.83** | **78.97** |

### 8.2 细粒度数据集

| 数据集 | 设置 | A_bar |
|--------|------|-------|
| CUB-200 | B-10 Inc-10 | **85.40** |
| Flower | B-10 Inc-10 | **95.58** |
| Stanford-cars | B-14 Inc-14 | **88.60** |
| Food-101 | B-10 Inc-10 | **92.25** |

### 8.3 概念数量的影响

| 每任务概念数 | CUB-200 | ImageNet-subset |
|-------------|---------|-----------------|
| 10 | 79.32 | 86.25 |
| 20 | 83.70 | 86.80 |
| 50 | 85.70 | 87.24 |
| 100 | **86.07** | **87.40** |

---

## 9. 代码与论文的对应关系

| 论文模块 | 代码位置 | 关键函数/类 |
|----------|----------|------------|
| CLIP 图像/文本编码器 | `inc_net.py:211-326` | `PrototypicalNet.extract_vector()` / `forward_text()` |
| 概念生成 | `data/*/concepts.json` | 预计算的 JSON 文件 |
| 概念选择 (Learning-to-Search) | `clgcbm.py:101-167` | `Player.cluster()` |
| Gateway 网络 | `inc_net.py:551-625` | `Gateway` 类 |
| 概念瓶颈层 (CBL) | `inc_net.py:273-297` | `PrototypicalNet.update_explainer()` |
| 概念对齐损失 L_sim | `clgcbm.py:306-319` | `Player._similarity_loss()` |
| 稀疏性损失 L_sparse | `clgcbm.py:321-327` | `Player._sparse_linear_loss()` |
| 分类器 (unity) | `inc_net.py:299-314` | `PrototypicalNet.forward_explainer()` |
| 原型构建 | `clgcbm.py:63-77` | `Player.building_protos()` |
| 语义关系计算 | `clgcbm.py:50-61` | `Player._compute_relations()` |
| 伪特征生成 | `clgcbm.py:364-385` | `Player._build_feature_set()` |
| 高斯采样 | `clgcbm.py:330-361` | `Player._sample_gaussian()` / `_sample()` |
| 增量训练主循环 | `clgcbm.py:173-214` | `Player.incremental_train()` |
| 数据管理 | `data_manager.py:10-60` | `DataManager` 类 |
| 数据集定义 | `data.py:10-365` | 各 `iData` 子类 |

---

## 10. 改进方案

### 方案一：动态概念质量过滤与自适应概念数量

**问题分析**：

论文自身在 Limitation 部分指出：LLM 生成的概念有时包含**非视觉描述**（如"常见于热带地区"），这些概念无法被 CLIP 视觉编码器有效捕获。当前实现中，每个任务统一选择 `pool = task_size × 10` 个概念，未考虑不同数据集/类别的差异。

代码中可以观察到（`clgcbm.py:192`）：
```python
self.pool = int(task_size * self.args["pool"])  # pool 固定为 10
```

**改进方案**：

1. **概念质量评估**：在概念选择前，计算每个概念嵌入与对应类别图像特征的平均相似度，过滤掉相似度低于阈值的概念（说明该概念不具有视觉可辨性）。

2. **自适应概念数量**：不同类别的概念数量应该不同。简单类别（如"球"）可能只需少量概念，而复杂类别（如"鸟类品种"）需要更多概念。可以基于类内特征方差或概念间互信息自动确定每个类的最优概念数量。

3. **概念去重**：跨任务累积时，新概念可能与旧概念高度重叠。引入概念相似度去重机制，当新概念与已有概念的 cosine 相似度超过阈值时合并，减少冗余并降低 CBL 维度增长速度。

**预期收益**：
- 减少噪声概念对模型的干扰
- 降低概念空间维度增长速度（当前每任务增加 100 个概念，10 个任务后达到 1000 维）
- 提高概念的判别力，间接提升分类精度

---

### 方案二：改进原型增强策略 — 引入多源语义映射与特征分布建模

**问题分析**：

当前的语义引导原型增强（公式 7）存在局限：

```python
# clgcbm.py:379
V_tilde_j = p_j + V_h - p_h  # 仅使用单个最相似新类进行偏移
```

1. **单一映射源**：每个旧类只找一个最相似的新类进行特征偏移，如果最相似类并不够相似（如跨大类别时），生成的伪特征质量很低。
2. **忽略分布信息**：仅使用均值偏移 `V_h - p_h`，未考虑新旧类的协方差差异。
3. **旧类原型固化**：随着任务推进，早期的原型 `p_j` 可能已经严重偏离真实分布（feature drift），仅靠单次偏移无法有效修正。

**改进方案**：

1. **多源加权映射**：不局限于最相似的单个新类，而是根据相似度对 Top-K 个新类进行加权融合：
   ```
   V_tilde_j = p_j + sum_{i in TopK} w_i * (V_i - p_i)
   ```
   其中 `w_i = softmax(cos(f_T(y^j), p_i))` 为归一化的相似度权重。

2. **协方差对齐**：同时对旧类协方差进行调整，使生成的伪特征分布更准确：
   ```
   Sigma_tilde_j = Sigma_j + sum_{i in TopK} w_i * (Sigma_i - Sigma_i_old)
   ```

3. **渐进式原型更新**：引入指数移动平均（EMA）机制，在每个任务结束后渐进更新旧类原型，而非仅在首次学习时固定。

**预期收益**：
- 更准确的旧类特征重建，缓解因 feature drift 导致的伪特征质量下降
- 特别是在长序列学习（多任务）场景下，早期类别的维持效果将显著改善
- 多源映射增加鲁棒性，减少单一错误映射的风险

---

### 方案三：引入任务感知的概念重要性动态调整

**问题分析**：

当前的分类器是多个独立线性头的简单拼接（`unity` 列表），每个任务头输入的是**完整的概念分数向量**，但实际上：

1. 旧任务的分类头在新概念维度上未经训练（仅做了零初始化扩展），可能引入噪声
2. 所有任务头共享相同的概念分数，缺乏对不同任务更相关概念的区分机制

从代码可以看到（`inc_net.py:288-293`）：
```python
# 旧任务头扩展时，新概念维度的权重初始化为 0
new_fc = self.generate_fc(total_cpt_num, fc.out_features, bias=bias)
new_fc.weight.data[:,:weight.shape[1]] = weight  # 旧权重复制
# 新维度默认为 0
```

**改进方案**：

1. **任务感知注意力机制**：在每个分类头前增加一个轻量级注意力模块，根据输入特征动态计算概念的重要性权重：
   ```
   alpha_t = softmax(W_att_t @ csv)  # 任务 t 的概念注意力权重
   weighted_csv = alpha_t * csv       # 加权概念分数
   logits_t = unity_t(weighted_csv)
   ```
   这允许每个任务自动关注与其相关的概念子集。

2. **概念分组路由**：将概念按任务来源分组，为每组概念学习一个路由权重，旧任务头可以选择性地利用新概念或忽略无关概念，避免零初始化带来的噪声。

3. **跨任务概念知识蒸馏**：在新任务训练时，对旧任务头在旧概念维度上的输出施加蒸馏约束，确保旧概念的判别力不因新概念的引入而退化：
   ```
   L_distill = KL(old_head(csv[:, :old_cpt]) || old_head_frozen(csv[:, :old_cpt]))
   ```

**预期收益**：
- 减少概念维度扩展带来的噪声干扰
- 不同任务可以动态选择最相关的概念子集
- 通过蒸馏保护旧概念知识，进一步缓解灾难性遗忘
- 提升长序列学习场景下的稳定性（概念维度增长到 1000+ 时尤为重要）

---

### 方案四：数据增强与特征空间正则化

**问题分析**：

当前训练阶段的数据增强策略较为基础（`data.py:43-48`）：
```python
train_trsf = [
    transforms.Resize(size=224, interpolation=3),
    transforms.RandomCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=..., std=...)
]
```

仅使用了 Resize + RandomCrop，缺乏更强的数据增强手段。同时，概念选择阶段（Stage 0）和 CBL 训练阶段（Stage 1）都基于 CLIP 提取的特征进行，特征空间的多样性直接影响模型性能。

**改进方案**：

1. **特征空间 Mixup**：由于 Stage 1 训练基于提取好的特征（`[N, 512]`），可以在特征空间做 Mixup：
   ```python
   lam = Beta(alpha, alpha).sample()
   mixed_feat = lam * feat_i + (1-lam) * feat_j
   mixed_label = lam * label_i + (1-lam) * label_j
   ```
   这不增加额外的 CLIP 编码开销，但能有效增加特征多样性。

2. **概念分数空间对比学习**：在概念分数空间引入对比损失，拉近同类样本的概念分数、推远异类样本的概念分数：
   ```
   L_contrast = -log(exp(sim(csv_i, csv_j)/tau) / sum(exp(sim(csv_i, csv_k)/tau)))
   ```
   其中 (i, j) 为同类对，(i, k) 为异类对。

3. **测试时增强（TTA）**：推理阶段对输入进行多次随机裁剪/翻转，对多次推理的概念分数取平均，减少单次推理的不确定性。

**预期收益**：
- 特征 Mixup 增加训练样本多样性，提升泛化能力
- 概念空间对比学习增强类别间概念分数的可分性
- TTA 提升推理稳定性，尤其对难样本效果明显

---

### 方案五：概念层级结构建模

**问题分析**：

当前所有概念被平等对待，形成一个扁平的概念空间。但实际上，概念之间存在**层级关系**。例如：
- 高层概念: "有翅膀" → 适用于所有鸟类
- 中层概念: "红色羽毛" → 适用于部分鸟类
- 低层概念: "弯曲的喙" → 适用于特定鸟种

扁平结构导致：
1. 高层共享概念在不同类别间区分力不足
2. 低层概念可能过于细粒度而泛化性差
3. 概念数量线性增长，后期任务计算成本高

**改进方案**：

1. **层级概念组织**：将概念组织为树状结构，根据概念嵌入的聚类结果自动构建层级
   - 第一层: 超类级概念（跨多个类别共享）
   - 第二层: 类别级概念（特定于少数类别）
   - 第三层: 实例级概念（高度具体）

2. **层级注意力融合**：不同层级的概念通过注意力机制加权融合，模型自动学习在不同任务/类别中各层级的重要性。

3. **概念空间压缩**：利用层级结构，高层共享概念不需要为每个任务重复存储，减少概念空间的冗余增长。

**预期收益**：
- 更结构化的概念表示，提升可解释性
- 减缓概念数量的线性增长
- 高层共享概念有助于知识迁移，低层概念保持判别力

---

## 附录: 关键超参数速查表

| 超参数 | 默认值 | 代码位置 | 说明 |
|--------|--------|----------|------|
| `model_size` | "ViT-B/16" | exps/*.json | CLIP 骨干模型 |
| `pool` | 10 | exps/*.json | 每类选择的概念数 |
| `epochs` | 31 | exps/*.json | Stage 0 训练轮数 |
| `FB_epoch` | 61 | exps/*.json | Stage 1 首任务训练轮数 |
| `FB_epoch_inc` | 61 | exps/*.json | Stage 1 增量任务训练轮数 |
| `lr` | 0.01 | exps/*.json | Stage 0 学习率 |
| `FB_lr_init` | 0.001 | exps/*.json | Stage 1 首任务学习率 |
| `FB_lr_inc` | 0.001 | exps/*.json | Stage 1 增量学习率 |
| `sim` | 1 | exps/*.json | 概念对齐损失权重 lambda |
| `sg_num` | 1 | exps/*.json | 每 batch 旧类高斯采样数 |
| `division_power` | 5 | exps/*.json | Mahalanobis 正则化幂次 |
| `batch_size` | 64 | exps/*.json | 批量大小 |
| `seed` | [1993] | exps/*.json | 随机种子 |
| `linear_model` | ["linear","bn","linear"] | exps/*.json | Gateway 网络结构 |
| `score_model` | ["bn","linear"] | exps/*.json | 评分模型结构 |
| `regularizer` | "mahalanobis" | exps/*.json | 正则化方法 |
| L_sparse 中 alpha | 0.99 | clgcbm.py:324 | Elastic-net 中 L1 权重 |
| L_sparse 中 lam | 0.001 | clgcbm.py:323 | 稀疏损失系数 |
