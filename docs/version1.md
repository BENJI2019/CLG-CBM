三、 优化后的完整算法流程（以 2 个任务为例）

🔹 阶段 0：全局初始化
- 冻结骨干：冻结 CLIP 的图像编码器 $f_V$ 和文本编码器 $f_T$。
- 共享模块：初始化全局共享文本 LoRA（$A^t_{shared}, B^t_{shared}$）。
- 分类与存储：初始化空的稀疏分类器 $W_{class}$。初始化一个用来存储 512 维概念特征的全局池 $E_{pool} = \emptyset$。

🔹 阶段 1：训练任务 1（基础子空间的建立）
1. 概念生成与提取用 
- ChatGPT 为任务 1 的类别生成人类可解释概念 $C_1$。
- 用 $f_T$ 提取 512 维特征 $E_{c1}$，并存入全局池：$E_{pool} = E_{c1}$。
2. 前向传播与跨模态交互
- 初始化任务 1 的专属视觉 LoRA（$A^v_1, B^v_1$）。
- 提取视觉低秩特征：$v_{low} = A^v_1 f_V(x^v) \in \mathbb{R}^{N \times r}$。
- 动态生成低秩概念：用共享文本矩阵降维全局概念：$c_{low} = A^t_{shared} E_{pool}^T \in \mathbb{R}^{r \times |C_1|}$。
- 计算可解释性注意力得分：$S_1 = \text{Softmax}(v_{low} c_{low}^T / \sqrt{r})$。
- 特征注入与 B 投影：$v_{final} = v_{low} + S_1 \cdot c_{low}^T$，最终输出 $\Delta W = B^v_1 v_{final}$。

3. 纯概念分类与损失计算
- 概念池化：$s_{pool} = \text{Pool}(S_1)$。
- 稀疏分类：$\hat{y} = s_{pool} \cdot W_{class}$。
任务 1 损失函数：$$\mathcal{L}_{total} = \mathcal{L}_{CE} + \lambda \mathcal{L}_{sim}(S_1, M^{CLIP}_{ve}) + \sigma \mathcal{L}_{sparse}(W_{class})$$

🔹 阶段 2：训练任务 2（动态扩展与防遗忘约束）
1. 概念扩展与低秩锚定（核心）
- 生成任务 2 概念 $C_2$，提取特征 $E_{c2}$。更新全局池：$E_{pool} = [E_{c1}, E_{c2}]$。
- 锁定旧概念锚点：保存任务 1 结束时的文本投影矩阵为 $A^t_{frozen}$。用它算出一份不可更改的旧概念低秩特征作为锚点：$c_{anchor\_old} = A^t_{frozen} E_{c1}^T$。
2. 任务 2 的前向传播
- 新增任务 2 的专属视觉 LoRA（$A^v_2, B^v_2$）。
- $v_{low} = A^v_2 f_V(x^v)$。
- $A^t_{shared}$ 继续参与梯度更新，此时的低秩概念包含新旧两部分：$c_{low} = A^t_{shared} E_{pool}^T \in \mathbb{R}^{r \times (|C_1|+|C_2|)}$。
- 计算注意力 $S_2$，分类头 $W_{class}$ 扩维后输出预测 $\hat{y}$。
3. 抗遗忘约束与联合优化
这一步是整个方案的灵魂！我们在计算损失时，除了常规的 $\mathcal{L}_{CE}, \mathcal{L}_{sim}, \mathcal{L}_{sparse}$，还要加入两个绝妙的正则化项：
- 约束 1：共享文本空间的防漂移（Text Anchor Distillation）
虽然 $A^t_{shared}$ 在任务 2 中被更新以适应新概念，但它不能把旧概念映射歪了。我们强迫更新后的 $A^t_{shared}$ 算出的旧概念，必须与之前冻结的锚点一致：$$\mathcal{L}_{anchor} = || A^t_{shared} E_{c1}^T - c_{anchor\_old} ||_2^2$$约束 
2：任务特异性视觉空间的正交隔离（Vision Orthogonal Penalty）
为了确保任务 2 的视觉 LoRA ($A^v_2$) 不会学习到与任务 1 ($A^v_1$) 冗余的特征空间，强制它们正交：$$\mathcal{L}_{orth} = || A^v_2 \cdot (A^v_1)^T ||_F^2$$
任务 2 总损失：$$\mathcal{L}_{total} = \mathcal{L}_{CE} + \lambda \mathcal{L}_{sim} + \sigma \mathcal{L}_{sparse} + \gamma \mathcal{L}_{anchor} + \beta \mathcal{L}_{orth}$$

注意，基础 LoRA 遍布各层，但“概念交叉注意力（Concept Cross-Attention）”仅在最顶层（最后一层）执行。我们只在模型提取出高度凝练的深层特征后（即 Transformer 的最后一层），引入“概念投影矩阵 $A^c$”。在这一层：视觉输入经过最后一层的 $A^v$ 映射为 $v_{low}$。文本概念池化后的特征映射为 $c_{low}$。在这一层计算得到的 $S$ 矩阵，既被用作特征注入的注意力权重，池化后的 $s_{pool}$ 也直接作为透明分类头 $W_{class}$ 的输入 。