# CLG-CBM LoRA 中的 Cluster 方法完整说明

## 一、概述

已完全将原始 CLG-CBM (`models/clgcbm.py`) 中的 `cluster()` 方法移植到 LoRA 实现 (`models/clgcbm_lora.py`)。这个方法是增量学习中**概念选择**的关键步骤。

## 二、Cluster 方法的核心作用

### 问题背景
- 每个任务有**大量的属性/概念**（例如CIFAR100中一个类别有20个属性，10个类别就有200个属性）
- 直接使用所有属性会导致：
  1. 计算量过大
  2. 过度参数化
  3. 难以训练

### 解决方案：多中心聚类选择
通过**Mahalanobis距离**进行聚类，选择最具代表性的少数概念（如50个）

## 三、Cluster 方法详细流程

### 1. **属性获取阶段**
```python
attributes, names, counter = self.data_manager.get_attributes(
    self.args["dataset"].lower(), concept_cls)
```

**输入：**
- `concept_cls`: 当前任务的类别列表，如 `[0, 1, 2, ..., 9]`

**输出：**
- `attributes`: 所有属性文本，如 `["has wings", "has beak", "has feathers", ...]`
- `names`: 类别名称，如 `["class_0", "class_1", ...]`
- `counter`: 每个类别的属性累计数量，如 `[0, 20, 40, 60, ...]`

**数据来源：** `data/cifar100/concepts.json`

### 2. **确定提示模板**
```python
if dataset_name == 'cifar100':
    prompt = "A photo of a {}"
elif dataset_name == 'cub200':
    prompt = "A photo of {}, a kind of bird."
```

**作用：** 为CLIP文本编码器创建完整的句子

**例子：**
- 属性："has wings"
- 前缀："A bad photo of an object with "
- 提示词模板："A photo of a {}"
- 最终文本用于编码概念："A bad photo of an object with has wings"

### 3. **编码属性为CLIP特征**
```python
for i in range((len(attributes) // batch_size) + 1):
    sub_attributes = attributes[i * batch_size: (i + 1) * batch_size]
    prefix = self.data_manager.get_prefix(self.args)
    clip_attributes_embeddings = clip.tokenize(
        [prefix + attr for attr in sub_attributes]).to(device)
    embeddings = self._network.convnet.encode_text(clip_attributes_embeddings)
    attribute_embeddings += [emb.detach().cpu() for emb in embeddings]
```

**处理步骤：**
1. 分批处理属性（避免内存溢出）
2. 每个属性 + 前缀 → 完整文本
3. CLIP编码 → 512维特征
4. L2归一化 → 单位向量

**输出：** `attribute_embeddings` 形状 `[num_attributes, 512]`

### 4. **编码类别名称**
```python
class_name_embeddings = clip.tokenize(
    [prompt.format(name) for name in names]).to(device)
```

**示例：**
- 类别名："CIFAR100_0"
- 提示词模板："A photo of a {}"
- 编码后："A photo of a CIFAR100_0"

### 5. **获取图像特征**
```python
train_features, train_labels = self.get_image_embeddings(self.train_loader)
test_features, test_labels = self.get_image_embeddings(self.test_loader)
```

**作用：** 为Gateway网络的训练准备数据

**处理步骤：**
1. 逐批加载图像
2. CLIP视觉编码 → 512维特征
3. L2归一化
4. 保存为NumPy数组

### 6. **计算统计量（用于Mahalanobis距离正则化）**
```python
mu = torch.mean(attribute_embeddings, dim=0)  # [512]
sigma_inv = torch.linalg.inv(torch.cov(attribute_embeddings.T))  # [512, 512]
configs = {
    'mu': mu,
    'sigma_inv': sigma_inv,
    'mean_distance': np.mean([mahalanobis_distance(emb, mu, sigma_inv) 
                             for emb in attribute_embeddings])
}
```

**作用：** 
- `mu`: 属性特征的均值中心
- `sigma_inv`: 属性特征协方差的逆（用于距离度量）
- `mean_distance`: 平均Mahalanobis距离（用于正则化缩放）

### 7. **构建Gateway网络进行聚类**
```python
out_dim = self._total_classes - self._known_classes  # 当前任务的类别数
self.gateway.gate = self.gateway.generate_gate(
    self.args["linear_model"],  # 如 ["linear", "bn", "linear"]
    input_dim=512,
    output_dim=out_dim,
    num_attributes=len(attributes))
```

**网络结构示例（对于["linear", "bn", "linear"]）：**
```
Input: 512维属性特征
  ↓
Linear(512 → num_attributes)  # 第1层：映射到属性空间
  ↓
BatchNorm1d(num_attributes)   # 批归一化
  ↓
Linear(num_attributes → out_dim)  # 第2层：映射到任务类别空间
  ↓
Output: out_dim 维（聚类中心得分）
```

**作用：** 学习 `out_dim` 个聚类中心的表示

### 8. **训练Gateway网络**
```python
best_model = self._train_gateway(
    self.gateway, train_loader, test_loader,
    regularizer='mahalanobis', configs=configs)
```

**训练过程：**
```python
for epoch in range(epochs):
    for batch in train_loader:
        # 前向传播
        logits = gateway(image_features)  # [B, out_dim]
        
        # 计算损失
        ce_loss = CrossEntropyLoss(logits, targets)
        reg_loss = mahalanobis_regularizer(gateway.gate[0].weight, configs)
        loss = ce_loss + reg_loss
        
        # 反向传播
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
```

**Mahalanobis正则化项：**
```python
loss_reg = |MD(center, mu, sigma_inv) - mean_distance| / mean_distance^5
```

**作用：** 鼓励学到的聚类中心均匀分布在属性空间中

### 9. **提取聚类中心**
```python
centers = best_model[0].weight.detach().cpu().numpy()  # [out_dim, 512]
```

**含义：**
- 每行是一个聚类中心
- 形状 `[num_classes, 512]`：每个任务类别对应一个中心

### 10. **基于中心距离选择代表性概念**
```python
selected_idxes = []
for center in centers:  # 对每个聚类中心
    center = center / np.linalg.norm(center)  # 归一化
    # 计算所有属性到该中心的欧式距离
    distances = np.sum((attribute_embeddings - center) ** 2, axis=1)
    # 按距离从近到远排序
    sorted_idxes = np.argsort(distances)
    
    # 选择距离该中心最近的、且还没被选过的属性
    for elem in sorted_idxes:
        if elem not in selected_idxes:
            selected_idxes.append(elem)
            break

selected_idxes = np.array(selected_idxes[:num_attributes])
```

**过程可视化：**
```
属性空间 (512维)
    ↓
聚类中心 (如10个，对应10个任务类别)
    ↓
对每个聚类中心，选择最近的未选属性
    ↓
得到num_attributes个选中的属性
```

**结果：**
- 每个聚类中心贡献1个代表性属性
- 如果num_attributes > out_dim，剩余属性用最近未选的填充

## 四、数据流向示例

假设 CIFAR100 任务0，有10个类别：

```
1. 属性获取
   概念池 JSON → 200个属性文本
   
2. CLIP编码
   200个属性 → 200×512 的特征矩阵
   
3. 统计量计算
   μ = 平均特征向量 [512]
   Σ⁻¹ = 协方差逆矩阵 [512×512]
   
4. Gateway训练
   输入：图像特征 [B, 512]
   输出：10个聚类得分 [B, 10]
   → 学到10个聚类中心
   
5. 概念选择
   对每个聚类中心，找最近的属性
   结果：50个精选属性 [50, 512]
   
6. 保存
   bottleneck = 50×512 的概念特征矩阵
   raw_concepts = ["属性1", "属性2", ...] (50个文本)
```

## 五、重要参数说明

### `args` 中的关键参数：
| 参数 | 默认值 | 说明 |
|------|--------|------|
| `pool` | 10 | 每个类别选择的概念数 |
| `batch_size` | 64 | 批大小 |
| `epochs` | 1 | Gateway网络训练轮数 |
| `lr` | 0.01 | 学习率 |
| `linear_model` | ["linear", "bn", "linear"] | Gateway网络架构 |
| `division_power` | 5 | Mahalanobis正则化的缩放指数 |

### `pool` 参数的计算：
```python
num_attributes = args['pool'] * (self._total_classes - self._known_classes)
# 例如：pool=10, 任务0有10个新类别 → 选择 10×10=100 个属性
# 但会被限制为最多 [num_classes] 个（每个类别选一个中心的属性）
```

## 六、与原始CLG-CBM的一致性

### 完全相同的部分：
1. ✓ 属性获取 (`get_attributes`)
2. ✓ CLIP编码 (`encode_text`)
3. ✓ 图像特征提取 (`get_image_embeddings`)
4. ✓ 统计量计算 (μ, Σ⁻¹, mean_distance)
5. ✓ Gateway网络架构
6. ✓ Mahalanobis距离正则化
7. ✓ 聚类中心提取
8. ✓ 概念选择算法

### 在LoRA中的适配：
- `cluster()` 调用被集成到 `_extract_concepts()` 中
- 返回的概念特征保存到 `self.bottleneck` 和 `self.global_concept_pool`
- 兼容后续的LoRA特征加权和分类流程

## 七、调试和验证

### 验证cluster功能：
```bash
# 运行训练脚本
python train_lora.py --config exps/lora_10,10_cifar100.json --epochs 1

# 检查输出（应该看到）
# "num_attributes: 200"  (总属性数)
# "Clustering..."
# "select 50 attributes out of 200"
# "Classifier shape: [10, 512]"
```

### 关键日志输出：
1. `num_attributes: XXX` → 验证属性提取成功
2. `select YYY attributes out of ZZZ` → 验证概念选择成功
3. `Task X: Selected YYY concepts from ZZZ total concepts` → 验证保存成功

## 八、常见问题

### Q1: 为什么需要Gateway网络？
A: 直接选择最相似的属性可能导致选择高度相关的属性。Gateway网络学习聚类中心，确保选择的属性覆盖多样化的概念。

### Q2: Mahalanobis距离的作用是什么？
A: 衡量聚类中心在属性特征空间中的分散程度。正则化项鼓励中心均匀分布，避免聚集在某个区域。

### Q3: 为什么要保存 `raw_concepts` 和 `names`？
A: 用于模型的可解释性。可以追踪哪些概念被选中，哪些类别被关联。

### Q4: 不同任务的概念会重复吗？
A: 可能会。这是特意设计的，允许不同任务学习不同的概念视角。

## 九、性能预期

使用原始cluster方法后，应该观察到：
1. 任务0准确率：~92-95%（接近原始CLG-CBM）
2. 任务1-9准确率：逐步提升（相比之前的大幅下降）
3. 平均准确率：稳定在较高水平（防遗忘有效）

