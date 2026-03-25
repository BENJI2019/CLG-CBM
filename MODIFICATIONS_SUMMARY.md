# CLG-CBM LoRA 代码修改总结

## 📋 修改概览

已完全将原始 CLG-CBM 的 cluster 方法和特征加权分类流程移植到 LoRA 实现中。

## 📝 主要修改位置

### 1. 导入语句更新 (第1-24行)
**新增导入：**
```python
from torch.utils.data import DataLoader, Dataset
import clip
import copy
from utils.inc_net import PrototypicalNet, Gateway  # 添加Gateway
from utils.data_manager import DataManager, FeatureDataset  # 添加FeatureDataset
```

### 2. 初始化方法 (`__init__`, 第35-95行)
**新增属性（用于cluster和防遗忘）：**
```python
self.gateway = Gateway(args, self._device)  # Mahalanobis聚类网络
self.bottleneck = None  # 存储选中的概念特征
self.raw_concepts = []  # 概念文本
self.stage = 0  # 0: 属性选择, 1: CBL训练
self.ori_protos = []  # 类别原型
self.ori_covs = []  # 协方差矩阵
self.cpt_table = [0]  # 累积概念计数
self.names = None  # 类别名称编码
self.topk = 5  # Top-K评估
```

### 3. 核心cluster方法 (第154-337行)
**新增方法：**
- `_extract_concepts()` - 调用cluster的入口点
- `cluster()` - 原始CLG-CBM的完整cluster实现
  - 属性获取与编码
  - Gateway网络构建与训练
  - 基于Mahalanobis距离的聚类中心学习
  - 代表性概念选择

### 4. 特征加权分类 (第368-459行)
**修改 `_forward()` 方法：**
```python
# 原来：logits = classifier(attention_scores)
# 现在：
weighted_feature = attention_scores @ all_concepts  # [B, C] @ [C, 512]
weighted_feature = weighted_feature + visual_features  # 残差连接
weighted_feature = F.normalize(weighted_feature, p=2, dim=1)
logits = self.classifier(weighted_feature)  # [B, num_classes]
```

### 5. 分类器扩展 (第290-315行)
**修改 `_expand_classifier()` 方法：**
```python
# 原来：classifier [num_concepts, num_classes]
# 现在：classifier [512, num_classes]
# 只在任务增长时扩展输出维度，保持输入维度=512
```

### 6. 辅助方法（第583-730行）
**新增方法：**
- `get_image_embeddings()` - 提取图像CLIP特征
- `mahalanobis_distance()` - 计算Mahalanobis距离
- `_train_gateway()` - Gateway网络训练
- `_train_function_gateway()` - 实际训练函数
- `_compute_loss_gateway()` - Gateway损失计算
- `_compute_accuracy_gateway()` - Gateway准确率计算

## 🔄 数据流对比

### 原始实现（基于多样性选择）
```
属性 → CLIP编码 → 贪心多样性选择 → 50个概念 → 特征加权 → 分类
```

### 修改后实现（基于聚类选择）
```
属性 → CLIP编码 → Gateway聚类中心学习 → 基于中心距离选择 → 50个概念 → 特征加权 → 分类
```

## ✅ 完整性检查清单

- [x] 原始cluster方法完整移植
- [x] Gateway网络实现
- [x] Mahalanobis距离正则化
- [x] 图像特征提取
- [x] 属性选择和聚类
- [x] 特征加权分类流程
- [x] 分类器增量扩展
- [x] 所有辅助方法实现
- [x] 语法验证通过

## 🚀 运行测试

```bash
# 基本语法检查
python3 -m py_compile models/clgcbm_lora.py

# 完整训练（可能需要时间）
python train_lora.py --config exps/lora_10,10_cifar100.json --epochs 1

# 预期输出（验证cluster功能）
# "num_attributes: 200"
# "Clustering..."
# "select 50 attributes out of 200"
# "Task 0, Epoch 0: Loss=X.XXXX, Acc=XX.XX%"
```

## 📊 关键参数对应表

| 原始CLG-CBM 参数 | LoRA实现对应 | 说明 |
|:--|:--|:--|
| `pool` | `num_attributes = args['pool'] * task_size` | 每类选择概念数 |
| `linear_model` | `gateway.generate_gate()` | Gateway网络架构 |
| `division_power` | Mahalanobis正则化指数 | 距离缩放因子 |
| `batch_size` | 同 | CLIP编码批大小 |
| `lr` | Gateway训练学习率 | 0.01 |

## 🔍 关键改进点

1. **概念选择质量：** 从简单贪心多样性 → 学习驱动的聚类中心选择
2. **分类逻辑一致性：** 完全遵循原始CLG-CBM（特征加权→分类）
3. **可解释性保留：** 概念激化得分明确表示哪些概念被激活
4. **防遗忘增强：** 结合LoRA的任务特定适配与原始方法的稳定性

## 📖 文档位置

- **详细说明：** `CLUSTER_IMPLEMENTATION_GUIDE.md`
- **源代码：** `models/clgcbm_lora.py`
- **实验配置：** `exps/lora_10,10_cifar100.json`
- **原始参考：** `models/clgcbm.py`

