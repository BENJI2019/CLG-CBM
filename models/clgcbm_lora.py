"""
CLG-CBM with LoRA Enhancement
融合低秩适配和跨模态注意力的可解释持续学习模型
"""

import os
import sys
import logging
import numpy as np
from tqdm import tqdm
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from typing import Dict, List, Optional, Tuple
import clip
import copy

# 导入基类和工具
from models.base import BaseLearner
from utils.inc_net import PrototypicalNet, Gateway
from utils.lora_modules import LoRAManager
from utils.data_manager import DataManager, FeatureDataset
from utils.toolkit import count_parameters, tensor2numpy


class CLGCBMLoRA(BaseLearner):
    """
    CLG-CBM with LoRA Enhancement
    主要特性：
    1. 任务特定的视觉 LoRA
    2. 全局共享的文本 LoRA
    3. 跨模态注意力机制
    4. 防遗忘约束（锚点蒸馏 + 正交隔离）
    """
    
    def __init__(self, args):
        super().__init__(args)
        self.args = args
        
        # CLIP 骨干网络（冻结）
        self._network = PrototypicalNet(args, pretrained=False, device=self._device)
        self._network = self._network.to(self._device)
        
        # LoRA 配置
        lora_config = args.get('lora_config', {})
        self.lora_rank = lora_config.get('rank', 16)
        self.lora_alpha = lora_config.get('alpha', 32)
        
        # LoRA 管理器
        self.lora_manager = LoRAManager(
            dim=512,  # CLIP 特征维度
            rank=self.lora_rank,
            alpha=self.lora_alpha
        ).to(self._device)
        
        # 数据管理器
        self.data_manager = DataManager(
            self.args["dataset"],
            self.args["shuffle"],
            self.args["seed"],
            self.args["init_cls"],
            self.args["increment"]
        )
        
        # 任务管理
        self._known_classes = 0
        self._total_classes = 0
        self._cur_task = -1
        
        # 全局概念池
        self.global_concept_pool = []  # 存储所有概念的 512 维特征
        self.concept_labels = []  # 概念对应的类别标签
        self.task_concept_ranges = {}  # 每个任务的概念索引范围
        
        # 稀疏分类器
        self.classifier = None
        
        # 损失权重
        self.lambda_sim = args.get('lambda_sim', 1.0)
        self.sigma_sparse = args.get('sigma_sparse', 0.001)
        self.gamma_anchor = args.get('gamma_anchor', 0.5)
        self.beta_orth = args.get('beta_orth', 0.1)
        
        # 原始CLG-CBM的cluster相关属性
        self.gateway = Gateway(args, self._device).to(self._device)
        self.bottleneck = None  # 存储所有选中的概念特征
        self.raw_concepts = []  # 存储概念的文本描述
        self.stage = 0  # 0: 属性选择阶段, 1: CBL训练阶段
        self.ori_protos = []  # 原始类别原型（用于防遗忘）
        self.ori_covs = []  # 原型协方差（用于高斯采样）
        self.cpt_table = [0]  # 累积概念计数
        self.names = None  # 类别名称的CLIP编码
        self.topk = 5  # 评估时的topk值
        
    def incremental_train(self):
        """增量训练主函数"""
        self._cur_task += 1
        self._total_classes = self._known_classes + self.data_manager.get_task_size(self._cur_task)
        task_size = self._total_classes - self._known_classes
        
        logging.info(f'Task {self._cur_task}: Learning classes {self._known_classes}-{self._total_classes}')
        
        # 准备数据
        self._prepare_data()
        
        # 生成并提取概念
        self._extract_concepts()
        
        # 为新任务添加视觉 LoRA
        self.lora_manager.add_task(self._cur_task)
        
        # 扩展分类器
        self._expand_classifier()
        print(f"self.classifier.shape: {self.classifier.weight.shape}")
        
        # 训练
        self._train_task()
        
        # 保存锚点（用于防遗忘）
        if self._cur_task > 0:
            self._save_anchors()
        
        self._known_classes = self._total_classes
        
    def _prepare_data(self):
        """准备训练和测试数据"""
        # 当前任务的类别索引
        task_classes = range(self._known_classes, self._total_classes)
        
        # 训练集
        train_dataset = self.data_manager.get_dataset(
            task_classes, source='train', mode='train'
        )
        self.train_loader = DataLoader(
            train_dataset,
            batch_size=self.args["batch_size"],
            shuffle=True,
            num_workers=self.args["num_workers"],
            pin_memory=True
        )
        
        # 测试集
        test_dataset = self.data_manager.get_dataset(
            range(self._total_classes), source='test', mode='test'
        )
        self.test_loader = DataLoader(
            test_dataset,
            batch_size=self.args["batch_size"],
            shuffle=False,
            num_workers=self.args["num_workers"]
        )
        
    def _extract_concepts(self):
        """
        使用原始CLG-CBM的cluster方法提取并选择概念
        通过Mahalanobis距离的Gateway网络进行多中心聚类选择
        """
        # 获取当前任务的概念
        concept_cls = list(range(self._known_classes, self._total_classes))
        num_attributes = self.args.get('pool', 10) * (self._total_classes - self._known_classes)
        
        # 调用原始cluster方法
        attribute_embeddings, class_name_embeddings = self.cluster(concept_cls, num_attributes)
        
        # 更新全局概念池
        self.bottleneck = (attribute_embeddings.to(self._device) 
                          if self.bottleneck is None 
                          else torch.concat((self.bottleneck, attribute_embeddings.to(self._device)), dim=0))
        
        # 为兼容性：保存到global_concept_pool
        self.global_concept_pool.append(attribute_embeddings)
        
        # 记录任务概念范围
        start_idx = sum([c.shape[0] for c in self.global_concept_pool[:-1]]) if len(self.global_concept_pool) > 1 else 0
        end_idx = start_idx + attribute_embeddings.shape[0]
        self.task_concept_ranges[self._cur_task] = (start_idx, end_idx)
        
        # 更新累积概念计数
        self.cpt_table.append(self.bottleneck.shape[0])
        
        # 更新类别名称
        self.names = (class_name_embeddings 
                     if self.names is None 
                     else torch.cat((self.names, class_name_embeddings), dim=0))
    
    def cluster(self, concept_cls, num_attributes=None):
        """
        原始CLG-CBM的cluster方法：通过Mahalanobis距离聚类选择概念
        
        Args:
            concept_cls: 当前任务的类别列表
            num_attributes: 选择的概念数量
        
        Returns:
            attribute_embeddings: 选中概念的CLIP特征 [num_selected, 512]
            class_name_embeddings: 类别名称的CLIP编码
        """
        # 1. 属性选择阶段
        self.stage = 0
        attributes, names, counter = self.data_manager.get_attributes(
            self.args["dataset"].lower(), concept_cls)
        
        # 2. 确定prompt模板
        dataset_name = self.args['dataset']
        if dataset_name == 'cub200':
            prompt = "A photo of {}, a kind of bird."
        elif dataset_name == 'cifar100':
            prompt = "A photo of a {}"
        elif dataset_name == 'flower':
            prompt = "A photo of {}, a kind of flower."
        elif dataset_name == 'food':
            prompt = "A photo of {}, food."
        elif dataset_name == 'cars':
            prompt = "A photo of {}, car."
        elif dataset_name == 'pets':
            prompt = "A photo of {}, pet."
        elif dataset_name == 'tinyimagenet':
            prompt = "A photo of {}."
        elif dataset_name == 'imagenet100':
            prompt = "A good photo of {}."
        else:
            prompt = "A photo of a {}."
        
        # 3. 编码属性（概念）为CLIP特征
        attribute_embeddings = []
        print(f"Encoding {len(attributes)} attributes...")
        for i in range((len(attributes) // self.args["batch_size"]) + 1):
            # 分批处理
            sub_attributes = attributes[i * self.args["batch_size"]: (i + 1) * self.args["batch_size"]]
            if len(sub_attributes) == 0:
                continue
            
            # 添加前缀并编码
            prefix = self.data_manager.get_prefix(self.args)
            clip_attributes_embeddings = clip.tokenize(
                [prefix + attr for attr in sub_attributes]).to(self._device)
            
            # 获取CLIP文本特征
            embeddings = self._network.convnet.encode_text(clip_attributes_embeddings)
            attribute_embeddings += [embedding.detach().cpu() for embedding in embeddings]
        
        # 4. 编码类别名称
        class_name_embeddings = clip.tokenize(
            [prompt.format(name) for name in names]).to(self._device)
        
        # 5. 获取图像特征
        train_features, train_labels = self.get_image_embeddings(self.train_loader)
        test_features, test_labels = self.get_image_embeddings(self.test_loader)
        
        # 6. 处理属性特征
        attribute_embeddings = torch.stack(attribute_embeddings).float()
        attribute_embeddings = attribute_embeddings / attribute_embeddings.norm(dim=-1, keepdim=True)
        print(f"num_attributes: {attribute_embeddings.shape[0]}")
        
        # 7. 计算Mahalanobis距离的统计量（用于正则化）
        print("Clustering...")
        mu = torch.mean(attribute_embeddings, dim=0)
        sigma_inv = torch.linalg.inv(torch.cov(attribute_embeddings.T))
        configs = {
            'mu': mu,
            'sigma_inv': sigma_inv,
            'mean_distance': np.mean([self.mahalanobis_distance(embed, mu, sigma_inv).cpu() 
                                     for embed in attribute_embeddings])
        }
        
        # 8. 构建Gateway网络进行聚类中心学习
        out_dim = self._total_classes - self._known_classes
        self.gateway.gate = self.gateway.generate_gate(
            self.args["linear_model"],
            input_dim=attribute_embeddings.shape[-1],
            output_dim=out_dim,
            num_attributes=attribute_embeddings.shape[0])
        self.gateway = self.gateway.to(self._device)
        
        # 9. 创建特征数据加载器
        train_score_dataset = FeatureDataset(train_features, train_labels)
        train_loader = DataLoader(
            train_score_dataset,
            batch_size=self.args['batch_size'],
            drop_last=False,
            shuffle=True,
            num_workers=self.args["num_workers"])
        
        test_score_dataset = FeatureDataset(test_features, test_labels)
        test_loader = DataLoader(
            test_score_dataset,
            batch_size=self.args['batch_size'],
            drop_last=False,
            shuffle=False,
            num_workers=self.args["num_workers"])
        
        # 10. 训练Gateway网络以学习聚类中心
        best_model = self._train_gateway(
            self.gateway, train_loader, test_loader,
            regularizer='mahalanobis', configs=configs)
        
        # 11. 提取聚类中心
        centers = best_model[0].weight.detach().cpu().numpy()
        self.gateway.gate = None  # 重置gate
        
        # 12. 基于聚类中心选择代表性概念
        selected_idxes = []
        print(f"select {num_attributes} attributes out of {len(attribute_embeddings)}")
        for center in centers:
            center = center / np.linalg.norm(center)
            distances = np.sum((attribute_embeddings.numpy() - center.reshape(1, -1)) ** 2, axis=1)
            sorted_idxes = np.argsort(distances)
            for elem in sorted_idxes:
                if elem not in selected_idxes:
                    selected_idxes.append(elem)
                    break
        
        selected_idxes = np.array(selected_idxes[:num_attributes])
        
        # 13. 保存原始概念文本
        for j in selected_idxes:
            self.raw_concepts.append(attributes[j])
        
        return attribute_embeddings[selected_idxes].clone().detach(), class_name_embeddings.clone().detach()
        
    def _expand_classifier(self):
        """
        扩展或初始化分类器：从特征维度(512)到类别数的线性映射
        与原始CLG-CBM一致：使用加权特征而非概念得分进行分类
        """
        feat_dim = 512  # CLIP 特征维度
        total_classes = self._total_classes
        
        if self.classifier is None:
            # 初始化分类器：512 -> num_classes
            self.classifier = nn.Linear(feat_dim, total_classes, bias=False).to(self._device)
            nn.init.xavier_uniform_(self.classifier.weight)
        else:
            # 增量扩展：保留旧权重，只扩展类别维度
            # 旧分类器权重形状：[old_num_classes, 512]
            old_weight = self.classifier.weight.data  # shape: [old_out_features, 512]
            old_out_features = old_weight.shape[0]
            # old_out_features 应该等于旧的类别数，列数应该总是 512
            
            # 创建新权重矩阵：[new_num_classes, 512]
            new_weight = torch.zeros(total_classes, feat_dim, device=old_weight.device, dtype=old_weight.dtype)
            # 拷贝旧类别的权重
            new_weight[:old_out_features, :] = old_weight
            # 新增类别使用小随机初始化
            new_classes = total_classes - old_out_features
            with torch.no_grad():
                nn.init.xavier_uniform_(new_weight[old_out_features:, :])
            
            self.classifier.weight.data = new_weight
            
    def _train_task(self):
        """训练当前任务"""
        # 优化器
        optimizer_params = [
            {'params': self.lora_manager.parameters(), 'lr': self.args.get('lr_lora', 0.001)},
            {'params': self.classifier.parameters(), 'lr': self.args.get('lr_classifier', 0.01)}
        ]
        optimizer = torch.optim.Adam(optimizer_params)
        
        # 训练循环
        epochs = self.args.get('epochs', 60)
        for epoch in range(epochs):
            losses = self._train_epoch(optimizer)
            
            if epoch % 10 == 0:
                acc = self._evaluate()
                logging.info(f'Task {self._cur_task}, Epoch {epoch}: '
                           f'Loss={np.mean(losses):.4f}, Acc={acc:.2f}%')
                
    def _train_epoch(self, optimizer):
        """训练一个 epoch"""
        self.lora_manager.train()
        self.classifier.train()
        
        losses = []
        for batch_idx, (_, images, targets) in enumerate(self.train_loader):
            images = images.to(self._device)
            targets = targets.to(self._device)
            
            # 前向传播
            logits, attention_scores = self._forward(images)
            
            # 计算损失
            loss = self._compute_loss(logits, targets, attention_scores)
            
            # 反向传播
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            losses.append(loss.item())
            
        return losses
    
    def _forward(self, images):
        """
        前向传播
        实现与原始CLG-CBM一致的特征加权分类机制：
        1. 提取视觉特征和文本概念
        2. 通过注意力得到概念激化得分 (CSV): [B, num_concepts]
        3. 通过加权得到加权特征: weighted_x = csv * x 
           (特征维度加权，扩展csv从[B, C]到[B, 512]或使用归一化注意力权重)
        4. 将加权特征送入分类头得到logits
        """
        batch_size = images.shape[0]
        
        # 1. 提取视觉特征（CLIP 冻结）
        with torch.no_grad():
            visual_features = self._network.extract_vector(images)  # [B, 512]
            visual_features = visual_features / visual_features.norm(dim=-1, keepdim=True)
            # Convert to float32 for LoRA compatibility
            visual_features = visual_features.float()
        
        # 2. 应用任务特定的视觉 LoRA
        visual_enhanced = self.lora_manager.visual_lora(visual_features, self._cur_task)
        
        # 3. 应用共享的文本 LoRA 到所有概念
        # 合并所有概念
        all_concepts = torch.cat(self.global_concept_pool, dim=0).to(self._device)  # [N_concepts, 512]
        all_concepts = all_concepts.float()  # Convert to float32 for LoRA compatibility
        concept_enhanced = self.lora_manager.text_lora(all_concepts)  # [N_concepts, 512]
        
        # 4. 应用跨模态注意力，得到概念激化得分(CSV)
        attended_visual, attention_scores = self.lora_manager.cross_attention(visual_enhanced, concept_enhanced)
        # attention_scores: [B, num_concepts] - 概念激化得分
        
        # 5. 特征加权重组（与原始CLG-CBM一致）
        # 使用概念得分对原始特征进行加权
        # 方法：对attention_scores进行L2归一化后，与原始特征按元素相乘（通过求和池化）
        csv_normalized = F.normalize(attention_scores, p=2, dim=1)  # [B, num_concepts]，L2归一化
        
        # 计算加权特征：通过attention scores对原始特征的贡献进行加权
        # 将概念特征与注意力权重结合
        # weighted_feature = attention_scores.unsqueeze(2) * concept_enhanced.unsqueeze(0)  # [B, C, 512]
        # weighted_feature = weighted_feature.mean(dim=1)  # [B, 512]
        
        # 或者使用更简洁的方式：注意力权重加权求和
        weighted_feature = attention_scores @ all_concepts  # [B, num_concepts] @ [num_concepts, 512] = [B, 512]
        weighted_feature = weighted_feature + visual_features  # 残差连接，保持原始特征信息
        weighted_feature = F.normalize(weighted_feature, p=2, dim=1)  # 归一化
        
        # 6. 分类
        logits = self.classifier(weighted_feature)  # [B, num_classes]
        
        return logits, attention_scores
    
    def _compute_loss(self, logits, targets, attention_scores):
        """
        计算总损失
        包括：CE损失、相似性损失、稀疏损失、锚点损失、正交损失
        """
        # 1. 交叉熵损失
        ce_loss = F.cross_entropy(logits, targets)
        
        # 2. 相似性损失（与 CLIP 原始激活对齐）
        sim_loss = self._compute_similarity_loss(attention_scores)
        
        # 3. 稀疏损失
        sparse_loss = self._compute_sparse_loss()
        
        # 4. 锚点损失（任务 > 0）
        anchor_loss = torch.tensor(0.0).to(self._device)
        if self._cur_task > 0:
            # 获取旧概念
            for prev_task in range(self._cur_task):
                if prev_task in self.lora_manager.anchors:
                    old_concepts = self.lora_manager.anchors[prev_task]['concept_features']
                    anchor_loss += self.lora_manager.compute_anchor_loss(old_concepts, prev_task)
        
        # 5. 正交损失（任务 > 0）
        orth_loss = torch.tensor(0.0).to(self._device)
        if self._cur_task > 0:
            for prev_task in range(self._cur_task):
                orth_loss += self.lora_manager.compute_orthogonal_loss(prev_task, self._cur_task)
        
        # 总损失
        total_loss = (ce_loss + 
                     self.lambda_sim * sim_loss + 
                     self.sigma_sparse * sparse_loss +
                     self.gamma_anchor * anchor_loss +
                     self.beta_orth * orth_loss)
        
        return total_loss
    
    def _compute_similarity_loss(self, attention_scores):
        """计算与 CLIP 原始概念激活的相似性损失"""
        # 这里简化处理，实际应该计算与 CLIP 原始激活的对齐
        # 可以通过保存 CLIP 的原始 text @ image 相似度来实现
        return torch.tensor(0.0).to(self._device)
    
    def _compute_sparse_loss(self):
        """计算分类器的稀疏性损失"""
        # L1 正则化
        l1_loss = self.classifier.weight.abs().mean()
        return l1_loss
    
    def _save_anchors(self):
        """保存当前任务的锚点"""
        # 获取当前任务的概念
        current_concepts = self.global_concept_pool[-1].to(self._device)
        self.lora_manager.save_anchor(self._cur_task, current_concepts)
        
    def _evaluate(self):
        """评估模型性能"""
        self.lora_manager.eval()
        self.classifier.eval()
        
        correct = 0
        total = 0
        
        with torch.no_grad():
            for _, images, targets in self.test_loader:
                images = images.to(self._device)
                targets = targets.to(self._device)
                
                logits, _ = self._forward(images)
                _, predicted = torch.max(logits, 1)
                
                total += targets.size(0)
                correct += (predicted == targets).sum().item()
        
        accuracy = 100 * correct / total
        return accuracy
    
    # def eval_task(self, save_conf=False):
    #     """评估任务性能（继承自基类）"""
    #     acc = self._evaluate()
    #     # 创建与原始CLG-CBM兼容的返回格式
    #     # 提供与原始方法相似的分组信息结构
    #     grouped = {'total': acc}
        
    #     # 模拟原始CLG-CBM的分组信息格式
    #     # 在实际应用中，这里应该基于每个类别的准确率来计算各组准确率
    #     # 为了保持与原始日志格式的兼容性，我们提供预期的键
    #     if self._known_classes >= 20:
    #         # 有两个或更多任务时，模拟任务分组
    #         grouped['00-09'] = acc  # 前10类的准确率（简化处理）
    #         grouped['10-19'] = acc  # 后10类的准确率（简化处理）
    #         grouped['old'] = acc    # 旧任务的准确率（简化处理）
    #         grouped['new'] = acc    # 新任务的准确率（简化处理）
    #     elif self._known_classes >= 10:
    #         # 只有第一个任务完成时
    #         grouped['00-09'] = acc  # 第一任务的准确率
    #         grouped['old'] = acc    # 旧任务准确率
    #         grouped['new'] = acc    # 新任务准确率（当前为0，因为还没有新任务）
    #     else:
    #         # 只有第一个任务在进行中或刚开始
    #         grouped['old'] = acc    # 旧任务准确率
    #         grouped['new'] = acc    # 新任务准确率
            
    #     cnn_accy = {
    #         'grouped': grouped,
    #         'top1': acc,
    #         'top5': acc
    #     }
        
    #     return cnn_accy, None
    
    def get_image_embeddings(self, loader):
        """
        获取图像的CLIP特征嵌入
        
        Args:
            loader: 数据加载器
            
        Returns:
            features: numpy数组，形状 [N, 512]
            labels: numpy数组，形状 [N]
        """
        with torch.no_grad():
            features = []
            labels = []
            for i, (_, images, targets) in enumerate(loader):
                images, targets = images.to(self._device), targets.to(self._device)
                # 提取CLIP视觉特征
                image_features = self._network.extract_vector(images)
                # 归一化
                image_features /= image_features.norm(dim=-1, keepdim=True)
                # [B, 512]
                features.append(image_features.cpu())
                labels.append(targets.cpu())
            
            features = torch.cat(features)
            labels = torch.cat(labels)
        
        features = np.array(features)
        labels = np.array(labels)
        
        return features, labels
    
    def mahalanobis_distance(self, x, mu, sigma_inv):
        """
        计算Mahalanobis距离
        
        Args:
            x: 向量或向量组
            mu: 均值向量
            sigma_inv: 协方差矩阵的逆
            
        Returns:
            Mahalanobis距离
        """
        if self.stage:  # 属性选择阶段：单个向量
            x = x - mu
            mahal = torch.sqrt(x @ sigma_inv @ x.T)
        else:  # CBL训练阶段：向量组
            x = x - mu.unsqueeze(0)
            mahal = torch.diag(x @ sigma_inv @ x.T).mean()
        return mahal
    
    def _train_gateway(self, model, train_loader, test_loader, regularizer=None, configs=None):
        """
        训练Gateway网络以学习聚类中心
        
        Args:
            model: Gateway模型
            train_loader: 训练数据加载器
            test_loader: 测试数据加载器
            regularizer: 正则化器类型
            configs: 正则化配置
            
        Returns:
            best_model: 最佳模型
            best_acc: 最佳准确率
        """
        lr = self.args["lr"]
        optimizer = torch.optim.Adam(model.gate.parameters(), lr=lr)
        
        self._epoch_num = self.args["epochs"]
        loss_function = torch.nn.CrossEntropyLoss().to(self._device)
        
        best_model, best_acc = self._train_function_gateway(
            model, train_loader, test_loader, optimizer,
            regularizer, configs, loss_function)
        
        return best_model
    
    def _train_function_gateway(self, model, train_loader, test_loader, optimizer,
                               regularizer=None, configs=None, loss_function=None):
        """
        Gateway网络训练函数
        
        Args:
            model: Gateway模型
            train_loader: 训练加载器
            test_loader: 测试加载器
            optimizer: 优化器
            regularizer: 正则化器
            configs: 配置
            loss_function: 损失函数
            
        Returns:
            best_model: 最佳模型
            best_acc: 最佳准确率
        """
        model.train()
        
        best_model = model
        best_acc = 0
        epochs = self.args["epochs"]
        offset = self._known_classes
        
        for epoch in range(epochs):
            losses, correct, total = 0, 0, 0
            for idx, batch in enumerate(train_loader):
                inputs, targets = batch[1], batch[2]
                inputs = inputs.float().to(self._device)
                targets = targets.long().to(self._device)
                targets -= offset
                
                logits = model(inputs)
                loss = loss_function(logits, targets)
                loss += self._compute_loss_gateway(regularizer, configs)
                
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                
                losses += loss.item()
                _, preds = torch.max(logits, dim=1)
                correct += preds.eq(targets.expand_as(preds)).sum()
                total += len(targets)
            
            train_acc = (correct * 100 / total)
            if epoch % self.args["print_freq"] == 0 or epoch == epochs - 1:
                test_accuracy = self._compute_accuracy_gateway(model, test_loader, offset)
                if test_accuracy > best_acc:
                    best_acc = test_accuracy
                    best_model = [copy.deepcopy(model.gate)]
                
                logging.info('epoch:%d, train loss:%.6f, train accuracy: %.5f, test_accuracy:%.5f'
                           % (epoch, losses / len(train_loader), train_acc, test_accuracy))
        
        return best_model, best_acc
    
    def _compute_loss_gateway(self, regularizer, configs):
        """计算Gateway训练的正则化损失"""
        if regularizer == 'mahalanobis':
            weight = self.gateway.gate[0].weight / self.gateway.gate[0].weight.data.norm(dim=-1, keepdim=True)
            mahalanobis_loss = (self.mahalanobis_distance(weight, configs['mu'].to(self._device),
                                                         configs['sigma_inv'].to(self._device)) 
                              - configs['mean_distance']) / (configs['mean_distance'] ** self.args['division_power'])
            return torch.abs(mahalanobis_loss)
        elif regularizer == 'cosine':
            weight = self.gateway.gate[0].weight / self.gateway.gate[0].weight.data.norm(dim=-1, keepdim=True)
            return self.args['lambda'] * torch.sum(
                (weight - configs['mu'].unsqueeze(0).to(self._device)) ** 2, dim=-1).mean()
        else:
            return 0
    
    def _compute_accuracy_gateway(self, model, test_loader, offset=None):
        """计算Gateway网络的准确率"""
        model.eval()
        with torch.no_grad():
            predictions = []
            labels = []
            for idx, batch in enumerate(test_loader):
                inputs, targets = batch[1], batch[2]
                inputs = inputs.float().to(self._device)
                logits = model.gate(inputs)
                pred = torch.argmax(logits, dim=-1)
                predictions.append(pred)
                labels.append(targets)
            
            predictions = torch.cat(predictions)
            labels = torch.cat(labels).to(self._device)
            if offset is not None:
                labels -= offset
        
        acc = (torch.sum(predictions == labels) / len(predictions) * 100)
        return acc
    
    def after_task(self):
        """任务结束后的处理"""
        pass


# Export the class with the expected name
LoRACLGCBM = CLGCBMLoRA