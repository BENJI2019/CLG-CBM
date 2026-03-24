"""
LoRA modules for CLG-CBM enhancement.
Implements task-specific visual LoRA, shared text LoRA, and cross-modal attention.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict, Optional, Tuple, List


class LoRALayer(nn.Module):
    """Base LoRA layer implementation."""
    
    def __init__(self, in_features: int, out_features: int, rank: int = 16, alpha: float = 32, dropout: float = 0.0):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.rank = rank
        self.alpha = alpha
        self.scaling = alpha / rank
        
        # LoRA matrices
        self.lora_A = nn.Parameter(torch.randn(rank, in_features) * 0.01)
        self.lora_B = nn.Parameter(torch.zeros(out_features, rank))
        
        # Initialize
        nn.init.kaiming_uniform_(self.lora_A, a=np.sqrt(5))
        nn.init.zeros_(self.lora_B)
        
        # Optional dropout
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass: x + (x @ A^T @ B^T) * scaling"""
        # Apply LoRA: [batch, in] @ [in, rank] @ [rank, out] = [batch, out]
        # Ensure all tensors are on the same device and dtype
        device = x.device
        dtype = x.dtype
        lora_out = x @ self.lora_A.to(device=device, dtype=dtype).T @ self.lora_B.to(device=device, dtype=dtype).T
        return self.dropout(lora_out * self.scaling)


class TaskSpecificVisualLoRA(nn.Module):
    """Task-specific LoRA modules for visual features."""
    
    def __init__(self, feature_dim: int, rank: int = 16, alpha: float = 32, dropout: float = 0.1):
        super().__init__()
        self.feature_dim = feature_dim
        self.rank = rank
        self.alpha = alpha
        self.dropout = dropout
        self.task_modules = nn.ModuleDict()
    
    def add_task_module(self, task_id: int):
        """Add a new LoRA module for a specific task."""
        task_key = str(task_id)
        if task_key not in self.task_modules:
            self.task_modules[task_key] = LoRALayer(
                self.feature_dim, self.feature_dim, self.rank, self.alpha, self.dropout
            )
    
    def forward(self, x: torch.Tensor, task_id: int) -> torch.Tensor:
        """Apply task-specific LoRA transformation."""
        task_key = str(task_id)
        if task_key not in self.task_modules:
            raise ValueError(f"No LoRA module for task {task_id}")
        
        # Apply LoRA and add to original features
        lora_out = self.task_modules[task_key](x)
        return x + lora_out
    
    def get_task_parameters(self, task_id: int) -> List[nn.Parameter]:
        """Get parameters for a specific task."""
        task_key = str(task_id)
        if task_key in self.task_modules:
            return list(self.task_modules[task_key].parameters())
        return []


class SharedTextLoRA(nn.Module):
    """Global shared text LoRA module."""
    
    def __init__(self, feature_dim: int, rank: int = 16, alpha: float = 32, dropout: float = 0.1):
        super().__init__()
        self.feature_dim = feature_dim
        self.rank = rank
        self.lora_layer = LoRALayer(feature_dim, feature_dim, rank, alpha, dropout)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply shared LoRA transformation to text features."""
        # Apply LoRA and add to original features
        lora_out = self.lora_layer(x)
        return x + lora_out


class ConceptCrossAttention(nn.Module):
    """Cross-modal attention between visual and concept features."""
    
    def __init__(self, feature_dim: int, num_heads: int = 8, dropout: float = 0.1):
        super().__init__()
        self.feature_dim = feature_dim
        self.num_heads = num_heads
        self.head_dim = feature_dim // num_heads
        assert self.head_dim * num_heads == feature_dim, "feature_dim must be divisible by num_heads"
        
        # Query, Key, Value projections
        self.q_proj = nn.Linear(feature_dim, feature_dim)
        self.k_proj = nn.Linear(feature_dim, feature_dim)
        self.v_proj = nn.Linear(feature_dim, feature_dim)
        
        # Output projection
        self.out_proj = nn.Linear(feature_dim, feature_dim)
        
        # Dropout and layer norm
        self.dropout = nn.Dropout(dropout)
        self.layer_norm = nn.LayerNorm(feature_dim)
        
        # Temperature for attention
        self.temperature = nn.Parameter(torch.tensor(1.0 / np.sqrt(self.head_dim)))
    
    def forward(self, visual_features: torch.Tensor, concept_features: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Compute cross-modal attention.
        
        Args:
            visual_features: [batch_size, feature_dim]
            concept_features: [num_concepts, feature_dim]
        
        Returns:
            attended_visual: [batch_size, feature_dim]
            attention_scores: [batch_size, num_concepts]
        """
        # Ensure consistent dtype
        dtype = visual_features.dtype
        batch_size = visual_features.size(0)
        num_concepts = concept_features.size(0)
        
        # Compute queries from visual features
        Q = self.q_proj(visual_features)  # [batch_size, feature_dim]
        Q = Q.view(batch_size, self.num_heads, self.head_dim)
        
        # Compute keys and values from concept features
        K = self.k_proj(concept_features)  # [num_concepts, feature_dim]
        V = self.v_proj(concept_features)  # [num_concepts, feature_dim]
        K = K.view(num_concepts, self.num_heads, self.head_dim)
        V = V.view(num_concepts, self.num_heads, self.head_dim)
        
        # Compute attention scores
        # [batch_size, num_heads, head_dim] @ [num_concepts, num_heads, head_dim].T
        # -> [batch_size, num_heads, num_concepts]
        scores = torch.einsum('bhd,chd->bhc', Q.to(dtype), K.to(dtype)) * self.temperature
        attention_scores = F.softmax(scores, dim=-1)
        attention_scores = self.dropout(attention_scores)
        
        # Apply attention to values
        # [batch_size, num_heads, num_concepts] @ [num_concepts, num_heads, head_dim]
        # -> [batch_size, num_heads, head_dim]
        attended = torch.einsum('bhc,chd->bhd', attention_scores, V.to(dtype))
        attended = attended.reshape(batch_size, self.feature_dim)
        
        # Output projection and residual connection
        attended_visual = self.out_proj(attended)
        attended_visual = self.layer_norm(visual_features + self.dropout(attended_visual.to(dtype)))
        
        # Average attention scores across heads for interpretability
        attention_scores_avg = attention_scores.mean(dim=1)  # [batch_size, num_concepts]
        
        return attended_visual, attention_scores_avg


class LoRAManager(nn.Module):
    """Manager for all LoRA modules with anti-forgetting mechanisms."""
    
    def __init__(self, dim: int, rank: int = 16, alpha: float = 32, 
                 dropout: float = 0.1, num_heads: int = 8,
                 anchor_lambda: float = 1.0, orthogonal_lambda: float = 0.1):
        super().__init__()
        self.dim = dim
        self.rank = rank
        self.alpha = alpha
        self.dropout = dropout
        self.anchor_lambda = anchor_lambda
        self.orthogonal_lambda = orthogonal_lambda
        
        # Initialize modules
        self.visual_lora = TaskSpecificVisualLoRA(dim, rank, alpha, dropout)
        self.text_lora = SharedTextLoRA(dim, rank, alpha, dropout)
        self.cross_attention = ConceptCrossAttention(dim, num_heads, dropout)
        
        # Storage for anti-forgetting
        self.anchor_features = {}  # For LoRA parameters
        self.anchors = {}  # For concept features
        self.task_ids = []
    
    def add_task(self, task_id: int):
        """Add a new task."""
        self.visual_lora.add_task_module(task_id)
        if task_id not in self.task_ids:
            self.task_ids.append(task_id)
    
    def forward(self, visual_features: torch.Tensor, concept_features: torch.Tensor,
                task_id: int) -> Dict[str, torch.Tensor]:
        """
        Forward pass through all LoRA modules.
        
        Args:
            visual_features: [batch_size, dim]
            concept_features: [num_concepts, dim]
            task_id: Current task ID
        
        Returns:
            Dictionary with enhanced features and attention scores
        """
        # Apply task-specific visual LoRA
        visual_enhanced = self.visual_lora(visual_features, task_id)
        
        # Apply shared text LoRA
        concept_enhanced = self.text_lora(concept_features)
        
        # Apply cross-modal attention
        attended_visual, attention_scores = self.cross_attention(visual_enhanced, concept_enhanced)
        
        return {
            'visual_features': visual_enhanced,
            'concept_features': concept_enhanced,
            'attended_visual': attended_visual,
            'attention_scores': attention_scores
        }
    
    def store_anchor(self, task_id: int):
        """Store anchor features for a completed task."""
        # Store the current state of visual LoRA parameters as anchor
        task_key = str(task_id)
        if task_key in self.visual_lora.task_modules:
            anchor = {}
            for name, param in self.visual_lora.task_modules[task_key].named_parameters():
                anchor[name] = param.data.clone()
            self.anchor_features[task_key] = anchor
    
    def compute_anchor_loss(self, current_task_id: int) -> torch.Tensor:
        """Compute anchor loss to prevent forgetting."""
        loss = 0.0
        
        # For all previous tasks, compute distance from anchor
        for task_id in self.task_ids:
            if task_id < current_task_id:
                task_key = str(task_id)
                if task_key in self.anchor_features:
                    anchor = self.anchor_features[task_key]
                    current_module = self.visual_lora.task_modules[task_key]
                    
                    for name, param in current_module.named_parameters():
                        if name in anchor:
                            loss += F.mse_loss(param, anchor[name])
        
        return loss * self.anchor_lambda
    
    def compute_orthogonal_loss(self, task_id1: int, task_id2: int) -> torch.Tensor:
        """Compute orthogonal loss between two tasks to separate their specific spaces."""
        loss = 0.0
        
        # Get task1's LoRA matrices
        key1 = str(task_id1)
        if key1 not in self.visual_lora.task_modules:
            return loss
        
        # Get task2's LoRA matrices
        key2 = str(task_id2)
        if key2 not in self.visual_lora.task_modules:
            return loss
        
        # Get LoRA matrices for both tasks
        A1 = self.visual_lora.task_modules[key1].lora_A
        B1 = self.visual_lora.task_modules[key1].lora_B
        A2 = self.visual_lora.task_modules[key2].lora_A
        B2 = self.visual_lora.task_modules[key2].lora_B
        
        # Orthogonal loss: minimize dot product between corresponding matrices
        loss += torch.abs(torch.sum(A1 * A2))
        loss += torch.abs(torch.sum(B1 * B2))
        
        return loss * self.orthogonal_lambda
    
    def save_anchor(self, task_id: int, concept_features: torch.Tensor):
        """Store anchor concept features for a completed task."""
        task_key = str(task_id)
        if task_key not in self.anchors:
            self.anchors[task_key] = {
                'concept_features': concept_features.detach().clone(),
                'task_id': task_id
            }
    
    def get_regularization_loss(self, current_task_id: int) -> torch.Tensor:
        """Get total regularization loss."""
        anchor_loss = self.compute_anchor_loss(current_task_id)
        orthogonal_loss = self.compute_orthogonal_loss(current_task_id)
        return anchor_loss + orthogonal_loss