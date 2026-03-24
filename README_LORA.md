# LoRA-Enhanced CLG-CBM Implementation

## Overview

This implementation integrates Low-Rank Adaptation (LoRA) with Cross-Modal Attention into the CLG-CBM (Language-Guided Concept Bottleneck Models) framework for interpretable continual learning.

### Key Features

1. **Task-Specific Visual LoRA**: Each task has its own visual LoRA module to capture task-specific visual adaptations
2. **Shared Text LoRA**: A global shared LoRA module for concept text features
3. **Cross-Modal Attention**: Attention mechanism between visual and concept features in low-rank space
4. **Anti-Forgetting Mechanisms**: 
   - Anchor loss to prevent concept drift
   - Orthogonal regularization to separate task-specific spaces

## File Structure

```
CLG-CBM/
├── models/
│   └── clgcbm_lora.py          # LoRA-enhanced CLG-CBM model
├── utils/
│   ├── lora_modules.py         # LoRA module implementations
│   ├── visualization.py        # Visualization utilities for attention
│   └── factory.py              # Updated to support LoRA model
├── exps/
│   └── lora_10,10_cifar100.json # LoRA experiment configuration
├── train_lora.py               # Training script
├── test_lora.py                # Test suite
└── docs/                       # Documentation files
```

## Quick Start

### 1. Test the Implementation

Run the test suite to verify all components are working:

```bash
python test_lora.py
```

To test specific components:

```bash
python test_lora.py --component lora       # Test LoRA layer
python test_lora.py --component visual     # Test visual LoRA
python test_lora.py --component attention  # Test cross-attention
```

### 2. Train LoRA-CLG-CBM

#### Single Model Training

Train the LoRA-enhanced model:

```bash
python train_lora.py --config exps/lora_10,10_cifar100.json
```

#### Comparison Experiment

Run both original and LoRA models for comparison:

```bash
python train_lora.py --compare --config exps/lora_10,10_cifar100.json
```

### 3. Original Training Script

You can still use the original training script:

```bash
python main.py --config exps/10,10_cifar100.json  # Original CLG-CBM
```

## Configuration

The LoRA configuration is specified in the experiment JSON file:

```json
{
    "model_name": "lora_clgcbm",
    "lora_config": {
        "rank": 16,                    # LoRA rank (low-rank dimension)
        "alpha": 32,                   # LoRA scaling factor
        "dropout": 0.1,                # Dropout rate
        "visual_lora": true,           # Enable visual LoRA
        "text_lora": true,             # Enable text LoRA
        "cross_attention": true,       # Enable cross-modal attention
        "num_heads": 8,                # Number of attention heads
        "anchor_lambda": 1.0,          # Weight for anchor loss
        "orthogonal_lambda": 0.1,      # Weight for orthogonal loss
        "attention_temperature": 0.07  # Temperature for attention
    }
}
```

## Key Parameters

### LoRA Parameters
- **rank**: Dimension of the low-rank matrices (default: 16)
- **alpha**: Scaling factor for LoRA updates (default: 32)
- **dropout**: Dropout rate for regularization (default: 0.1)

### Anti-Forgetting Parameters
- **anchor_lambda**: Weight for anchor distillation loss (default: 1.0)
- **orthogonal_lambda**: Weight for orthogonal regularization (default: 0.1)

### Attention Parameters
- **num_heads**: Number of attention heads for cross-modal attention (default: 8)
- **attention_temperature**: Temperature scaling for attention scores (default: 0.07)

## Visualization

The implementation includes visualization utilities for analyzing attention patterns:

```python
from utils.visualization import AttentionVisualizer

# Create visualizer
visualizer = AttentionVisualizer(save_dir='visualizations')

# During training, visualize attention
visualizer.create_summary_report(model, test_loader, task_id=0)
```

Generated visualizations include:
- Attention heatmaps showing concept activation patterns
- Attention score distributions
- LoRA weight matrix visualizations
- Task evolution plots

## Mathematical Formulation

### Visual LoRA (Task-Specific)
For task t, visual features are adapted as:
```
v'_t = v + ΔW_v^t · v
ΔW_v^t = B_v^t · A_v^t
```

### Text LoRA (Shared)
Concept features are adapted globally:
```
c' = c + ΔW_c · c
ΔW_c = B_c · A_c (shared across all tasks)
```

### Cross-Modal Attention
```
Attention(v', c') = softmax((Q_v · K_c^T) / √d) · V_c
Q_v = W_Q · v'
K_c = W_K · c'
V_c = W_V · c'
```

### Loss Function
```
L_total = L_ce + λ_anchor · L_anchor + λ_ortho · L_ortho
```

Where:
- L_ce: Cross-entropy classification loss
- L_anchor: Anchor distillation loss for anti-forgetting
- L_ortho: Orthogonal regularization for task separation

## Performance Notes

### Memory Efficiency
- LoRA reduces trainable parameters by ~95% compared to full fine-tuning
- Only low-rank matrices (A and B) are stored per task
- CLIP backbone remains frozen

### Computational Efficiency
- Cross-modal attention adds minimal overhead
- Parallel processing of visual and text LoRA
- Efficient batched attention computation

## Experiments

### CIFAR-100 (10 tasks, 10 classes each)
- Base configuration: `exps/10,10_cifar100.json`
- LoRA configuration: `exps/lora_10,10_cifar100.json`

### Other Datasets
Similar configurations can be created for:
- CUB-200
- Cars-196
- Flowers-102
- Food-101
- TinyImageNet

## Troubleshooting

### Out of Memory
- Reduce batch size in configuration
- Decrease LoRA rank
- Reduce number of attention heads

### Poor Performance
- Increase LoRA rank for more capacity
- Tune anchor_lambda and orthogonal_lambda
- Adjust learning rate and epochs

### Visualization Issues
- Ensure matplotlib is properly installed
- Check save directory permissions
- Reduce number of concepts for clearer heatmaps

## Citation

If you use this LoRA-enhanced CLG-CBM implementation, please cite:

```bibtex
@inproceedings{clgcbm2025,
  title={Language-Guided Continual Learning of Compositional Concept Bottleneck Models},
  author={...},
  booktitle={CVPR},
  year={2025}
}
```

## Contact

For questions or issues with the LoRA implementation, please open an issue on the repository.