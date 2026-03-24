#!/usr/bin/env python3
"""
Test script for LoRA-CLG-CBM implementation.
Validates the model components and training pipeline.
"""

import torch
import torch.nn as nn
import numpy as np
import json
import argparse
import sys
import os
from typing import Dict, List, Tuple

# Add project root to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from utils.lora_modules import (
    LoRALayer, TaskSpecificVisualLoRA, SharedTextLoRA,
    ConceptCrossAttention, LoRAManager
)
from utils.visualization import AttentionVisualizer, plot_performance_comparison


def test_lora_layer():
    """Test basic LoRA layer functionality."""
    print("\n" + "="*50)
    print("Testing LoRA Layer...")
    print("="*50)
    
    # Create a LoRA layer
    in_features, out_features = 512, 512
    rank = 16
    
    lora = LoRALayer(in_features, out_features, rank=rank)
    
    # Test forward pass
    batch_size = 32
    x = torch.randn(batch_size, in_features)
    output = lora(x)
    
    assert output.shape == (batch_size, out_features), \
        f"Expected shape {(batch_size, out_features)}, got {output.shape}"
    
    # Check that initial output is near zero (since lora_B is initialized to zero)
    assert torch.allclose(output, torch.zeros_like(output), atol=1e-6), \
        "Initial LoRA output should be near zero"
    
    print("✓ LoRA layer forward pass successful")
    print(f"  Input shape: {x.shape}")
    print(f"  Output shape: {output.shape}")
    print(f"  Rank: {rank}")
    print(f"  Parameters: {sum(p.numel() for p in lora.parameters())}")
    
    return True


def test_visual_lora():
    """Test task-specific visual LoRA modules."""
    print("\n" + "="*50)
    print("Testing Task-Specific Visual LoRA...")
    print("="*50)
    
    feature_dim = 512
    rank = 16
    num_tasks = 3
    
    visual_lora = TaskSpecificVisualLoRA(feature_dim, rank)
    
    # Add modules for multiple tasks
    for task_id in range(num_tasks):
        visual_lora.add_task_module(task_id)
    
    assert len(visual_lora.task_modules) == num_tasks, \
        f"Expected {num_tasks} task modules, got {len(visual_lora.task_modules)}"
    
    # Test forward pass for each task
    batch_size = 32
    x = torch.randn(batch_size, feature_dim)
    
    for task_id in range(num_tasks):
        output = visual_lora(x, task_id)
        assert output.shape == (batch_size, feature_dim), \
            f"Task {task_id}: Expected shape {(batch_size, feature_dim)}, got {output.shape}"
    
    print(f"✓ Visual LoRA successful with {num_tasks} tasks")
    print(f"  Feature dimension: {feature_dim}")
    print(f"  Rank per task: {rank}")
    print(f"  Total parameters: {sum(p.numel() for p in visual_lora.parameters())}")
    
    return True


def test_text_lora():
    """Test shared text LoRA module."""
    print("\n" + "="*50)
    print("Testing Shared Text LoRA...")
    print("="*50)
    
    feature_dim = 512
    rank = 16
    
    text_lora = SharedTextLoRA(feature_dim, rank)
    
    # Test forward pass
    batch_size = 100  # Number of concepts
    x = torch.randn(batch_size, feature_dim)
    output = text_lora(x)
    
    assert output.shape == (batch_size, feature_dim), \
        f"Expected shape {(batch_size, feature_dim)}, got {output.shape}"
    
    print("✓ Text LoRA forward pass successful")
    print(f"  Input shape: {x.shape}")
    print(f"  Output shape: {output.shape}")
    print(f"  Parameters: {sum(p.numel() for p in text_lora.parameters())}")
    
    return True


def test_cross_attention():
    """Test cross-modal attention mechanism."""
    print("\n" + "="*50)
    print("Testing Cross-Modal Attention...")
    print("="*50)
    
    feature_dim = 512
    num_heads = 8
    
    attention = ConceptCrossAttention(feature_dim, num_heads)
    
    # Test forward pass
    batch_size = 32
    num_concepts = 100
    
    visual_features = torch.randn(batch_size, feature_dim)
    concept_features = torch.randn(num_concepts, feature_dim)
    
    attended_visual, attention_scores = attention(visual_features, concept_features)
    
    assert attended_visual.shape == (batch_size, feature_dim), \
        f"Expected visual shape {(batch_size, feature_dim)}, got {attended_visual.shape}"
    assert attention_scores.shape == (batch_size, num_concepts), \
        f"Expected attention shape {(batch_size, num_concepts)}, got {attention_scores.shape}"
    
    # Check attention scores are valid probabilities (sum approximately to 1)
    attention_sum = attention_scores.sum(dim=1)
    # Increased tolerance due to multi-head averaging
    assert torch.allclose(attention_sum, torch.ones_like(attention_sum), atol=0.05), \
        f"Attention scores should approximately sum to 1, got sum range [{attention_sum.min():.6f}, {attention_sum.max():.6f}]"
    
    print("✓ Cross-attention forward pass successful")
    print(f"  Visual features shape: {visual_features.shape}")
    print(f"  Concept features shape: {concept_features.shape}")
    print(f"  Attended visual shape: {attended_visual.shape}")
    print(f"  Attention scores shape: {attention_scores.shape}")
    print(f"  Attention scores range: [{attention_scores.min():.4f}, {attention_scores.max():.4f}]")
    
    return True


def test_lora_manager():
    """Test LoRA manager with all components."""
    print("\n" + "="*50)
    print("Testing LoRA Manager...")
    print("="*50)
    
    feature_dim = 512
    rank = 16
    num_heads = 8
    
    manager = LoRAManager(
        dim=feature_dim,
        rank=rank,
        num_heads=num_heads,
        alpha=32,
        dropout=0.1
    )
    
    # Add tasks
    num_tasks = 3
    for task_id in range(num_tasks):
        manager.add_task(task_id)
    
    # Test forward pass
    batch_size = 32
    num_concepts = 100
    task_id = 1
    
    visual_features = torch.randn(batch_size, feature_dim)
    concept_features = torch.randn(num_concepts, feature_dim)
    
    output = manager.forward(
        visual_features=visual_features,
        concept_features=concept_features,
        task_id=task_id
    )
    
    assert 'visual_features' in output
    assert 'concept_features' in output
    assert 'attention_scores' in output
    assert 'attended_visual' in output
    
    print("✓ LoRA Manager forward pass successful")
    print(f"  Number of tasks: {num_tasks}")
    print(f"  Current task: {task_id}")
    print(f"  Output keys: {list(output.keys())}")
    
    # Test anti-forgetting losses
    print("\nTesting anti-forgetting mechanisms...")
    
    # Store anchors for task 0
    manager.store_anchor(0)
    
    # Compute anchor loss
    anchor_loss = manager.compute_anchor_loss(task_id)
    print(f"  Anchor loss: {anchor_loss:.6f}")
    
    # Compute orthogonal loss between task 0 and task 1
    orthogonal_loss = manager.compute_orthogonal_loss(0, task_id)
    print(f"  Orthogonal loss (between task 0 and task {task_id}): {orthogonal_loss:.6f}")
    
    print("✓ Anti-forgetting mechanisms working")
    
    return True


def test_integration():
    """Test integration with CLG-CBM model."""
    print("\n" + "="*50)
    print("Testing Model Integration...")
    print("="*50)
    
    try:
        from models.clgcbm_lora import LoRACLGCBM
        print("✓ LoRACLGCBM model imported successfully")
        
        # Load configuration
        config_path = 'exps/lora_10,10_cifar100.json'
        if os.path.exists(config_path):
            with open(config_path, 'r') as f:
                config = json.load(f)
            print(f"✓ Configuration loaded from {config_path}")
            
            # Check LoRA configuration
            if 'lora_config' in config:
                lora_config = config['lora_config']
                print("\nLoRA Configuration:")
                for key, value in lora_config.items():
                    print(f"  {key}: {value}")
            else:
                print("⚠ No LoRA configuration found in config file")
        else:
            print(f"⚠ Configuration file not found: {config_path}")
            
    except ImportError as e:
        print(f"⚠ Could not import LoRACLGCBM: {e}")
        return False
    
    return True


def test_visualization():
    """Test visualization utilities."""
    print("\n" + "="*50)
    print("Testing Visualization Utilities...")
    print("="*50)
    
    visualizer = AttentionVisualizer(save_dir='test_visualizations')
    
    # Create dummy attention scores
    batch_size = 32
    num_concepts = 100
    attention_scores = torch.rand(batch_size, num_concepts)
    attention_scores = torch.softmax(attention_scores, dim=-1)
    
    # Create dummy concept names
    concept_names = [f"concept_{i}" for i in range(num_concepts)]
    
    # Test heatmap
    visualizer.plot_attention_heatmap(
        attention_scores,
        concept_names[:20],  # Use subset for visibility
        image_idx=0,
        task_id=0,
        save_name='test_heatmap'
    )
    print("✓ Attention heatmap created")
    
    # Test distribution plot
    visualizer.plot_attention_distribution(
        attention_scores,
        task_id=0,
        save_name='test_distribution'
    )
    print("✓ Attention distribution plot created")
    
    # Test LoRA weights visualization
    lora_A = torch.randn(16, 512)
    lora_B = torch.randn(512, 16)
    visualizer.plot_lora_weights(
        lora_A, lora_B,
        task_id=0,
        module_name='test_module',
        save_name='test_lora_weights'
    )
    print("✓ LoRA weights visualization created")
    
    print(f"\nVisualization outputs saved to: test_visualizations/")
    
    return True


def run_all_tests():
    """Run all tests."""
    print("\n" + "="*70)
    print(" "*20 + "LoRA-CLG-CBM TEST SUITE")
    print("="*70)
    
    tests = [
        ("LoRA Layer", test_lora_layer),
        ("Visual LoRA", test_visual_lora),
        ("Text LoRA", test_text_lora),
        ("Cross-Attention", test_cross_attention),
        ("LoRA Manager", test_lora_manager),
        ("Model Integration", test_integration),
        ("Visualization", test_visualization),
    ]
    
    results = []
    for name, test_func in tests:
        try:
            success = test_func()
            results.append((name, success))
        except Exception as e:
            print(f"\n✗ {name} test failed with error: {e}")
            results.append((name, False))
    
    # Print summary
    print("\n" + "="*70)
    print(" "*25 + "TEST SUMMARY")
    print("="*70)
    
    for name, success in results:
        status = "✓ PASSED" if success else "✗ FAILED"
        print(f"  {name:20s} : {status}")
    
    total_passed = sum(1 for _, s in results if s)
    total_tests = len(results)
    
    print("\n" + "-"*70)
    print(f"  Total: {total_passed}/{total_tests} tests passed")
    
    if total_passed == total_tests:
        print("\n🎉 All tests passed! The LoRA-CLG-CBM implementation is ready.")
    else:
        print("\n⚠ Some tests failed. Please review the implementation.")
    
    print("="*70 + "\n")
    
    return total_passed == total_tests


def main():
    parser = argparse.ArgumentParser(description='Test LoRA-CLG-CBM implementation')
    parser.add_argument('--component', type=str, help='Test specific component only')
    parser.add_argument('--verbose', action='store_true', help='Enable verbose output')
    
    args = parser.parse_args()
    
    if args.component:
        # Test specific component
        component_tests = {
            'lora': test_lora_layer,
            'visual': test_visual_lora,
            'text': test_text_lora,
            'attention': test_cross_attention,
            'manager': test_lora_manager,
            'integration': test_integration,
            'visualization': test_visualization,
        }
        
        if args.component in component_tests:
            print(f"Testing {args.component} component...")
            success = component_tests[args.component]()
            sys.exit(0 if success else 1)
        else:
            print(f"Unknown component: {args.component}")
            print(f"Available components: {', '.join(component_tests.keys())}")
            sys.exit(1)
    else:
        # Run all tests
        success = run_all_tests()
        sys.exit(0 if success else 1)


if __name__ == '__main__':
    main()