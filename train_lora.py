#!/usr/bin/env python3
"""
Training script for LoRA-enhanced CLG-CBM.
Supports both original CLG-CBM and LoRA-enhanced versions.
"""

import json
import argparse
import os
import sys
import logging
import numpy as np
from trainer import train


def main():
    args = setup_parser().parse_args()
    
    # Load configuration
    param = load_json(args.config)
    
    # Convert args to dict and merge with json params
    args_dict = vars(args)
    args_dict.update(param)
    
    # Handle nested lora_config parameters for model_name=lora_clgcbm
    if args_dict.get('model_name') == 'lora_clgcbm' and 'lora_config' in args_dict:
        lora_config = args_dict['lora_config']
        # Override top-level args with lora_config values if not explicitly set via command line
        if not getattr(args, 'lora_rank', None):
            args_dict['lora_rank'] = lora_config.get('rank', 16)
        if not getattr(args, 'lora_alpha', None):
            args_dict['lora_alpha'] = lora_config.get('alpha', 32)
        if not getattr(args, 'anchor_lambda', None):
            args_dict['anchor_lambda'] = lora_config.get('anchor_lambda', 1.0)
        if not getattr(args, 'orthogonal_lambda', None):
            args_dict['orthogonal_lambda'] = lora_config.get('orthogonal_lambda', 0.1)
    
    # Add experiment tracking
    if args.compare:
        # Run both original and LoRA models for comparison
        print("="*80)
        print("Running comparison experiment: Original vs LoRA-enhanced CLG-CBM")
        print("="*80)
        
        # Run original model
        print("\n" + "="*40)
        print("Training Original CLG-CBM")
        print("="*40)
        original_config = args_dict.copy()
        original_config['model_name'] = 'playground'
        original_config['prefix'] = 'original-' + original_config.get('prefix', 'continual-CLIP')
        train(original_config)
        
        # Run LoRA model
        print("\n" + "="*40)
        print("Training LoRA-Enhanced CLG-CBM")
        print("="*40)
        lora_config = args_dict.copy()
        lora_config['model_name'] = 'lora_clgcbm'
        lora_config['prefix'] = 'lora-' + lora_config.get('prefix', 'continual-CLIP')
        train(lora_config)
        
        print("\n" + "="*80)
        print("Comparison experiment completed!")
        print("Check logs/ directory for detailed results")
        print("="*80)
    else:
        # Run single model based on config
        model_type = args_dict.get('model_name', 'playground')
        print(f"\nTraining {model_type} model with configuration: {args.config}")
        train(args_dict)


def load_json(settings_path):
    """Load JSON configuration file."""
    with open(settings_path) as data_file:
        param = json.load(data_file)
    return param


def setup_parser():
    """Set up command line argument parser."""
    parser = argparse.ArgumentParser(
        description='Train CLG-CBM with optional LoRA enhancement for continual learning.'
    )
    
    # Configuration file
    parser.add_argument(
        '--config', 
        type=str, 
        default='exps/lora_10,10_cifar100.json',
        help='JSON file with experiment settings'
    )
    
    # Comparison mode
    parser.add_argument(
        '--compare',
        action='store_true',
        help='Run both original and LoRA models for comparison'
    )
    
    # Override parameters
    parser.add_argument(
        '--device',
        type=str,
        nargs='+',
        help='GPU device(s) to use (e.g., 0 1 2)'
    )
    
    parser.add_argument(
        '--seed',
        type=int,
        nargs='+',
        help='Random seed(s) for reproducibility'
    )
    
    parser.add_argument(
        '--epochs',
        type=int,
        help='Number of training epochs per task'
    )
    
    parser.add_argument(
        '--batch_size',
        type=int,
        help='Batch size for training'
    )
    
    # LoRA-specific parameters
    parser.add_argument(
        '--lora_rank',
        type=int,
        help='LoRA rank (low-rank dimension)'
    )
    
    parser.add_argument(
        '--lora_alpha',
        type=float,
        help='LoRA alpha (scaling factor)'
    )
    
    parser.add_argument(
        '--anchor_lambda',
        type=float,
        help='Weight for anchor loss (anti-forgetting)'
    )
    
    parser.add_argument(
        '--orthogonal_lambda',
        type=float,
        help='Weight for orthogonal loss (task separation)'
    )
    
    return parser


if __name__ == '__main__':
    main()