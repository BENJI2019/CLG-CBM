"""
Visualization utilities for LoRA-CLG-CBM.
Provides tools for visualizing attention scores and concept activations.
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Optional, Tuple
import os
from datetime import datetime


class AttentionVisualizer:
    """Visualize cross-modal attention scores between visual and text features."""
    
    def __init__(self, save_dir: str = 'visualizations'):
        """
        Initialize the visualizer.
        
        Args:
            save_dir: Directory to save visualization outputs
        """
        self.save_dir = save_dir
        os.makedirs(save_dir, exist_ok=True)
        
        # Set style for better plots
        plt.style.use('seaborn-v0_8-darkgrid')
        sns.set_palette("husl")
    
    def plot_attention_heatmap(
        self,
        attention_scores: torch.Tensor,
        concept_names: List[str],
        image_idx: Optional[int] = None,
        task_id: Optional[int] = None,
        save_name: Optional[str] = None
    ) -> None:
        """
        Plot attention scores as a heatmap.
        
        Args:
            attention_scores: Attention scores tensor [batch_size, num_concepts] or [num_concepts]
            concept_names: List of concept names
            image_idx: Index of the image in batch (if batch dimension exists)
            task_id: Current task ID for labeling
            save_name: Custom name for saving the figure
        """
        # Handle batch dimension
        if attention_scores.dim() == 2 and image_idx is not None:
            scores = attention_scores[image_idx].cpu().numpy()
        else:
            scores = attention_scores.cpu().numpy()
        
        # Create figure
        fig, ax = plt.subplots(figsize=(12, 8))
        
        # Reshape for better visualization if many concepts
        if len(concept_names) > 50:
            # Reshape into a 2D grid for better visibility
            n_cols = min(20, len(concept_names))
            n_rows = (len(concept_names) + n_cols - 1) // n_cols
            scores_2d = np.zeros((n_rows, n_cols))
            scores_2d.flat[:len(scores)] = scores
            
            # Create heatmap
            sns.heatmap(
                scores_2d,
                cmap='YlOrRd',
                cbar_kws={'label': 'Attention Score'},
                ax=ax,
                vmin=0,
                vmax=1
            )
            ax.set_xlabel('Concept Index (within row)')
            ax.set_ylabel('Concept Row')
        else:
            # Single row heatmap for fewer concepts
            scores_2d = scores.reshape(1, -1)
            sns.heatmap(
                scores_2d,
                cmap='YlOrRd',
                cbar_kws={'label': 'Attention Score'},
                ax=ax,
                xticklabels=concept_names,
                yticklabels=False,
                vmin=0,
                vmax=1
            )
            ax.set_xlabel('Concepts')
            plt.xticks(rotation=45, ha='right')
        
        # Set title
        title = 'Cross-Modal Attention Scores'
        if task_id is not None:
            title += f' (Task {task_id})'
        if image_idx is not None:
            title += f' (Image {image_idx})'
        ax.set_title(title)
        
        plt.tight_layout()
        
        # Save figure
        if save_name is None:
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            save_name = f'attention_heatmap_{timestamp}'
        save_path = os.path.join(self.save_dir, f'{save_name}.png')
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        print(f"Attention heatmap saved to: {save_path}")
    
    def plot_attention_distribution(
        self,
        attention_scores: torch.Tensor,
        task_id: Optional[int] = None,
        save_name: Optional[str] = None
    ) -> None:
        """
        Plot distribution of attention scores.
        
        Args:
            attention_scores: Attention scores tensor [batch_size, num_concepts]
            task_id: Current task ID for labeling
            save_name: Custom name for saving the figure
        """
        scores = attention_scores.cpu().numpy().flatten()
        
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        # Histogram
        axes[0].hist(scores, bins=50, edgecolor='black', alpha=0.7)
        axes[0].set_xlabel('Attention Score')
        axes[0].set_ylabel('Frequency')
        axes[0].set_title('Distribution of Attention Scores')
        axes[0].axvline(scores.mean(), color='red', linestyle='--', label=f'Mean: {scores.mean():.3f}')
        axes[0].axvline(np.median(scores), color='green', linestyle='--', label=f'Median: {np.median(scores):.3f}')
        axes[0].legend()
        
        # Box plot
        parts = axes[1].violinplot([scores], positions=[0], showmeans=True, showmedians=True)
        axes[1].set_xticks([0])
        axes[1].set_xticklabels(['All Concepts'])
        axes[1].set_ylabel('Attention Score')
        axes[1].set_title('Attention Score Distribution (Violin Plot)')
        
        if task_id is not None:
            fig.suptitle(f'Attention Score Analysis (Task {task_id})', fontsize=14)
        
        plt.tight_layout()
        
        # Save figure
        if save_name is None:
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            save_name = f'attention_distribution_{timestamp}'
        save_path = os.path.join(self.save_dir, f'{save_name}.png')
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        print(f"Attention distribution saved to: {save_path}")
    
    def plot_task_evolution(
        self,
        attention_history: Dict[int, torch.Tensor],
        concept_names: List[str],
        selected_concepts: Optional[List[int]] = None,
        save_name: Optional[str] = None
    ) -> None:
        """
        Plot evolution of attention scores across tasks.
        
        Args:
            attention_history: Dictionary mapping task_id to attention scores
            concept_names: List of all concept names
            selected_concepts: Indices of specific concepts to track (default: top-10)
            save_name: Custom name for saving the figure
        """
        if not attention_history:
            print("No attention history to plot")
            return
        
        # Prepare data
        task_ids = sorted(attention_history.keys())
        
        # Select concepts to track
        if selected_concepts is None:
            # Select top-10 concepts with highest average attention
            all_scores = torch.stack(list(attention_history.values())).mean(0)
            selected_concepts = all_scores.topk(10).indices.tolist()
        
        # Extract scores for selected concepts
        evolution_data = []
        for task_id in task_ids:
            scores = attention_history[task_id]
            if scores.dim() == 2:
                scores = scores.mean(0)  # Average over batch
            evolution_data.append(scores[selected_concepts].cpu().numpy())
        
        evolution_data = np.array(evolution_data)
        
        # Create plot
        fig, ax = plt.subplots(figsize=(12, 6))
        
        for i, concept_idx in enumerate(selected_concepts):
            label = concept_names[concept_idx] if concept_idx < len(concept_names) else f'Concept {concept_idx}'
            ax.plot(task_ids, evolution_data[:, i], marker='o', label=label, linewidth=2)
        
        ax.set_xlabel('Task ID')
        ax.set_ylabel('Average Attention Score')
        ax.set_title('Evolution of Attention Scores Across Tasks')
        ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        # Save figure
        if save_name is None:
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            save_name = f'attention_evolution_{timestamp}'
        save_path = os.path.join(self.save_dir, f'{save_name}.png')
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        print(f"Attention evolution saved to: {save_path}")
    
    def plot_lora_weights(
        self,
        lora_A: torch.Tensor,
        lora_B: torch.Tensor,
        task_id: Optional[int] = None,
        module_name: str = 'LoRA',
        save_name: Optional[str] = None
    ) -> None:
        """
        Visualize LoRA weight matrices.
        
        Args:
            lora_A: LoRA down-projection matrix
            lora_B: LoRA up-projection matrix
            task_id: Current task ID
            module_name: Name of the LoRA module
            save_name: Custom name for saving the figure
        """
        A_np = lora_A.cpu().detach().numpy()
        B_np = lora_B.cpu().detach().numpy()
        
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        
        # Plot A matrix
        im1 = axes[0].imshow(A_np, cmap='coolwarm', aspect='auto')
        axes[0].set_title(f'{module_name} - Matrix A\nShape: {A_np.shape}')
        axes[0].set_xlabel('Rank dimension')
        axes[0].set_ylabel('Input dimension')
        plt.colorbar(im1, ax=axes[0])
        
        # Plot B matrix
        im2 = axes[1].imshow(B_np, cmap='coolwarm', aspect='auto')
        axes[1].set_title(f'{module_name} - Matrix B\nShape: {B_np.shape}')
        axes[1].set_xlabel('Output dimension')
        axes[1].set_ylabel('Rank dimension')
        plt.colorbar(im2, ax=axes[1])
        
        # Plot combined effect (B @ A)
        combined = B_np @ A_np
        im3 = axes[2].imshow(combined, cmap='coolwarm', aspect='auto')
        axes[2].set_title(f'{module_name} - Combined (B×A)\nShape: {combined.shape}')
        axes[2].set_xlabel('Input dimension')
        axes[2].set_ylabel('Output dimension')
        plt.colorbar(im3, ax=axes[2])
        
        if task_id is not None:
            fig.suptitle(f'LoRA Weight Visualization (Task {task_id})', fontsize=14)
        
        plt.tight_layout()
        
        # Save figure
        if save_name is None:
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            save_name = f'lora_weights_{module_name}_{timestamp}'
        save_path = os.path.join(self.save_dir, f'{save_name}.png')
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        print(f"LoRA weights visualization saved to: {save_path}")
    
    def create_summary_report(
        self,
        model,
        test_loader,
        task_id: int,
        save_name: Optional[str] = None
    ) -> None:
        """
        Create a comprehensive visualization report.
        
        Args:
            model: The LoRA-CLG-CBM model
            test_loader: DataLoader for test data
            task_id: Current task ID
            save_name: Custom name for the report
        """
        print(f"Creating visualization summary for Task {task_id}...")
        
        # Collect attention scores from a batch
        model.eval()
        with torch.no_grad():
            for batch in test_loader:
                images, labels = batch
                images = images.to(model.device)
                
                # Get model outputs with attention
                outputs = model(images, return_attention=True)
                
                if 'attention_scores' in outputs:
                    attention_scores = outputs['attention_scores']
                    
                    # Create various visualizations
                    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
                    base_name = f'task_{task_id}_{timestamp}'
                    
                    # Plot for first image in batch
                    self.plot_attention_heatmap(
                        attention_scores,
                        model.get_concept_names(),
                        image_idx=0,
                        task_id=task_id,
                        save_name=f'{base_name}_heatmap'
                    )
                    
                    # Plot distribution
                    self.plot_attention_distribution(
                        attention_scores,
                        task_id=task_id,
                        save_name=f'{base_name}_distribution'
                    )
                    
                    print(f"Visualization summary created for Task {task_id}")
                    break
                else:
                    print("Model does not return attention scores")
                    break


def plot_performance_comparison(
    original_results: Dict,
    lora_results: Dict,
    save_path: str = 'visualizations/performance_comparison.png'
) -> None:
    """
    Compare performance between original and LoRA models.
    
    Args:
        original_results: Dictionary with original model results
        lora_results: Dictionary with LoRA model results
        save_path: Path to save the comparison plot
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    # Accuracy comparison
    tasks = range(len(original_results['accuracy']))
    axes[0].plot(tasks, original_results['accuracy'], 
                marker='o', label='Original CLG-CBM', linewidth=2)
    axes[0].plot(tasks, lora_results['accuracy'],
                marker='s', label='LoRA-CLG-CBM', linewidth=2)
    axes[0].set_xlabel('Task ID')
    axes[0].set_ylabel('Accuracy (%)')
    axes[0].set_title('Accuracy Comparison')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # Forgetting comparison (if available)
    if 'forgetting' in original_results and 'forgetting' in lora_results:
        axes[1].plot(tasks[1:], original_results['forgetting'][1:],
                    marker='o', label='Original CLG-CBM', linewidth=2)
        axes[1].plot(tasks[1:], lora_results['forgetting'][1:],
                    marker='s', label='LoRA-CLG-CBM', linewidth=2)
        axes[1].set_xlabel('Task ID')
        axes[1].set_ylabel('Forgetting Rate')
        axes[1].set_title('Forgetting Comparison')
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)
    
    plt.suptitle('CLG-CBM vs LoRA-CLG-CBM Performance Comparison', fontsize=14)
    plt.tight_layout()
    
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"Performance comparison saved to: {save_path}")


# Example usage function
def visualize_model_outputs(model, dataloader, task_id: int, save_dir: str = 'visualizations'):
    """
    Helper function to visualize model outputs during training.
    
    Args:
        model: The LoRA-CLG-CBM model
        dataloader: DataLoader for the data
        task_id: Current task ID
        save_dir: Directory to save visualizations
    """
    visualizer = AttentionVisualizer(save_dir)
    visualizer.create_summary_report(model, dataloader, task_id)