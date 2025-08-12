#!/usr/bin/env python3
"""
Neural Network Loss Landscape Visualization Script
==================================================

This script reads the JSON output from the Go neural network loss landscape
generation program and creates comprehensive visualizations using matplotlib.

Usage:
    python plot_loss_landscape.py [json_file]

If no file is specified, it defaults to 'loss_landscape.json'
"""

import json
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import seaborn as sns
from scipy.interpolate import griddata
import argparse
import os
from typing import Dict, Optional

# Set up plotting style
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

class LossLandscapePlotter:
    """Class for creating loss landscape visualizations from neural network data."""
    
    def __init__(self, json_file: str):
        """
        Initialize the plotter with data from JSON file.
        
        Args:
            json_file: Path to the JSON file containing loss landscape data
        """
        self.data = self.load_data(json_file)
        self.metadata = self.data['metadata']
        self.pc_data = np.array(self.data['data']['projected_weights'])
        self.losses = np.array(self.data['data']['losses'])
        
        # Extract principal components for analysis
        self.pc1 = self.pc_data[:, 0]
        self.pc2 = self.pc_data[:, 1] if self.pc_data.shape[1] > 1 else np.zeros_like(self.pc1)
        
        # Find the minimum loss point (likely the trained model)
        self.min_loss_idx = np.argmin(self.losses)
        self.min_loss = self.losses[self.min_loss_idx]
        self.min_loss_point = self.pc_data[self.min_loss_idx]
        
        print(f"Loaded {len(self.losses)} data points")
        print(f"Loss range: {self.losses.min():.6f} to {self.losses.max():.6f}")
        print(f"Minimum loss at: PC1={self.min_loss_point[0]:.3f}, PC2={self.min_loss_point[1]:.3f}")
        
    def load_data(self, json_file: str) -> Dict:
        """Load and validate JSON data."""
        if not os.path.exists(json_file):
            raise FileNotFoundError(f"JSON file '{json_file}' not found")
            
        with open(json_file, 'r') as f:
            data = json.load(f)
            
        # Validate required fields
        required_fields = ['metadata', 'data']
        for field in required_fields:
            if field not in data:
                raise ValueError(f"Required field '{field}' not found in JSON")
                
        required_data_fields = ['projected_weights', 'losses']
        for field in required_data_fields:
            if field not in data['data']:
                raise ValueError(f"Required data field '{field}' not found in JSON")
                
        return data
    
    def create_custom_colormap(self) -> LinearSegmentedColormap:
        """Create a custom colormap for loss visualization."""
        colors = ['#2E003E', '#3D2352', '#1E88E5', '#00ACC1', '#00E676', '#FFEB3B', '#FF9800', '#F44336', '#FFFFFF']
        n_bins = 256
        return LinearSegmentedColormap.from_list('loss_landscape', colors, N=n_bins)
    
    def plot_scatter_2d(self, ax: plt.Axes, title: str = "2D Loss Landscape - Scatter Plot") -> None:
        """Create a 2D scatter plot of the loss landscape."""
        scatter = ax.scatter(self.pc1, self.pc2, c=self.losses, 
                           s=50, alpha=0.7, cmap=self.create_custom_colormap(),
                           edgecolors='black', linewidth=0.5)
        
        # Highlight the minimum loss point
        ax.scatter(self.min_loss_point[0], self.min_loss_point[1], 
                  c='red', s=200, marker='*', edgecolors='black', linewidth=2,
                  label=f'Min Loss ({self.min_loss:.4f})', zorder=5)
        
        ax.set_xlabel(f'PC1 ({self.metadata["explained_variance"][0]:.1%} variance)')
        ax.set_ylabel(f'PC2 ({self.metadata["explained_variance"][1]:.1%} variance)')
        ax.set_title(title)
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        return scatter
    
    def plot_contour_2d(self, ax: plt.Axes, title: str = "2D Loss Landscape - Contour Plot", 
                       grid_resolution: int = 100) -> None:
        """Create a 2D contour plot of the loss landscape."""
        # Create grid for interpolation
        xi = np.linspace(self.pc1.min(), self.pc1.max(), grid_resolution)
        yi = np.linspace(self.pc2.min(), self.pc2.max(), grid_resolution)
        xi, yi = np.meshgrid(xi, yi)
        
        # Interpolate loss values onto grid
        zi = griddata((self.pc1, self.pc2), self.losses, (xi, yi), method='cubic', fill_value=np.nan)
        
        # Create contour plot
        levels = np.linspace(self.losses.min(), self.losses.max(), 20)
        contour_filled = ax.contourf(xi, yi, zi, levels=levels, cmap=self.create_custom_colormap(), alpha=0.8)
        contour_lines = ax.contour(xi, yi, zi, levels=levels[::2], colors='black', alpha=0.3, linewidths=0.5)
        
        # Add contour labels
        ax.clabel(contour_lines, inline=True, fontsize=8, fmt='%.3f')
        
        # Highlight minimum loss point
        ax.scatter(self.min_loss_point[0], self.min_loss_point[1], 
                  c='red', s=200, marker='*', edgecolors='white', linewidth=2,
                  label=f'Min Loss ({self.min_loss:.4f})', zorder=5)
        
        ax.set_xlabel(f'PC1 ({self.metadata["explained_variance"][0]:.1%} variance)')
        ax.set_ylabel(f'PC2 ({self.metadata["explained_variance"][1]:.1%} variance)')
        ax.set_title(title)
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        return contour_filled
    
    def plot_3d_surface(self, ax: plt.Axes, title: str = "3D Loss Landscape", 
                       grid_resolution: int = 50) -> None:
        """Create a 3D surface plot of the loss landscape."""
        # Create coarser grid for 3D visualization (performance)
        xi = np.linspace(self.pc1.min(), self.pc1.max(), grid_resolution)
        yi = np.linspace(self.pc2.min(), self.pc2.max(), grid_resolution)
        xi, yi = np.meshgrid(xi, yi)
        
        # Interpolate loss values
        zi = griddata((self.pc1, self.pc2), self.losses, (xi, yi), method='linear', fill_value=np.nan)
        
        # Create 3D surface
        surface = ax.plot_surface(xi, yi, zi, cmap=self.create_custom_colormap(), 
                                 alpha=0.9, antialiased=True, shade=True)
        
        # Add scatter points for actual data
        ax.scatter(self.pc1, self.pc2, self.losses, c=self.losses, 
                  s=20, alpha=0.6, cmap=self.create_custom_colormap())
        
        # Highlight minimum loss point
        ax.scatter(self.min_loss_point[0], self.min_loss_point[1], self.min_loss,
                  c='red', s=100, marker='*', edgecolors='white', linewidth=1)
        
        ax.set_xlabel(f'PC1 ({self.metadata["explained_variance"][0]:.1%} variance)')
        ax.set_ylabel(f'PC2 ({self.metadata["explained_variance"][1]:.1%} variance)')
        ax.set_zlabel('Loss')
        ax.set_title(title)
        
        # Improve viewing angle
        ax.view_init(elev=30, azim=45)
        
        return surface
    
    def plot_loss_distribution(self, ax: plt.Axes, title: str = "Loss Distribution") -> None:
        """Plot the distribution of loss values."""
        ax.hist(self.losses, bins=50, density=True, alpha=0.7, color='skyblue', edgecolor='black')
        
        # Add statistical markers
        mean_loss = np.mean(self.losses)
        median_loss = np.median(self.losses)
        
        ax.axvline(self.min_loss, color='red', linestyle='--', linewidth=2, label=f'Min: {self.min_loss:.4f}')
        ax.axvline(mean_loss, color='green', linestyle='--', linewidth=2, label=f'Mean: {mean_loss:.4f}')
        ax.axvline(median_loss, color='orange', linestyle='--', linewidth=2, label=f'Median: {median_loss:.4f}')
        
        ax.set_xlabel('Loss Value')
        ax.set_ylabel('Density')
        ax.set_title(title)
        ax.legend()
        ax.grid(True, alpha=0.3)
    
    def plot_pca_analysis(self, ax: plt.Axes, title: str = "PCA Explained Variance") -> None:
        """Plot PCA explained variance analysis."""
        if 'explained_variance' not in self.metadata:
            ax.text(0.5, 0.5, 'No PCA variance data available', ha='center', va='center', transform=ax.transAxes)
            return
            
        explained_var = self.metadata['explained_variance']
        total_var = sum(explained_var)
        explained_var_ratio = [v/total_var for v in explained_var]
        
        # Create bar plot
        pc_labels = [f'PC{i+1}' for i in range(len(explained_var))]
        bars = ax.bar(pc_labels, explained_var_ratio, alpha=0.7, color='lightcoral', edgecolor='black')
        
        # Add percentage labels on bars
        for bar, ratio in zip(bars, explained_var_ratio):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                   f'{ratio:.1%}', ha='center', va='bottom', fontweight='bold')
        
        # Add cumulative variance line
        cumulative = np.cumsum(explained_var_ratio)
        ax2 = ax.twinx()
        ax2.plot(pc_labels, cumulative, 'ro-', linewidth=2, markersize=8, color='darkred')
        ax2.set_ylabel('Cumulative Explained Variance', color='darkred')
        ax2.tick_params(axis='y', labelcolor='darkred')
        
        ax.set_xlabel('Principal Component')
        ax.set_ylabel('Explained Variance Ratio')
        ax.set_title(title)
        ax.grid(True, alpha=0.3)
        ax.set_ylim(0, max(explained_var_ratio) * 1.2)
    
    def plot_loss_vs_distance(self, ax: plt.Axes, title: str = "Loss vs Distance from Optimum") -> None:
        """Plot loss as a function of distance from the minimum loss point."""
        distances = np.sqrt((self.pc1 - self.min_loss_point[0])**2 + 
                           (self.pc2 - self.min_loss_point[1])**2)
        
        scatter = ax.scatter(distances, self.losses, c=self.losses, alpha=0.6, 
                           cmap=self.create_custom_colormap(), s=30, edgecolors='black', linewidth=0.5)
        
        # Highlight minimum point
        ax.scatter(0, self.min_loss, c='red', s=100, marker='*', 
                  edgecolors='white', linewidth=2, zorder=5)
        
        # Add trend line
        z = np.polyfit(distances, self.losses, 2)  # Quadratic fit
        p = np.poly1d(z)
        x_trend = np.linspace(distances.min(), distances.max(), 100)
        ax.plot(x_trend, p(x_trend), "r--", alpha=0.8, linewidth=2, label='Quadratic Fit')
        
        ax.set_xlabel('Distance from Optimum (PC space)')
        ax.set_ylabel('Loss')
        ax.set_title(title)
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        return scatter
    
    def create_summary_info(self, ax: plt.Axes) -> None:
        """Create a text summary of the analysis."""
        ax.axis('off')
        
        # Calculate statistics
        loss_std = np.std(self.losses)
        loss_range = self.losses.max() - self.losses.min()
        
        # Network info
        topology = self.metadata.get('network_topology', 'Unknown')
        weight_count = self.metadata.get('weight_count', 'Unknown')
        num_points = self.metadata.get('num_points', len(self.losses))
        
        # PCA info
        explained_var = self.metadata.get('explained_variance', [])
        total_explained = sum(explained_var[:2]) if len(explained_var) >= 2 else 0
        
        summary_text = f"""
        LOSS LANDSCAPE ANALYSIS SUMMARY
        ={'='*35}
        
        Network Architecture: {topology}
        Total Parameters: {weight_count:,}
        
        Dataset Information:
        • Number of sampled points: {num_points:,}
        • Perturbation scale: {self.metadata.get('perturbation_scale', 'Unknown')}
        
        Loss Statistics:
        • Minimum loss: {self.min_loss:.6f}
        • Maximum loss: {self.losses.max():.6f}
        • Mean loss: {np.mean(self.losses):.6f}
        • Standard deviation: {loss_std:.6f}
        • Loss range: {loss_range:.6f}
        
        PCA Analysis:
        • PC1 + PC2 explained variance: {total_explained:.1%}
        • PC1 variance: {explained_var[0]/sum(explained_var):.1%} (λ={explained_var[0]:.4f})
        • PC2 variance: {explained_var[1]/sum(explained_var):.1%} (λ={explained_var[1]:.4f})
        
        Landscape Characteristics:
        • Loss smoothness: {'High' if loss_std/np.mean(self.losses) < 0.1 else 'Moderate' if loss_std/np.mean(self.losses) < 0.5 else 'Low'}
        • Convexity indicator: {loss_range/self.min_loss:.2f}
        """
        
        ax.text(0.05, 0.95, summary_text, transform=ax.transAxes, fontsize=10,
                verticalalignment='top', fontfamily='monospace',
                bbox=dict(boxstyle='round', facecolor='lightgray', alpha=0.8))
    
    def create_comprehensive_plot(self, save_path: Optional[str] = None, dpi: int = 300) -> None:
        """Create a comprehensive visualization with multiple subplots."""
        fig = plt.figure(figsize=(20, 16))
        fig.suptitle(f'Neural Network Loss Landscape Analysis\n'
                    f'Architecture: {self.metadata.get("network_topology", "Unknown")} | '
                    f'Parameters: {self.metadata.get("weight_count", "Unknown"):,}', 
                    fontsize=16, fontweight='bold')
        
        # Create subplots with custom layout
        gs = fig.add_gridspec(4, 4, hspace=0.3, wspace=0.3)
        
        # Large 2D scatter plot
        ax1 = fig.add_subplot(gs[0:2, 0:2])
        scatter = self.plot_scatter_2d(ax1, "2D Loss Landscape (Scatter)")
        plt.colorbar(scatter, ax=ax1, shrink=0.8, label='Loss')
        
        # Large 2D contour plot
        ax2 = fig.add_subplot(gs[0:2, 2:4])
        contour = self.plot_contour_2d(ax2, "2D Loss Landscape (Contour)")
        plt.colorbar(contour, ax=ax2, shrink=0.8, label='Loss')
        
        # 3D surface plot
        ax3 = fig.add_subplot(gs[2, 0:2], projection='3d')
        surface = self.plot_3d_surface(ax3, "3D Loss Surface")
        
        # Loss distribution
        ax4 = fig.add_subplot(gs[2, 2])
        self.plot_loss_distribution(ax4, "Loss Distribution")
        
        # PCA analysis
        ax5 = fig.add_subplot(gs[2, 3])
        self.plot_pca_analysis(ax5, "PCA Explained Variance")
        
        # Loss vs distance
        ax6 = fig.add_subplot(gs[3, 0:2])
        loss_dist_scatter = self.plot_loss_vs_distance(ax6, "Loss vs Distance from Optimum")
        plt.colorbar(loss_dist_scatter, ax=ax6, shrink=0.6, label='Loss')
        
        # Summary information
        ax7 = fig.add_subplot(gs[3, 2:4])
        self.create_summary_info(ax7)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=dpi, bbox_inches='tight', facecolor='white')
            print(f"Comprehensive plot saved to: {save_path}")
        
        plt.show()
    
    def create_3d_only_plot(self, save_path: Optional[str] = None, dpi: int = 300) -> None:
        """Create a standalone 3D visualization."""
        fig = plt.figure(figsize=(12, 9))
        ax = fig.add_subplot(111, projection='3d')
        
        surface = self.plot_3d_surface(ax, f"3D Loss Landscape\n{self.metadata.get('network_topology', 'Unknown')} Architecture")
        
        # Add colorbar
        fig.colorbar(surface, ax=ax, shrink=0.6, aspect=20, label='Loss')
        
        if save_path:
            plt.savefig(save_path, dpi=dpi, bbox_inches='tight', facecolor='white')
            print(f"3D plot saved to: {save_path}")
        
        plt.show()
    
    def create_interactive_analysis(self) -> None:
        """Create an interactive analysis with multiple separate figures."""
        print("Creating interactive loss landscape analysis...")
        
        # 1. 2D Analysis
        fig1, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 12))
        fig1.suptitle('2D Loss Landscape Analysis', fontsize=14, fontweight='bold')
        
        scatter = self.plot_scatter_2d(ax1, "Scatter Plot")
        plt.colorbar(scatter, ax=ax1, label='Loss')
        
        contour = self.plot_contour_2d(ax2, "Contour Plot")
        plt.colorbar(contour, ax=ax2, label='Loss')
        
        self.plot_loss_distribution(ax3, "Loss Distribution")
        loss_dist_scatter = self.plot_loss_vs_distance(ax4, "Loss vs Distance from Optimum")
        plt.colorbar(loss_dist_scatter, ax=ax4, label='Loss')
        
        plt.tight_layout()
        plt.show()
        
        # 2. 3D Visualization
        self.create_3d_only_plot()
        
        # 3. Statistical Analysis
        fig3, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        fig3.suptitle('Statistical Analysis', fontsize=14, fontweight='bold')
        
        self.plot_pca_analysis(ax1, "PCA Explained Variance")
        self.create_summary_info(ax2)
        
        plt.tight_layout()
        plt.show()


def main():
    """Main function to run the loss landscape visualization."""
    parser = argparse.ArgumentParser(description="Visualize neural network loss landscape from JSON data")
    parser.add_argument('json_file', nargs='?', default='loss_landscape.json',
                       help='Path to JSON file containing loss landscape data (default: loss_landscape.json)')
    parser.add_argument('--output', '-o', help='Output file path for saving plots (optional)')
    parser.add_argument('--format', choices=['comprehensive', '3d', 'interactive'], default='comprehensive',
                       help='Type of visualization to create (default: comprehensive)')
    parser.add_argument('--dpi', type=int, default=300, help='DPI for saved plots (default: 300)')
    
    args = parser.parse_args()
    
    try:
        # Create plotter instance
        plotter = LossLandscapePlotter(args.json_file)
        
        # Create visualizations based on format
        if args.format == 'comprehensive':
            output_path = args.output or 'loss_landscape_comprehensive.png'
            plotter.create_comprehensive_plot(output_path, args.dpi)
        elif args.format == '3d':
            output_path = args.output or 'loss_landscape_3d.png'
            plotter.create_3d_only_plot(output_path, args.dpi)
        elif args.format == 'interactive':
            plotter.create_interactive_analysis()
        
        print("Visualization complete!")
        
    except FileNotFoundError as e:
        print(f"Error: {e}")
        print("Make sure to run the Go program first to generate loss_landscape.json")
    except Exception as e:
        print(f"An error occurred: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()