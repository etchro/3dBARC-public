"""
Sample usage:
    python figures.py
    
    Generates visualization figures including anatomical regions table and color legend.
"""

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
from matplotlib.table import Table
from model import MODEL_CONFIGS

# Body part mapping with semantic descriptions
BODY_PART_INFO = {
    1: {"name": "pelvis", "description": "Pelvic region"},
    2: {"name": "spine", "description": "Lower spine"},
    3: {"name": "spine_upper", "description": "Upper spine (spine1-3)"},
    4: {"name": "neck", "description": "Neck"},
    5: {"name": "head", "description": "Head"},
    6: {"name": "arm_l", "description": "Left upper arm"},
    7: {"name": "forearm_l", "description": "Left forearm"},
    8: {"name": "hand_l", "description": "Left hand"},
    9: {"name": "arm_r", "description": "Right upper arm"},
    10: {"name": "forearm_r", "description": "Right forearm"},
    11: {"name": "hand_r", "description": "Right hand"},
    12: {"name": "thigh_l", "description": "Left thigh"},
    13: {"name": "calf_l", "description": "Left calf"},
    14: {"name": "foot_l", "description": "Left foot"},
    15: {"name": "thigh_r", "description": "Right thigh"},
    16: {"name": "calf_r", "description": "Right calf"},
    17: {"name": "foot_r", "description": "Right foot"},
}

# Colors matching render.py and model.py
BODY_PART_COLORS = {
    1: [0.7, 0.1, 0.1], 2: [0.1, 0.7, 0.1], 3: [0.2, 0.5, 0.8], 4: [0.9, 0.9, 0.1],
    5: [0.8, 0.2, 0.8], 6: [1.0, 0.4, 0.0], 7: [0.0, 0.8, 0.8], 8: [0.4, 0.0, 0.8],
    9: [0.8, 0.0, 0.4], 10: [0.0, 0.6, 0.0], 11: [0.6, 0.3, 0.0], 12: [0.0, 0.0, 0.8],
    13: [0.8, 0.6, 0.0], 14: [1.0, 0.0, 0.0], 15: [0.0, 0.4, 0.4], 16: [0.6, 0.0, 0.2],
    17: [0.2, 0.6, 0.2],
}


def figure_anatomical_regions_table(output_path="figures/anatomical_regions_table.png"):
    """Generate a compact table figure."""
    fig, ax = plt.subplots()
    fig.patch.set_alpha(0)  # Transparent background
    ax.axis('off')
    ax.patch.set_alpha(0)
    
    # Create table data
    table_data = []
    headers = ['ID', 'Region', 'Description', 'Color']
    
    for body_part_id in sorted(BODY_PART_INFO.keys()):
        info = BODY_PART_INFO[body_part_id]
        table_data.append([
            str(body_part_id),
            info['name'],
            info['description'],
            ''
        ])
    
    # Create table
    table = ax.table(cellText=table_data, colLabels=headers,
                     cellLoc='left', loc='center',
                     colWidths=[0.06, 0.20, 0.50, 0.24])
    
    # Style the table
    table.auto_set_font_size(False)
    table.set_fontsize(7)
    table.scale(1, 1.5)  # Increased vertical scale for more spacing
    
    # Header styling
    for i in range(len(headers)):
        cell = table[(0, i)]
        cell.set_facecolor('#40466e')
        cell.set_text_props(weight='bold', color='white', size=8)
        cell.set_height(0.05)  # Slightly taller header
    
    # Color cells and style rows
    for i, body_part_id in enumerate(sorted(BODY_PART_INFO.keys())):
        row_idx = i + 1
        color = BODY_PART_COLORS[body_part_id]
        
        color_cell = table[(row_idx, 3)]
        color_cell.set_facecolor(color)
        color_cell.set_edgecolor('black')
        color_cell.set_linewidth(0.5)
        
        if i % 2 == 0:
            for j in range(3):
                cell = table[(row_idx, j)]
                cell.set_facecolor('#f0f0f0')
        
        for j in range(len(headers)):
            table[(row_idx, j)].set_height(0.04)  # Increased row height for spacing
            table[(row_idx, j)].set_text_props(size=7)
    
    # Tighten vertical padding
    plt.subplots_adjust(left=0.05, right=0.95, top=0.98, bottom=0.02)
    
    # Save with tight bbox - matplotlib will crop to table
    import os
    os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else '.', exist_ok=True)
    plt.savefig(output_path, dpi=300, bbox_inches='tight', pad_inches=0, transparent=True)
    print(f"Saved figure to {output_path}")
    plt.close()


def figure_color_legend(output_path="figures/color_legend.png"):
    """Generate a compact color legend for combined images."""
    fig, ax = plt.subplots(figsize=(3, 4))
    fig.patch.set_alpha(0)
    ax.axis('off')
    ax.patch.set_alpha(0)
    
    num_items = len(BODY_PART_INFO)
    spacing = 0.055
    total_height = (num_items - 1) * spacing
    start_y = 0.5 + total_height / 2
    
    patch_width = 0.12
    patch_height = 0.025
    text_x = 0.15
    
    y_pos = start_y
    for body_part_id in sorted(BODY_PART_INFO.keys()):
        info = BODY_PART_INFO[body_part_id]
        color = BODY_PART_COLORS[body_part_id]
        
        patch = mpatches.Rectangle((0.02, y_pos - patch_height/2), patch_width, patch_height,
                                   facecolor=color, edgecolor='black', linewidth=0.3)
        ax.add_patch(patch)
        
        ax.text(text_x, y_pos, f"{body_part_id}: {info['name']}", 
                fontsize=7, verticalalignment='center', fontweight='bold', color='black', 
                bbox=dict(boxstyle='round,pad=0.1', facecolor='white', alpha=0.8, edgecolor='none'))
        
        y_pos -= spacing
    
    plt.subplots_adjust(left=0, right=1, top=1, bottom=0)
    
    import os
    os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else '.', exist_ok=True)
    plt.savefig(output_path, dpi=300, bbox_inches='tight', pad_inches=0.1, transparent=True)
    print(f"Saved figure to {output_path}")
    plt.close()


def figure_model_comparison_table(output_path="figures/model_comparison_table.png"):
    """Generate a model comparison table showing different model sizes and their metrics."""
    fig, ax = plt.subplots(figsize=(16, 6))
    fig.patch.set_alpha(0)  # Transparent background
    ax.axis('off')
    ax.patch.set_alpha(0)
    
    # Model comparison data
    model_data = [
        {
            'name': 'tiny',
            'tnet_params': 7817,
            'main_params': 36209,
            'total_params': 44026,
            'accuracy': 88.69,
            'precision': 83.52,
            'recall': 78.27,
            'feasibility': 82.979,
            'iou': 68.13
        },
        {
            'name': 'small',
            'tnet_params': 16713,
            'main_params': 139217,
            'total_params': 155930,
            'accuracy': 88.95,
            'precision': 83.78,
            'recall': 79.69,
            'feasibility': 83.587,
            'iou': 69.96
        },
        {
            'name': 'medium',
            'tnet_params': 53897,
            'main_params': 545681,
            'total_params': 599578,
            'accuracy': 91.29,
            'precision': 86.52,
            'recall': 84.98,
            'feasibility': 87.012,
            'iou': 75.88
        },
        {
            'name': 'large',
            'tnet_params': 210185,
            'main_params': 2160401,
            'total_params': 2370586,
            'accuracy': 91.96,
            'precision': 87.86,
            'recall': 85.13,
            'feasibility': 87.861,
            'iou': 77.04
        }
    ]
    
    # Create table data
    table_data = []
    headers = ['Model', 'T-Net Parameters', 'Main Net Parameters', 'Total Parameters', 
               'Accuracy (%)', 'Precision (%)', 'Recall (%)', 'Feasibility (%)', 'IoU (%)']
    
    for model in model_data:
        table_data.append([
            model['name'].capitalize(),
            f"{model['tnet_params']:,}",
            f"{model['main_params']:,}",
            f"{model['total_params']:,}",
            f"{model['accuracy']:.2f}",
            f"{model['precision']:.2f}",
            f"{model['recall']:.2f}",
            f"{model['feasibility']:.3f}",
            f"{model['iou']:.2f}"
        ])
    
    # Create table
    table = ax.table(cellText=table_data, colLabels=headers,
                     cellLoc='center', loc='center',
                     colWidths=[0.08, 0.12, 0.12, 0.12, 0.10, 0.10, 0.10, 0.12, 0.10])
    
    # Style the table
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1, 2.5)
    
    # Header styling
    for i in range(len(headers)):
        cell = table[(0, i)]
        cell.set_facecolor('#40466e')
        cell.set_text_props(weight='bold', color='white', size=10)
        cell.set_height(0.06)
    
    # Row styling and metric coloring
    for i, model in enumerate(model_data):
        row_idx = i + 1
        
        # Alternating row colors
        if i % 2 == 0:
            for j in range(len(headers)):
                cell = table[(row_idx, j)]
                cell.set_facecolor('#f0f0f0')
        
        # Color metric columns based on values
        # Accuracy column (index 4)
        acc_cell = table[(row_idx, 4)]
        acc_val = model['accuracy']
        if acc_val >= 90:
            acc_cell.set_facecolor('#c8e6c9')
        elif acc_val >= 88:
            acc_cell.set_facecolor('#fff9c4')
        else:
            acc_cell.set_facecolor('#ffcdd2')
        
        # Precision column (index 5)
        prec_cell = table[(row_idx, 5)]
        prec_val = model['precision']
        if prec_val >= 86:
            prec_cell.set_facecolor('#c8e6c9')
        elif prec_val >= 83:
            prec_cell.set_facecolor('#fff9c4')
        else:
            prec_cell.set_facecolor('#ffcdd2')
        
        # Recall column (index 6)
        rec_cell = table[(row_idx, 6)]
        rec_val = model['recall']
        if rec_val >= 84:
            rec_cell.set_facecolor('#c8e6c9')
        elif rec_val >= 78:
            rec_cell.set_facecolor('#fff9c4')
        else:
            rec_cell.set_facecolor('#ffcdd2')
        
        # Feasibility column (index 7)
        feas_cell = table[(row_idx, 7)]
        feas_val = model['feasibility']
        if feas_val >= 87:
            feas_cell.set_facecolor('#c8e6c9')
        elif feas_val >= 83:
            feas_cell.set_facecolor('#fff9c4')
        else:
            feas_cell.set_facecolor('#ffcdd2')
        
        # IoU column (index 8)
        iou_cell = table[(row_idx, 8)]
        iou_val = model['iou']
        if iou_val >= 75:
            iou_cell.set_facecolor('#c8e6c9')
        elif iou_val >= 69:
            iou_cell.set_facecolor('#fff9c4')
        else:
            iou_cell.set_facecolor('#ffcdd2')
        
        # Set row height
        for j in range(len(headers)):
            table[(row_idx, j)].set_height(0.05)
            table[(row_idx, j)].set_text_props(size=9)
    
    # Remove all margins - position axis to fill entire figure
    ax.set_position([0, 0, 1, 1])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    plt.subplots_adjust(left=0, right=1, top=1, bottom=0, wspace=0, hspace=0)
    
    # Draw to get accurate table measurements
    fig.canvas.draw()
    
    # Get table bounding box in figure coordinates (inches)
    bbox_table = table.get_window_extent(renderer=fig.canvas.get_renderer())
    bbox_table = bbox_table.transformed(fig.dpi_scale_trans.inverted())
    
    # Save with the table's exact bounding box - this crops to just the table
    import os
    os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else '.', exist_ok=True)
    plt.savefig(output_path, dpi=400, bbox_inches=bbox_table, pad_inches=0, facecolor='none', edgecolor='none', transparent=True)
    print(f"Saved figure to {output_path}")
    plt.close()


def figure_model_features_table(output_path="figures/model_features_table.png"):
    """Generate a table comparing feature dimensions for each model size."""
    fig, ax = plt.subplots(figsize=(12, 4))
    fig.patch.set_alpha(0)  # Transparent background
    ax.axis('off')
    ax.patch.set_alpha(0)
    
    # Create table data from MODEL_CONFIGS
    table_data = []
    headers = ['Model', 'T-Net Features', 'Main Net Features', 'Feature Dimension']
    
    model_sizes = ['tiny', 'small', 'medium', 'large']
    for model_size in model_sizes:
        config = MODEL_CONFIGS[model_size]
        tnet_dims = config['tnet']
        main_dims = config['main']
        feature_dim = config['feature_dim']
        
        # Format dimensions as strings
        tnet_str = ' → '.join(map(str, tnet_dims))
        main_str = ' → '.join(map(str, main_dims))
        
        table_data.append([
            model_size.capitalize(),
            tnet_str,
            main_str,
            str(feature_dim)
        ])
    
    # Create table
    table = ax.table(cellText=table_data, colLabels=headers,
                     cellLoc='center', loc='center',
                     colWidths=[0.12, 0.35, 0.35, 0.18])
    
    # Style the table
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 2.5)
    
    # Header styling
    for i in range(len(headers)):
        cell = table[(0, i)]
        cell.set_facecolor('#40466e')
        cell.set_text_props(weight='bold', color='white', size=11)
        cell.set_height(0.06)
    
    # Row styling
    for i in range(len(model_sizes)):
        row_idx = i + 1
        
        # Alternating row colors
        if i % 2 == 0:
            for j in range(len(headers)):
                cell = table[(row_idx, j)]
                cell.set_facecolor('#f0f0f0')
        
        # Set row height
        for j in range(len(headers)):
            table[(row_idx, j)].set_height(0.05)
            table[(row_idx, j)].set_text_props(size=10)
    
    # Remove all margins - position axis to fill entire figure
    ax.set_position([0, 0, 1, 1])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    plt.subplots_adjust(left=0, right=1, top=1, bottom=0, wspace=0, hspace=0)
    
    # Draw to get accurate table measurements
    fig.canvas.draw()
    
    # Get table bounding box in figure coordinates (inches)
    bbox_table = table.get_window_extent(renderer=fig.canvas.get_renderer())
    bbox_table = bbox_table.transformed(fig.dpi_scale_trans.inverted())
    
    # Save with the table's exact bounding box - this crops to just the table
    import os
    os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else '.', exist_ok=True)
    plt.savefig(output_path, dpi=400, bbox_inches=bbox_table, pad_inches=0, facecolor='none', edgecolor='none', transparent=True)
    print(f"Saved figure to {output_path}")
    plt.close()


def main():
    """Generate all figures."""
    print("Generating figures...")
    figure_anatomical_regions_table()
    figure_color_legend()
    figure_model_comparison_table()
    figure_model_features_table()
    print("Done!")


if __name__ == "__main__":
    main()

