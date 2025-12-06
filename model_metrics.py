import torch
import numpy as np
import os
import matplotlib.pyplot as plt
from collections import defaultdict
from sklearn.metrics import confusion_matrix
import seaborn as sns


def get_class_name(class_id):
    """Get class name from class ID (0-indexed)."""
    class_names = {
        0: "pelvis", 1: "spine", 2: "spine_upper", 3: "neck", 4: "head",
        5: "arm_l", 6: "forearm_l", 7: "hand_l",
        8: "arm_r", 9: "forearm_r", 10: "hand_r",
        11: "thigh_l", 12: "calf_l", 13: "foot_l",
        14: "thigh_r", 15: "calf_r", 16: "foot_r",
    }
    return class_names.get(class_id, f"class_{class_id}")


def compute_iou(y_pred_classes, y_true, num_classes):
    """Compute Intersection over Union (IoU) for each class, ignoring padding."""
    mask = (y_true != -1)
    y_true_safe = torch.clamp(y_true, min=0).long()
    
    ious = []
    for cls in range(num_classes):
        pred_cls = (y_pred_classes == cls) & mask
        true_cls = (y_true_safe == cls) & mask
        
        intersection = (pred_cls & true_cls).sum().float()
        union = (pred_cls | true_cls).sum().float()
        
        if union > 0:
            iou = intersection / union
            ious.append(iou.item())
        else:
            ious.append(0.0)
    
    return ious


def compute_validation_metrics(model, val_loader, val_dataset, device, num_classes, verbose=False):
    """Compute and visualize validation metrics."""
    model.eval()
    
    all_preds = []
    all_labels = []
    first_example_pred = None
    first_example_label = None
    first_example_processed = False
    
    total_correct = 0
    total_valid = 0
    
    with torch.no_grad():
        for batch_idx, (points_batch, labels_batch) in enumerate(val_loader):
            points_batch = points_batch.to(device)
            labels_batch = labels_batch.to(device)
            
            pred = model(points_batch)
            pred_classes = torch.argmax(pred, dim=-1)
            
            # Store first example for per-class analysis
            if not first_example_processed:
                first_example_pred = pred_classes[0].cpu().numpy()
                first_example_label = labels_batch[0].cpu().numpy()
                first_example_processed = True
            
            # Accumulate for overall accuracy
            mask = (labels_batch != -1)
            labels_safe = torch.clamp(labels_batch, min=0).long()
            correct = (pred_classes == labels_safe) & mask
            total_correct += correct.sum().item()
            total_valid += mask.sum().item()
            
            # Store all predictions and labels for IoU computation
            for i in range(points_batch.size(0)):
                mask_i = mask[i]
                all_preds.append(pred_classes[i][mask_i].cpu().numpy())
                all_labels.append(labels_safe[i][mask_i].cpu().numpy())
    
    overall_accuracy = total_correct / total_valid if total_valid > 0 else 0.0
    print(f"\nOverall Accuracy: {overall_accuracy:.4f} ({total_correct}/{total_valid})")
    
    all_preds_flat = np.concatenate(all_preds)
    all_labels_flat = np.concatenate(all_labels)
    
    per_class_precision = []
    for cls in range(num_classes):
        pred_cls = (all_preds_flat == cls)
        true_cls = (all_labels_flat == cls)
        predicted_count = pred_cls.sum()
        correct_count = (pred_cls & true_cls).sum()
        per_class_precision.append(correct_count / predicted_count if predicted_count > 0 else 0.0)
    
    per_class_recall_all = []
    for cls in range(num_classes):
        pred_cls = (all_preds_flat == cls)
        true_cls = (all_labels_flat == cls)
        true_count = true_cls.sum()
        correct_count = (pred_cls & true_cls).sum()
        per_class_recall_all.append(correct_count / true_count if true_count > 0 else 0.0)
    
    valid_precisions = [p for p in per_class_precision if p > 0]
    overall_precision = np.mean(valid_precisions) if len(valid_precisions) > 0 else 0.0
    print(f"Overall Precision (Macro-Avg): {overall_precision:.4f} ({len(valid_precisions)} classes)")
    
    valid_recalls = [r for r in per_class_recall_all if r > 0]
    overall_recall = np.mean(valid_recalls) if len(valid_recalls) > 0 else 0.0
    print(f"Overall Recall (Macro-Avg): {overall_recall:.4f} ({len(valid_recalls)} classes)")
    
    # Per-class accuracy for first validation example
    mask_first = (first_example_label != -1)
    first_example_label_safe = np.clip(first_example_label, 0, num_classes - 1)
    
    per_class_correct = defaultdict(int)
    per_class_total = defaultdict(int)
    
    for cls in range(num_classes):
        cls_mask = (first_example_label_safe == cls) & mask_first
        per_class_total[cls] = cls_mask.sum()
        if per_class_total[cls] > 0:
            per_class_correct[cls] = ((first_example_pred == cls) & cls_mask).sum()
    
    per_class_accuracy = {}
    for cls in range(num_classes):
        if per_class_total[cls] > 0:
            per_class_accuracy[cls] = per_class_correct[cls] / per_class_total[cls]
        else:
            per_class_accuracy[cls] = None  # Class not present in first example
    
    if verbose:
        print("\nPer-Class Accuracy (First Validation Example):")
        for cls in range(num_classes):
            cls_name = get_class_name(cls)
            if per_class_accuracy[cls] is not None:
                print(f"  {cls_name:15s} (class {cls:2d}): {per_class_accuracy[cls]:.4f} ({per_class_correct[cls]}/{per_class_total[cls]})")
            else:
                print(f"  {cls_name:15s} (class {cls:2d}): N/A (class not present in first example)")

        print("\nPer-Class Precision (All Validation Examples):")
        for cls in range(num_classes):
            cls_name = get_class_name(cls)
            pred_count = (all_preds_flat == cls).sum()
            if pred_count > 0:
                correct_count = ((all_preds_flat == cls) & (all_labels_flat == cls)).sum()
                print(f"  {cls_name:15s} (class {cls:2d}): {per_class_precision[cls]:.4f} ({correct_count}/{pred_count})")
            else:
                print(f"  {cls_name:15s} (class {cls:2d}): N/A (no predictions for this class)")

        print("\nPer-Class Recall (All Validation Examples):")
        for cls in range(num_classes):
            cls_name = get_class_name(cls)
            true_count = (all_labels_flat == cls).sum()
            if true_count > 0:
                correct_count = ((all_preds_flat == cls) & (all_labels_flat == cls)).sum()
                print(f"  {cls_name:15s} (class {cls:2d}): {per_class_recall_all[cls]:.4f} ({correct_count}/{true_count})")
            else:
                print(f"  {cls_name:15s} (class {cls:2d}): N/A (no true instances of this class)")
    
    per_class_accuracy_all = []
    for cls in range(num_classes):
        # Per-class accuracy: "What percentage of points that should be class i are class i?"
        # This is the same as Recall: TP / (TP + FN)
        true_cls = (all_labels_flat == cls)
        true_count = true_cls.sum()
        correct_count = ((all_preds_flat == cls) & true_cls).sum()  # TP
        per_class_accuracy_all.append(correct_count / true_count if true_count > 0 else 0.0)
    
    per_class_precision_first = []
    for cls in range(num_classes):
        pred_cls = (first_example_pred == cls) & mask_first
        if pred_cls.sum() > 0:
            correct = ((first_example_pred == cls) & (first_example_label_safe == cls) & mask_first).sum()
            per_class_precision_first.append(correct / pred_cls.sum())
        else:
            per_class_precision_first.append(None)
    
    per_class_recall_first = []
    for cls in range(num_classes):
        true_cls = (first_example_label_safe == cls) & mask_first
        if true_cls.sum() > 0:
            correct = ((first_example_pred == cls) & (first_example_label_safe == cls) & mask_first).sum()
            per_class_recall_first.append(correct / true_cls.sum())
        else:
            per_class_recall_first.append(None)
    
    per_class_iou_first = []
    for cls in range(num_classes):
        pred_cls = (first_example_pred == cls) & mask_first
        true_cls = (first_example_label_safe == cls) & mask_first
        intersection = (pred_cls & true_cls).sum()
        union = (pred_cls | true_cls).sum()
        per_class_iou_first.append(intersection / union if union > 0 else None)
    
    per_class_iou_all = []
    for cls in range(num_classes):
        pred_cls = (all_preds_flat == cls)
        true_cls = (all_labels_flat == cls)
        intersection = (pred_cls & true_cls).sum()
        union = (pred_cls | true_cls).sum()
        per_class_iou_all.append(intersection / union if union > 0 else 0.0)
    
    mean_iou = np.mean(per_class_iou_all)
    print(f"\nMean IoU: {mean_iou:.4f}")
    if verbose:
        print("\nPer-Class IoU (All Validation Examples):")
        for cls in range(num_classes):
            cls_name = get_class_name(cls)
            print(f"  {cls_name:15s} (class {cls:2d}): {per_class_iou_all[cls]:.4f}")
    
    os.makedirs("figures/training", exist_ok=True)
    
    # Figure 1: Per-class metrics table
    fig, ax = plt.subplots(figsize=(12, 8))
    ax.axis('off')
    
    table_data = []
    headers = ['Class ID', 'Class Name', 'IoU', 'Precision', 'Recall']
    
    for cls in range(num_classes):
        cls_name = get_class_name(cls)
        
        # IoU
        iou_str = f"{per_class_iou_all[cls]:.4f}"
        
        # Precision
        if per_class_precision[cls] > 0:
            prec_str = f"{per_class_precision[cls]:.4f}"
        else:
            prec_str = "N/A"
        
        # Recall
        if per_class_recall_all[cls] > 0:
            rec_str = f"{per_class_recall_all[cls]:.4f}"
        else:
            rec_str = "N/A"
        
        table_data.append([
            str(cls),
            cls_name,
            iou_str,
            prec_str,
            rec_str
        ])
    
    table = ax.table(cellText=table_data, colLabels=headers,
                     cellLoc='left', loc='center',
                     colWidths=[0.10, 0.25, 0.20, 0.20, 0.20])
    
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1, 2)
    
    # Header styling
    for i in range(len(headers)):
        cell = table[(0, i)]
        cell.set_facecolor('#40466e')
        cell.set_text_props(weight='bold', color='white', size=10)
    
    # Row styling
    for i in range(num_classes):
        row_idx = i + 1
        if i % 2 == 0:
            for j in range(len(headers)):
                cell = table[(row_idx, j)]
                cell.set_facecolor('#f0f0f0')
        
        # Color IoU column based on value
        iou_cell = table[(row_idx, 2)]
        iou_val = per_class_iou_all[i]
        if iou_val >= 0.7:
            iou_cell.set_facecolor('#c8e6c9')
        elif iou_val >= 0.5:
            iou_cell.set_facecolor('#fff9c4')
        else:
            iou_cell.set_facecolor('#ffcdd2')
        
        # Color precision column based on value
        prec_cell = table[(row_idx, 3)]
        prec_val = per_class_precision[i]
        if prec_val > 0:
            if prec_val >= 0.8:
                prec_cell.set_facecolor('#c8e6c9')
            elif prec_val >= 0.6:
                prec_cell.set_facecolor('#fff9c4')
            else:
                prec_cell.set_facecolor('#ffcdd2')
        else:
            prec_cell.set_facecolor('#e0e0e0')
        
        # Color recall column based on value
        rec_cell = table[(row_idx, 4)]
        rec_val = per_class_recall_all[i]
        if rec_val > 0:
            if rec_val >= 0.8:
                rec_cell.set_facecolor('#c8e6c9')
            elif rec_val >= 0.6:
                rec_cell.set_facecolor('#fff9c4')
            else:
                rec_cell.set_facecolor('#ffcdd2')
        else:
            rec_cell.set_facecolor('#e0e0e0')
    
    plt.title('Per-Class Metrics', fontsize=14, fontweight='bold', pad=20)
    plt.tight_layout()
    plt.savefig("figures/training/per_class_metrics.png", dpi=300, bbox_inches='tight')
    print(f"Saved: per_class_metrics.png")
    plt.close()
    
    # Figure 2: Per-class accuracy bar chart
    fig, ax = plt.subplots(figsize=(12, 6))
    classes = list(range(num_classes))
    class_names_list = [get_class_name(cls) for cls in classes]
    accuracies = [per_class_accuracy_all[cls] if per_class_accuracy_all[cls] > 0 else 0.0 for cls in classes]
    
    bars = ax.bar(range(len(classes)), accuracies, color='steelblue', edgecolor='black', linewidth=1)
    
    # Color bars based on accuracy
    for i, (bar, acc) in enumerate(zip(bars, accuracies)):
        if per_class_accuracy_all[i] > 0:
            if acc >= 0.8:
                bar.set_color('#4caf50')
            elif acc >= 0.6:
                bar.set_color('#ffc107')
            else:
                bar.set_color('#f44336')
        else:
            bar.set_color('#cccccc')
            bar.set_alpha(0.5)
    
    ax.set_xlabel('Class', fontsize=12, fontweight='bold')
    ax.set_ylabel('Accuracy', fontsize=12, fontweight='bold')
    ax.set_title('Per-Class Accuracy (All Validation Examples)', fontsize=14, fontweight='bold')
    ax.set_xticks(range(len(classes)))
    ax.set_xticklabels([f"{cls}\n{name}" for cls, name in zip(classes, class_names_list)], 
                       rotation=45, ha='right', fontsize=9)
    ax.set_ylim([0, 1.05])
    ax.grid(axis='y', alpha=0.3, linestyle='--')
    ax.axhline(y=overall_accuracy, color='red', linestyle='--', linewidth=2, 
               label=f'Overall Accuracy: {overall_accuracy:.4f}')
    ax.axhline(y=overall_precision, color='blue', linestyle='--', linewidth=2, 
               label=f'Overall Precision: {overall_precision:.4f}')
    ax.axhline(y=overall_recall, color='green', linestyle='--', linewidth=2, 
               label=f'Overall Recall: {overall_recall:.4f}')
    ax.legend()
    
    # Add value labels on bars
    for i, (bar, acc) in enumerate(zip(bars, accuracies)):
        height = bar.get_height()
        if per_class_accuracy_all[i] > 0:
            ax.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                    f'{acc:.3f}', ha='center', va='bottom', fontsize=8)
        else:
            ax.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                    'N/A', ha='center', va='bottom', fontsize=8)
    
    plt.tight_layout()
    plt.savefig("figures/training/per_class_accuracy_bar.png", dpi=300, bbox_inches='tight')
    print(f"Saved: per_class_accuracy_bar.png")
    plt.close()
    
    # Figure 3: Per-class IoU bar chart
    fig, ax = plt.subplots(figsize=(12, 6))
    classes = list(range(num_classes))
    class_names_list = [get_class_name(cls) for cls in classes]
    ious = per_class_iou_all
    
    bars = ax.bar(range(len(classes)), ious, color='steelblue', edgecolor='black', linewidth=1)
    
    # Color bars based on IoU
    for i, (bar, iou) in enumerate(zip(bars, ious)):
        if iou >= 0.7:
            bar.set_color('#4caf50')
        elif iou >= 0.5:
            bar.set_color('#ffc107')
        else:
            bar.set_color('#f44336')
    
    ax.set_xlabel('Class', fontsize=12, fontweight='bold')
    ax.set_ylabel('IoU', fontsize=12, fontweight='bold')
    ax.set_title(f'Per-Class IoU (All Validation Examples, Mean IoU: {mean_iou:.4f})', 
                 fontsize=14, fontweight='bold')
    ax.set_xticks(range(len(classes)))
    ax.set_xticklabels([f"{cls}\n{name}" for cls, name in zip(classes, class_names_list)], 
                       rotation=45, ha='right', fontsize=9)
    ax.set_ylim([0, 1.05])
    ax.grid(axis='y', alpha=0.3, linestyle='--')
    ax.axhline(y=mean_iou, color='red', linestyle='--', linewidth=2, 
               label=f'Mean IoU: {mean_iou:.4f}')
    ax.axhline(y=overall_precision, color='blue', linestyle='--', linewidth=2, 
               label=f'Overall Precision: {overall_precision:.4f}')
    ax.axhline(y=overall_recall, color='green', linestyle='--', linewidth=2, 
               label=f'Overall Recall: {overall_recall:.4f}')
    ax.legend()
    
    # Add value labels on bars
    for i, (bar, iou) in enumerate(zip(bars, ious)):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                f'{iou:.3f}', ha='center', va='bottom', fontsize=8)
    
    plt.tight_layout()
    plt.savefig("figures/training/per_class_iou_bar.png", dpi=300, bbox_inches='tight')
    print(f"Saved: per_class_iou_bar.png")
    plt.close()
    
    # Figure 4: Metrics summary table
    fig, ax = plt.subplots(figsize=(18, 10))
    ax.axis('off')
    
    table_data = []
    headers = ['Class ID', 'Class Name', 'Acc (1st)', 'Prec (1st)', 'Rec (1st)', 'IoU (1st)', 
               'Acc (All)', 'Prec (All)', 'Rec (All)', 'IoU (All)']
    
    for cls in range(num_classes):
        cls_name = get_class_name(cls)
        
        # First validation example metrics
        acc_1st_str = f"{per_class_accuracy[cls]:.4f}" if per_class_accuracy[cls] is not None else "N/A"
        prec_1st_str = f"{per_class_precision_first[cls]:.4f}" if per_class_precision_first[cls] is not None else "N/A"
        rec_1st_str = f"{per_class_recall_first[cls]:.4f}" if per_class_recall_first[cls] is not None else "N/A"
        iou_1st_str = f"{per_class_iou_first[cls]:.4f}" if per_class_iou_first[cls] is not None else "N/A"
        
        # All validation examples metrics
        acc_all_str = f"{per_class_accuracy_all[cls]:.4f}" if per_class_accuracy_all[cls] > 0 else "N/A"
        prec_all_str = f"{per_class_precision[cls]:.4f}" if per_class_precision[cls] > 0 else "N/A"
        rec_all_str = f"{per_class_recall_all[cls]:.4f}" if per_class_recall_all[cls] > 0 else "N/A"
        iou_all_str = f"{per_class_iou_all[cls]:.4f}"
        
        table_data.append([str(cls), cls_name, acc_1st_str, prec_1st_str, rec_1st_str, iou_1st_str,
                           acc_all_str, prec_all_str, rec_all_str, iou_all_str])
    
    table = ax.table(cellText=table_data, colLabels=headers,
                     cellLoc='left', loc='center',
                     colWidths=[0.05, 0.15, 0.09, 0.09, 0.09, 0.09, 0.09, 0.09, 0.09, 0.09])
    
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1, 1.8)
    
    # Header styling
    for i in range(len(headers)):
        cell = table[(0, i)]
        cell.set_facecolor('#40466e')
        cell.set_text_props(weight='bold', color='white', size=10)
    
    # Row styling
    for i in range(len(table_data)):
        row_idx = i + 1
        if i % 2 == 0:
            for j in range(len(headers)):
                cell = table[(row_idx, j)]
                cell.set_facecolor('#f0f0f0')
    
    plt.title('Validation Metrics Summary', fontsize=16, fontweight='bold', pad=20)
    plt.tight_layout()
    plt.savefig("figures/training/metrics_summary_table.png", dpi=300, bbox_inches='tight')
    print(f"Saved: metrics_summary_table.png")
    plt.close()
    
    # Figure 5: Confusion Matrix (Counts)
    cm = confusion_matrix(all_labels_flat, all_preds_flat, labels=list(range(num_classes)))
    
    fig, ax = plt.subplots(figsize=(12, 10))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax, 
                xticklabels=[get_class_name(i) for i in range(num_classes)],
                yticklabels=[get_class_name(i) for i in range(num_classes)],
                cbar_kws={'label': 'Count'})
    ax.set_xlabel('Predicted Class', fontsize=12, fontweight='bold')
    ax.set_ylabel('True Class', fontsize=12, fontweight='bold')
    ax.set_title('Confusion Matrix (Raw Counts)', fontsize=14, fontweight='bold')
    ax.tick_params(axis='x', rotation=45, labelsize=8)
    ax.tick_params(axis='y', rotation=0, labelsize=8)
    plt.tight_layout()
    plt.savefig("figures/training/confusion_matrix_counts.png", dpi=300, bbox_inches='tight')
    print(f"Saved: confusion_matrix_counts.png")
    plt.close()
    
    # Figure 6: Confusion Matrix (Normalized)
    cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    cm_normalized = np.nan_to_num(cm_normalized)  # Replace NaN with 0
    
    fig, ax = plt.subplots(figsize=(12, 10))
    sns.heatmap(cm_normalized, annot=True, fmt='.2f', cmap='Blues', ax=ax,
                xticklabels=[get_class_name(i) for i in range(num_classes)],
                yticklabels=[get_class_name(i) for i in range(num_classes)],
                cbar_kws={'label': 'Percentage'})
    ax.set_xlabel('Predicted Class', fontsize=12, fontweight='bold')
    ax.set_ylabel('True Class', fontsize=12, fontweight='bold')
    ax.set_title('Confusion Matrix (Normalized)', fontsize=14, fontweight='bold')
    ax.tick_params(axis='x', rotation=45, labelsize=8)
    ax.tick_params(axis='y', rotation=0, labelsize=8)
    plt.tight_layout()
    plt.savefig("figures/training/confusion_matrix_normalized.png", dpi=300, bbox_inches='tight')
    print(f"Saved: confusion_matrix_normalized.png")
    plt.close()
    print("\n=== Metrics computation complete ===")

