"""
Sample usage:
    python render.py --model models/source/mixamo/mannequin.glb (--save) (--no-legend) (--model-size tiny) (--rotate-x --before/--after/--test)
    
    Visualizes body part predictions on a GLB model using the trained model.
    Opens an interactive 3D viewer and optionally saves rendered images.
    Use --model-size to automatically select model (tiny/small/medium/large).
    Use --trained-model to specify a custom model file path.
    Use --rotate-x with --before (affects predictions) or --after (visualization only).
    Use --rotate-x --test to test rotational invariance: rotate, infer, rotate back.
"""

import open3d as o3d
import numpy as np
import os
import argparse
import torch
from PIL import Image
from model import Model3dBARC

BODY_PART_COLORS = {
    1: [0.7, 0.1, 0.1], 2: [0.1, 0.7, 0.1], 3: [0.2, 0.5, 0.8], 4: [0.9, 0.9, 0.1],
    5: [0.8, 0.2, 0.8], 6: [1.0, 0.4, 0.0], 7: [0.0, 0.8, 0.8], 8: [0.4, 0.0, 0.8],
    9: [0.8, 0.0, 0.4], 10: [0.0, 0.6, 0.0], 11: [0.6, 0.3, 0.0], 12: [0.0, 0.0, 0.8],
    13: [0.8, 0.6, 0.0], 14: [1.0, 0.0, 0.0], 15: [0.0, 0.4, 0.4], 16: [0.6, 0.0, 0.2],
    17: [0.2, 0.6, 0.2],
}


def normalize_vertices(vertices):
    vertices = np.asarray(vertices, dtype=np.float32)
    centroid = np.mean(vertices, axis=0)
    centered = vertices - centroid
    max_dist = np.max(np.linalg.norm(centered, axis=1))
    if max_dist > 1e-6:
        return (centered / max_dist).astype(np.float32)
    return centered.astype(np.float32)


def crop_to_content(img):
    data = np.array(img)
    alpha = data[:, :, 3] if data.shape[2] == 4 else np.ones((data.shape[0], data.shape[1]))
    rows = np.any(alpha > 0, axis=1)
    cols = np.any(alpha > 0, axis=0)
    if not rows.any() or not cols.any():
        return img
    top, bottom = np.where(rows)[0][[0, -1]]
    left, right = np.where(cols)[0][[0, -1]]
    return img.crop((left, top, right + 1, bottom + 1))


def render_at_angle(mesh, yaw_deg, pitch_deg=0.0, roll_deg=0.0, save_path=None):
    mesh_center = mesh.get_center()
    vis = o3d.visualization.Visualizer()
    vis.create_window(window_name="Predictions", width=800, height=800, visible=False)
    vis.add_geometry(mesh)
    
    opt = vis.get_render_option()
    opt.background_color = np.array([0, 0, 0])
    
    ctr = vis.get_view_control()
    yaw, pitch, roll = np.radians(yaw_deg), np.radians(pitch_deg), np.radians(roll_deg)
    
    cy, sy = np.cos(yaw), np.sin(yaw)
    cp, sp = np.cos(pitch), np.sin(pitch)
    cr, sr = np.cos(roll), np.sin(roll)
    
    rot = np.array([
        [cy * cr - sy * sp * sr, -cy * sr - sy * sp * cr, sy * cp],
        [sy * cr + cy * sp * sr, -sy * sr + cy * sp * cr, -cy * cp],
        [cp * sr, cp * cr, sp]
    ])
    
    front = rot @ np.array([0, 0, -1])
    up = rot @ np.array([0, 1, 0])
    
    ctr.set_lookat(mesh_center)
    ctr.set_front(front)
    ctr.set_up(up)
    ctr.set_zoom(0.7)
    
    vis.poll_events()
    vis.update_renderer()
    
    if save_path:
        temp_path = save_path.replace('.png', '_temp.png')
        vis.capture_screen_image(temp_path, do_render=True)
        img = Image.open(temp_path).convert("RGBA")
        data = np.array(img)
        black_mask = (data[:, :, 0] == 0) & (data[:, :, 1] == 0) & (data[:, :, 2] == 0)
        data[black_mask, 3] = 0
        Image.fromarray(data).save(save_path)
        os.remove(temp_path)
    
    vis.close()
    return save_path


def visualize_predictions(glb_path: str, model_path: str = "trained_model.pth", args=None):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    if not os.path.exists(model_path):
        print(f"Model file not found: {model_path}")
        return
    
    checkpoint = torch.load(model_path, map_location=device)
    if isinstance(checkpoint, dict) and 'state_dict' in checkpoint:
        state_dict = checkpoint['state_dict']
        num_classes = checkpoint.get('num_classes', 17)
        max_points = checkpoint.get('max_points', None)
        model_size = checkpoint.get('model_size', 'medium')  # Default to medium for backward compatibility
    else:
        state_dict = checkpoint
        num_classes = 17
        max_points = None
        model_size = 'medium'
    
    mesh = o3d.io.read_triangle_mesh(glb_path)
    
    # Store original vertices for test mode (rotational invariance testing)
    test_mode = args and hasattr(args, 'test') and args.test and hasattr(args, 'rotate_x') and args.rotate_x
    original_vertices = None
    if test_mode:
        original_vertices = np.asarray(mesh.vertices, dtype=np.float32).copy()
    
    # Determine rotation timing (default to 'before' if rotate_x is set but timing not specified)
    rotate_before = False
    rotate_after = False
    if args and hasattr(args, 'rotate_x') and args.rotate_x and not test_mode:
        if hasattr(args, 'rotate_after') and args.rotate_after:
            rotate_after = True
        elif hasattr(args, 'rotate_before') and args.rotate_before:
            rotate_before = True
        else:
            # Default to 'before' if timing not specified
            rotate_before = True
    
    rotation_matrix = np.array([
        [1, 0, 0],
        [0, 0, -1],
        [0, 1, 0]
    ], dtype=np.float32)
    # Inverse rotation matrix (to rotate back)
    rotation_matrix_inv = np.array([
        [1, 0, 0],
        [0, 0, 1],
        [0, -1, 0]
    ], dtype=np.float32)
    
    # Rotate before inference if requested (or in test mode)
    if rotate_before or test_mode:
        mesh.vertices = o3d.utility.Vector3dVector(
            np.asarray(mesh.vertices) @ rotation_matrix.T
        )
    
    vertices = np.asarray(mesh.vertices, dtype=np.float32)
    n_original = len(vertices)
    
    if max_points is None:
        max_points = n_original
    
    model = Model3dBARC(num_classes=num_classes, model_size=model_size)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()

    normalized = normalize_vertices(vertices)
    
    if n_original >= max_points:
        points_for_model = normalized[:max_points]
    else:
        padding = max_points - n_original
        points_for_model = np.pad(normalized, ((0, padding), (0, 0)), mode='constant', constant_values=0)
    
    points_tensor = torch.from_numpy(points_for_model).unsqueeze(0).to(device)
    
    with torch.no_grad():
        predictions = model(points_tensor)
        pred_labels = torch.argmax(predictions, dim=-1).cpu().numpy()[0]
    
    n_predicted = min(n_original, max_points)
    predicted_labels = pred_labels[:n_predicted].copy()
    if n_original > max_points:
        predicted_labels = np.concatenate([predicted_labels, 
                                         np.full(n_original - max_points, pred_labels[-1], dtype=np.int32)])
    
    vertex_colors = np.zeros((n_original, 3))
    for i, label in enumerate(predicted_labels):
        body_part_id = int(label) + 1
        vertex_colors[i] = BODY_PART_COLORS.get(body_part_id, [0.5, 0.5, 0.5])
    
    # In test mode: rotate mesh back to original orientation
    if test_mode:
        mesh.vertices = o3d.utility.Vector3dVector(original_vertices)
    
    # Rotate after inference if requested (only affects visualization)
    if rotate_after:
        mesh.vertices = o3d.utility.Vector3dVector(
            np.asarray(mesh.vertices) @ rotation_matrix.T
        )
    
    mesh.vertex_colors = o3d.utility.Vector3dVector(vertex_colors)
    print(f"Showing predictions - {len(np.unique(predicted_labels))} unique classes")
    
    os.makedirs("figures/renders", exist_ok=True)
    model_name = os.path.splitext(os.path.basename(glb_path))[0]
    
    if args is not None and args.save:
        combined_path = f"figures/renders/{model_name}.png"
        
        temp_img1_path = f"figures/renders/{model_name}_temp_45.png"
        temp_img2_path = f"figures/renders/{model_name}_temp_135.png"
        
        render_at_angle(mesh, 45.0, -15.0, 0.0, temp_img1_path)
        render_at_angle(mesh, 135.0, -15.0, 0.0, temp_img2_path)
        
        img1 = Image.open(temp_img1_path).convert("RGBA")
        img2 = Image.open(temp_img2_path).convert("RGBA")
        
        os.remove(temp_img1_path)
        os.remove(temp_img2_path)
        
        img1 = crop_to_content(img1)
        img2 = crop_to_content(img2)
        
        padding = 50
        max_height = max(img1.height, img2.height)
        combined_width = img1.width + img2.width + padding * 3
        combined_height = max_height + padding * 2
        
        combined = Image.new("RGBA", (combined_width, combined_height), (0, 0, 0, 0))
        combined.paste(img1, (padding, padding + (max_height - img1.height) // 2))
        combined.paste(img2, (padding + img1.width + padding, padding + (max_height - img2.height) // 2))
        
        if not args.no_legend:
            legend_path = "figures/color_legend.png"
            if os.path.exists(legend_path):
                legend = Image.open(legend_path).convert("RGBA")
                legend_width, legend_height = legend.size
                target_height = min(combined_height // 2, 400)
                scale = target_height / legend_height
                new_width = int(legend_width * scale)
                new_height = int(legend_height * scale)
                legend = legend.resize((new_width, new_height), Image.Resampling.LANCZOS)
                legend_data = np.array(legend)
                text_mask = (legend_data[:, :, 0] < 50) & (legend_data[:, :, 1] < 50) & (legend_data[:, :, 2] < 50) & (legend_data[:, :, 3] > 128)
                legend_data[text_mask, :3] = [0, 0, 0]
                legend_data[text_mask, 3] = 255
                legend = Image.fromarray(legend_data)
                combined.paste(legend, (0, combined_height - new_height), legend)
        
        combined.save(combined_path)
        print(f"Combined image saved to {combined_path}")
    else:
        vis = o3d.visualization.Visualizer()
        vis.create_window(window_name="Predictions", width=1920, height=1080)
        vis.add_geometry(mesh)
        ctr = vis.get_view_control()
        yaw, pitch, roll = np.radians(135.0), np.radians(-15.0), np.radians(0.0)
        cy, sy = np.cos(yaw), np.sin(yaw)
        cp, sp = np.cos(pitch), np.sin(pitch)
        cr, sr = np.cos(roll), np.sin(roll)
        rot = np.array([
            [cy * cr - sy * sp * sr, -cy * sr - sy * sp * cr, sy * cp],
            [sy * cr + cy * sp * sr, -sy * sr + cy * sp * cr, -cy * cp],
            [cp * sr, cp * cr, sp]
        ])
        front = rot @ np.array([0, 0, -1])
        up = rot @ np.array([0, 1, 0])
        mesh_center = mesh.get_center()
        ctr.set_lookat(mesh_center)
        ctr.set_front(front)
        ctr.set_up(up)
        ctr.set_zoom(1.0)
        vis.poll_events()
        vis.update_renderer()
        vis.run()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, required=True, help="Path to GLB model file")
    parser.add_argument("--trained-model", type=str, default=None, help="Path to trained model checkpoint (overrides --model-size)")
    parser.add_argument("--model-size", type=str, choices=['tiny', 'small', 'medium', 'large'], 
                        default='tiny', help="Model size to use (default: tiny). Ignored if --trained-model is specified.")
    parser.add_argument("--save", action="store_true", help="Save rendered images instead of displaying interactively")
    parser.add_argument("--no-legend", action="store_true", help="Don't add color legend to combined image")
    parser.add_argument("--rotate-x", action="store_true", help="Rotate mesh 90 degrees on X-axis")
    parser.add_argument("--before", dest="rotate_before", action="store_true", help="Apply rotation before inference (affects predictions)")
    parser.add_argument("--after", dest="rotate_after", action="store_true", help="Apply rotation after inference (visualization only)")
    parser.add_argument("--test", action="store_true", help="Test rotational invariance: rotate, infer, rotate back (requires --rotate-x)")
    args = parser.parse_args()
    
    if not os.path.exists(args.model):
        print(f"Model file not found: {args.model}")
        return
    
    # Determine which model file to use
    if args.trained_model:
        model_path = args.trained_model
    else:
        # Auto-generate model path based on size
        model_path = f"3dbarc_{args.model_size}.pth"
        if not os.path.exists(model_path):
            # Fallback to default if size-specific doesn't exist
            model_path = "trained_model.pth"
            if os.path.exists(model_path):
                print(f"Warning: {f'3dbarc_{args.model_size}.pth'} not found, using {model_path}")
            else:
                print(f"Error: Model file not found: {model_path}")
                return
    
    visualize_predictions(args.model, model_path, args)


if __name__ == "__main__":
    main()