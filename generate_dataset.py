"""
Sample usage:
    python generate_dataset.py models/baserigged (--output dataset) (--overwrite) (--cleanup)
"""

import pygltflib
import numpy as np
import os
import argparse
from pathlib import Path

BODY_PART_MAP = {
    "pelvis": 1, "spine": 2, "spine1": 3, "spine2": 3, "spine3": 3,
    "neck": 4, "head": 5,
    "arm_l": 6, "forearm_l": 7, "hand_l": 8,
    "arm_r": 9, "forearm_r": 10, "hand_r": 11,
    "thigh_l": 12, "calf_l": 13, "foot_l": 14,
    "thigh_r": 15, "calf_r": 16, "foot_r": 17,
}


def get_body_part_from_joint_name(joint_name):
    """Map joint name to body part ID."""
    if not joint_name:
        return None
    clean_name = joint_name.split(":")[-1].lower() if ":" in joint_name else joint_name.lower()
    if clean_name in BODY_PART_MAP:
        return BODY_PART_MAP[clean_name]
    for key in sorted(BODY_PART_MAP.keys(), key=len, reverse=True):
        if clean_name.endswith(key):
            return BODY_PART_MAP[key]
    return None


def load_gltf_positions(gltf_model):
    """Load vertex positions from glTF."""
    positions_list = []
    for mesh_data in gltf_model.meshes:
        for primitive in mesh_data.primitives:
            if hasattr(primitive.attributes, 'POSITION'):
                pos_accessor = gltf_model.accessors[primitive.attributes.POSITION]
                pos_buffer_view = gltf_model.bufferViews[pos_accessor.bufferView]
                pos_buffer = gltf_model.buffers[pos_buffer_view.buffer]
                pos_data = gltf_model.get_data_from_buffer_uri(pos_buffer.uri)
                start = pos_buffer_view.byteOffset + pos_accessor.byteOffset
                count = pos_accessor.count
                raw = pos_data[start:start + count * 12]
                arr = np.frombuffer(raw, dtype=np.float32).reshape(-1, 3)
                positions_list.append(arr)
    if positions_list:
        return np.vstack(positions_list)
    return None


def normalize_vertices(vertices):
    """Normalize: center and scale to unit sphere.
    
    Centers the point cloud (subtracts centroid) and scales so the furthest
    point from center is at distance 1.0, placing all points within a unit sphere.
    """
    vertices = np.asarray(vertices, dtype=np.float32)
    centroid = np.mean(vertices, axis=0)
    centered = vertices - centroid
    max_dist = np.max(np.linalg.norm(centered, axis=1))
    if max_dist > 1e-6:
        return (centered / max_dist).astype(np.float32)
    return centered.astype(np.float32)


def cleanup_dataset(output_dir):
    """Delete all *_points.npy and *_labels.npy files, keeping class_map.json."""
    output_path = Path(output_dir)
    if not output_path.exists():
        print(f"Directory not found: {output_dir}")
        return
    
    if not output_path.is_dir():
        print(f"Path is not a directory: {output_dir}")
        return
    
    deleted_points = 0
    deleted_labels = 0
    
    print(f"=== Cleaning up dataset directory: {output_dir} ===")
    
    # Find and delete all *_points.npy files
    points_files = list(output_path.glob("*_points.npy"))
    for points_file in points_files:
        try:
            points_file.unlink()
            print(f"  Deleted: {points_file.name}")
            deleted_points += 1
        except Exception as e:
            print(f"  ERROR deleting {points_file.name}: {e}")
    
    # Find and delete all *_labels.npy files
    labels_files = list(output_path.glob("*_labels.npy"))
    for labels_file in labels_files:
        try:
            labels_file.unlink()
            print(f"  Deleted: {labels_file.name}")
            deleted_labels += 1
        except Exception as e:
            print(f"  ERROR deleting {labels_file.name}: {e}")
    
    # Check if class_map.json exists and mention it
    class_map_path = output_path / "class_map.json"
    if class_map_path.exists():
        print(f"  Kept: class_map.json")
    
    print(f"\n=== Cleanup complete: {deleted_points} points files, {deleted_labels} labels files deleted ===")


def process_glb(glb_path, output_dir="dataset", overwrite=False):
    """Process GLB and save normalized points + labels."""
    print(f"\nProcessing: {os.path.basename(glb_path)}")
    
    gltf = pygltflib.GLTF2().load(glb_path)
    positions = load_gltf_positions(gltf)
    if positions is None:
        print(f"  ERROR: Could not load vertex positions")
        return False
    
    print(f"  Loaded {len(positions)} vertices")
    
    # Get joint names
    joint_names = []
    if gltf.skins and gltf.skins[0].joints:
        for joint_idx in gltf.skins[0].joints:
            if joint_idx < len(gltf.nodes):
                joint_names.append(gltf.nodes[joint_idx].name or f"Joint_{joint_idx}")
    
    # Extract joint weights
    all_vertex_joints, all_vertex_weights = [], []
    for mesh_data in gltf.meshes:
        for primitive in mesh_data.primitives:
            if hasattr(primitive.attributes, 'JOINTS_0') and hasattr(primitive.attributes, 'WEIGHTS_0'):
                joints_accessor = gltf.accessors[primitive.attributes.JOINTS_0]
                joints_buffer_view = gltf.bufferViews[joints_accessor.bufferView]
                joints_buffer = gltf.buffers[joints_buffer_view.buffer]
                joints_data = gltf.get_data_from_buffer_uri(joints_buffer.uri)
                joints_start = joints_buffer_view.byteOffset + joints_accessor.byteOffset
                
                if joints_accessor.componentType == 5121:  # UNSIGNED_BYTE
                    joints_length = joints_accessor.count * 4
                    joints_array = np.frombuffer(joints_data[joints_start:joints_start + joints_length], dtype=np.uint8).reshape(-1, 4)
                else:
                    joints_length = joints_accessor.count * 8
                    joints_array = np.frombuffer(joints_data[joints_start:joints_start + joints_length], dtype=np.uint16).reshape(-1, 4)
                
                weights_accessor = gltf.accessors[primitive.attributes.WEIGHTS_0]
                weights_buffer_view = gltf.bufferViews[weights_accessor.bufferView]
                weights_buffer = gltf.buffers[weights_buffer_view.buffer]
                weights_data = gltf.get_data_from_buffer_uri(weights_buffer.uri)
                weights_start = weights_buffer_view.byteOffset + weights_accessor.byteOffset
                weights_length = weights_accessor.count * 16
                weights_raw = weights_data[weights_start:weights_start + weights_length]
                weights_array = np.frombuffer(weights_raw, dtype=np.float32).reshape(-1, 4)
                
                all_vertex_joints.append(joints_array)
                all_vertex_weights.append(weights_array)
    
    if not all_vertex_joints:
        print(f"  ERROR: No joint weight data found")
        return False
    
    vertex_joints = np.vstack(all_vertex_joints)
    vertex_weights = np.vstack(all_vertex_weights)
    
    if len(vertex_joints) != len(positions):
        min_len = min(len(positions), len(vertex_joints))
        positions = positions[:min_len]
        vertex_joints = vertex_joints[:min_len]
        vertex_weights = vertex_weights[:min_len]
    
    # Assign body parts
    vertex_labels = np.zeros(len(positions), dtype=np.int32)
    for i in range(len(positions)):
        max_weight_idx = np.argmax(vertex_weights[i])
        joint_idx = vertex_joints[i][max_weight_idx]
        if joint_idx < len(joint_names) and vertex_weights[i][max_weight_idx] > 0:
            body_part = get_body_part_from_joint_name(joint_names[joint_idx])
            if body_part:
                vertex_labels[i] = body_part - 1  # 0-indexed
    
    # Normalize and save (PCA alignment removed to preserve rotation diversity)
    normalized_positions = normalize_vertices(positions)
    
    os.makedirs(output_dir, exist_ok=True)
    base_name = os.path.splitext(os.path.basename(glb_path))[0]
    points_path = os.path.join(output_dir, f"{base_name}_points.npy")
    labels_path = os.path.join(output_dir, f"{base_name}_labels.npy")
    
    if not overwrite and (os.path.exists(points_path) or os.path.exists(labels_path)):
        print(f"  Skipping (files exist, use --overwrite)")
        return False
    
    np.save(points_path, normalized_positions)
    np.save(labels_path, vertex_labels)
    print(f"  Saved: {points_path}, {labels_path}")
    return True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=str, nargs="?", help="Folder containing GLB files (optional if --cleanup)")
    parser.add_argument("--output", type=str, default="dataset", help="Output directory")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing files")
    parser.add_argument("--cleanup", action="store_true", help="Delete all *_points.npy and *_labels.npy files (keeps class_map.json)")
    args = parser.parse_args()
    
    if args.cleanup:
        cleanup_dataset(args.output)
        return
    
    # Generate mode: process GLB files
    if not args.folder:
        print("Error: folder argument required when not using --cleanup")
        parser.print_help()
        return
    
    folder = Path(args.folder)
    if not folder.exists():
        print(f"Error: Folder not found: {args.folder}")
        return
    
    glb_files = sorted(folder.glob("*.glb"))
    if not glb_files:
        print(f"Error: No GLB files found in {args.folder}")
        return
    
    print(f"Found {len(glb_files)} GLB file(s)")
    successful = sum(1 for glb_file in glb_files if process_glb(str(glb_file), args.output, args.overwrite))
    print(f"\nComplete: {successful}/{len(glb_files)} successful")


if __name__ == "__main__":
    main()