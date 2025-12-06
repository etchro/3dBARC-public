import numpy as np
from pathlib import Path

def get_vertex_stats(dataset_dir: str = "dataset"):
    dataset_path = Path(dataset_dir)
    points_files = sorted(dataset_path.glob("*_points.npy"))
    
    if not points_files:
        print(f"No *_points.npy files found in {dataset_dir}")
        return
    
    vertex_counts = []
    for points_file in points_files:
        try:
            points = np.load(points_file)
            vertex_count = len(points)
            vertex_counts.append(vertex_count)
        except Exception as e:
            print(f"Error loading {points_file.name}: {e}")
            continue
    
    if not vertex_counts:
        print("No valid point cloud files found")
        return
    
    vertex_counts = np.array(vertex_counts)
    mean_vertices = np.mean(vertex_counts)
    median_vertices = np.median(vertex_counts)
    
    print(f"Dataset statistics:")
    print(f"  Total files: {len(vertex_counts)}")
    print(f"  Mean vertex count: {mean_vertices:.2f}")
    print(f"  Median vertex count: {median_vertices:.2f}")
    print(f"  Min vertex count: {np.min(vertex_counts)}")
    print(f"  Max vertex count: {np.max(vertex_counts)}")

if __name__ == "__main__":
    import sys
    dataset_dir = sys.argv[1] if len(sys.argv) > 1 else "dataset"
    get_vertex_stats(dataset_dir)

