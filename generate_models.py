"""
Sample usage:
    blender --background --python generate_models.py (--cleanup)
"""

import bpy, os, random, sys

# ======================
# CONFIG
# ======================
N = 9  # Number of variations to generate for each input model
INPUT_GLB_PATHS = [
    "models/baserigged/f_realistic_001.glb",
    "models/baserigged/f_warrior_001.glb",
    "models/baserigged/f_witch_001.glb",
    "models/baserigged/m_farmer_001.glb",
    "models/baserigged/m_realistic_001.glb",
    "models/baserigged/m_realistic_seg_001.glb",
    "models/baserigged/m_stylized_001.glb",
    "models/baserigged/m_ww2_001.glb",
    "models/baserigged/m_zombie_001.glb",
    "models/baserigged/f_chara_001.glb",
    "models/baserigged/m_manbun_001.glb",
    "models/baserigged/m_glasses_001.glb",
    "models/baserigged/n_pumpkin_001.glb",
    "models/baserigged/m_bo_001.glb",
    "models/baserigged/f_tatoo_001.glb",
    "models/baserigged/m_levi_001.glb",
    "models/baserigged/f_blonde_001.glb",
    "models/baserigged/f_girl_001.glb",
    "models/baserigged/m_skier_001.glb",
    "models/baserigged/m_ps1_001.glb",
]
OUT_DIR = "models/baserigged"  # relative path
DECIMATE_MIN, DECIMATE_MAX = 0.3, 0.95
TARGET_VERTEX_COUNT = 10000  # Target vertex count for all models (prevents huge variations)
TARGET_TOLERANCE = 0.2  # Allow ±20% variation from target
SCALE_RANGE = (0.8, 1.2)  # Random scale range (80% to 120% of original size)
random.seed(3)
os.makedirs(OUT_DIR, exist_ok=True)


# ======================
# UTIL
# ======================

def clean_scene():
    bpy.ops.wm.read_homefile(use_empty=True)

def load_rigged_glb(glb_path):
    """Load a GLB file with rigged mesh and armature."""
    if not os.path.exists(glb_path):
        raise FileNotFoundError(f"GLB file not found: {glb_path}")
    
    bpy.ops.import_scene.gltf(filepath=glb_path)
    
    # Find mesh and armature
    mesh_obj = next((obj for obj in bpy.context.selected_objects if obj.type == 'MESH'), None)
    armature_obj = next((obj for obj in bpy.context.selected_objects if obj.type == 'ARMATURE'), None)
    
    if not mesh_obj or not armature_obj:
        mesh_obj = next((obj for obj in bpy.data.objects if obj.type == 'MESH'), None)
        armature_obj = next((obj for obj in bpy.data.objects if obj.type == 'ARMATURE'), None)
    
    if not mesh_obj:
        raise RuntimeError("No mesh found in GLB file")
    if not armature_obj:
        raise RuntimeError("No armature found in GLB file")
    
    # Create vertex groups if missing
    if not mesh_obj.vertex_groups and armature_obj:
        bpy.ops.object.select_all(action='DESELECT')
        mesh_obj.select_set(True)
        armature_obj.select_set(True)
        bpy.context.view_layer.objects.active = mesh_obj
        bpy.ops.object.parent_set(type='ARMATURE', keep_transform=True)
    
    return mesh_obj, armature_obj

def apply_random_scale(mesh_obj, armature_obj):
    """Apply random scaling to armature and mesh uniformly on all axes."""
    # Generate random scale factor
    scale_factor = random.uniform(*SCALE_RANGE)
    
    # Apply uniform scaling to armature (parent) - mesh will follow
    bpy.ops.object.select_all(action='DESELECT')
    armature_obj.select_set(True)
    bpy.context.view_layer.objects.active = armature_obj
    armature_obj.scale = (scale_factor, scale_factor, scale_factor)
    
    # Also scale mesh directly to ensure scaling is applied
    bpy.ops.object.select_all(action='DESELECT')
    mesh_obj.select_set(True)
    bpy.context.view_layer.objects.active = mesh_obj
    mesh_obj.scale = (scale_factor, scale_factor, scale_factor)
    
    print(f"    Applied random scale: {scale_factor:.3f}x ({scale_factor*100:.1f}%)")

def deform_and_remesh(mesh_obj, original_mesh, armature_obj=None):
    """Apply decimation to change topology and vertex count."""
    bpy.ops.object.select_all(action='DESELECT')
    mesh_obj.select_set(True)
    bpy.context.view_layer.objects.active = mesh_obj
    bpy.ops.object.mode_set(mode='OBJECT')
    
    # Remove armature modifier temporarily
    armature_mod_obj = next((mod.object for mod in mesh_obj.modifiers if mod.type == 'ARMATURE'), armature_obj)
    for mod in mesh_obj.modifiers:
        if mod.type == 'ARMATURE':
            mesh_obj.modifiers.remove(mod)
            break
    
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    
    # Decimate to change topology and vertex count
    dec = mesh_obj.modifiers.new("Decimate", 'DECIMATE')
    dec.ratio = random.uniform(DECIMATE_MIN, DECIMATE_MAX)
    bpy.ops.object.modifier_apply(modifier=dec.name)
    
    # Normalize vertex count to target (prevents huge variations)
    current_verts = len(mesh_obj.data.vertices)
    target_min = TARGET_VERTEX_COUNT * (1 - TARGET_TOLERANCE)
    target_max = TARGET_VERTEX_COUNT * (1 + TARGET_TOLERANCE)
    
    if current_verts > target_max:
        # Need to decimate more to reach target
        needed_ratio = TARGET_VERTEX_COUNT / current_verts
        if needed_ratio < 0.1:  # Safety: don't decimate below 10%
            needed_ratio = 0.1
        dec = mesh_obj.modifiers.new("Decimate", 'DECIMATE')
        dec.ratio = needed_ratio
        bpy.ops.object.modifier_apply(modifier=dec.name)
        print(f"    Normalized vertex count: {current_verts} -> {len(mesh_obj.data.vertices)} (target: {TARGET_VERTEX_COUNT})")
    elif current_verts < target_min and current_verts > 0:
        # Could subdivide, but that's complex - just log it
        print(f"    Note: Vertex count {current_verts} is below target {TARGET_VERTEX_COUNT} (acceptable)")
    
    # Re-add armature modifier
    if armature_mod_obj:
        mod = mesh_obj.modifiers.new("Armature", type='ARMATURE')
        mod.object = armature_mod_obj
        mod.use_vertex_groups = True

def transfer_weights(original_mesh, deformed_mesh, armature):
    """Transfer vertex weights from original mesh to deformed mesh."""
    bpy.ops.object.mode_set(mode='OBJECT')
    
    if not original_mesh.vertex_groups:
        # Fallback to automatic weights
        bpy.ops.object.select_all(action='DESELECT')
        deformed_mesh.select_set(True)
        armature.select_set(True)
        bpy.context.view_layer.objects.active = deformed_mesh
        if deformed_mesh.parent:
            bpy.ops.object.parent_clear(type='CLEAR_KEEP_TRANSFORM')
        bpy.ops.object.parent_set(type='ARMATURE_AUTO', keep_transform=True)
        return
    
    # Transfer weights
    bpy.ops.object.select_all(action='DESELECT')
    original_mesh.select_set(True)
    deformed_mesh.select_set(True)
    bpy.context.view_layer.objects.active = deformed_mesh
    
    try:
        bpy.ops.object.data_transfer(
            data_type='VGROUP_WEIGHTS',
            use_create=True,
            vert_mapping='POLY_NEAREST',
            layers_select_src='ALL',
            layers_select_dst='NAME',
            mix_mode='REPLACE',
            mix_factor=1.0
        )
    except:
        # Fallback to automatic weights
        bpy.ops.object.select_all(action='DESELECT')
        deformed_mesh.select_set(True)
        armature.select_set(True)
        bpy.context.view_layer.objects.active = deformed_mesh
        if deformed_mesh.parent:
            bpy.ops.object.parent_clear(type='CLEAR_KEEP_TRANSFORM')
        bpy.ops.object.parent_set(type='ARMATURE_AUTO', keep_transform=True)
        return
    
    # Ensure parented to armature
    if deformed_mesh.parent != armature:
        bpy.ops.object.select_all(action='DESELECT')
        deformed_mesh.select_set(True)
        armature.select_set(True)
        bpy.context.view_layer.objects.active = deformed_mesh
        if deformed_mesh.parent:
            bpy.ops.object.parent_clear(type='CLEAR_KEEP_TRANSFORM')
        bpy.ops.object.parent_set(type='ARMATURE', keep_transform=True)

def get_output_filename(input_path, iteration):
    """Extract base name from input and create output filename based on iteration."""
    base_name = os.path.basename(input_path)
    name_without_ext, ext = os.path.splitext(base_name)
    
    # Split by underscore to get prefix and number
    parts = name_without_ext.rsplit('_', 1)
    if len(parts) == 2 and parts[1].isdigit():
        prefix = parts[0]
        base_number = int(parts[1])
        # Output number = base number + iteration
        output_number = base_number + iteration
        return f"{prefix}_{output_number:03d}{ext}"
    else:
        # Fallback: just append _002, _003, etc.
        return f"{name_without_ext}_{iteration+2:03d}{ext}"

def export_model(mesh_obj, armature_obj, output_path):
    """Export the deformed mesh and armature together to GLB."""
    if os.path.exists(output_path):
        os.remove(output_path)
    
    bpy.ops.object.mode_set(mode='OBJECT')
    
    if not mesh_obj.vertex_groups:
        raise RuntimeError("Cannot export: mesh has no vertex groups")
    
    # Select only mesh and armature
    bpy.ops.object.select_all(action='DESELECT')
    mesh_obj.select_set(True)
    armature_obj.select_set(True)
    bpy.context.view_layer.objects.active = mesh_obj
    
    # Ensure parented and modifier exists
    if mesh_obj.parent != armature_obj:
        mesh_obj.parent = armature_obj
        mesh_obj.parent_type = 'ARMATURE'
    
    # Ensure armature modifier exists
    has_mod = any(mod.type == 'ARMATURE' and mod.object == armature_obj for mod in mesh_obj.modifiers)
    if not has_mod:
        mod = mesh_obj.modifiers.new("Armature", type='ARMATURE')
        mod.object = armature_obj
        mod.use_vertex_groups = True
    
    bpy.ops.export_scene.gltf(
        filepath=output_path,
        export_format='GLB',
        use_selection=True,
        export_yup=True,
        export_skins=True,
        export_animations=False,
        export_apply=False,
        export_def_bones=True,
        export_rest_position_armature=True
    )


# ======================
# CLEANUP
# ======================

def cleanup_directory(directory_path):
    """Delete all GLB files except _001 files in the specified directory."""
    if not os.path.exists(directory_path):
        print(f"Directory not found: {directory_path}")
        return
    
    if not os.path.isdir(directory_path):
        print(f"Path is not a directory: {directory_path}")
        return
    
    deleted_count = 0
    kept_count = 0
    
    print(f"=== Cleaning up directory: {directory_path} ===")
    
    # Get all GLB files in directory
    glb_files = [f for f in os.listdir(directory_path) if f.lower().endswith('.glb')]
    
    # Group files by base name (everything before _XXX.glb)
    file_groups = {}
    for filename in glb_files:
        # Extract base name and number
        name_without_ext = os.path.splitext(filename)[0]
        parts = name_without_ext.rsplit('_', 1)
        
        if len(parts) == 2 and parts[1].isdigit():
            base_name = parts[0]
            number = int(parts[1])
            
            if base_name not in file_groups:
                file_groups[base_name] = []
            file_groups[base_name].append((filename, number))
        else:
            # Files that don't match the pattern - keep them
            print(f"  Keeping (doesn't match pattern): {filename}")
            kept_count += 1
    
    # For each group, keep only _001 and delete the rest
    for base_name, files in file_groups.items():
        files.sort(key=lambda x: x[1])  # Sort by number
        
        for filename, number in files:
            filepath = os.path.join(directory_path, filename)
            
            if number == 1:  # Keep _001 files
                print(f"  Keeping: {filename}")
                kept_count += 1
            else:
                try:
                    os.remove(filepath)
                    print(f"  Deleted: {filename}")
                    deleted_count += 1
                except Exception as e:
                    print(f"  ERROR deleting {filename}: {e}")
    
    print(f"\n=== Cleanup complete: {deleted_count} deleted, {kept_count} kept ===")


# ======================
# MAIN
# ======================

def process_model(input_path, iteration):
    """Process a single model: load, scale, deform, transfer weights, and export."""
    clean_scene()
    
    mesh_obj, armature_obj = load_rigged_glb(input_path)
    print(f"  Loaded: {mesh_obj.name} ({len(mesh_obj.data.vertices)} verts, {len(mesh_obj.vertex_groups)} vgroups)")
    
    # Apply random scaling to the model
    print("  Applying random scale...")
    apply_random_scale(mesh_obj, armature_obj)
    
    # Duplicate mesh for weight transfer
    bpy.ops.object.select_all(action='DESELECT')
    mesh_obj.select_set(True)
    bpy.context.view_layer.objects.active = mesh_obj
    original_mesh = mesh_obj
    bpy.ops.object.duplicate()
    deformed_mesh = bpy.context.active_object
    
    # Copy vertex groups if duplicate lost them
    if len(deformed_mesh.vertex_groups) == 0 and len(original_mesh.vertex_groups) > 0:
        for vg in original_mesh.vertex_groups:
            new_vg = deformed_mesh.vertex_groups.new(name=vg.name)
            for i, v in enumerate(original_mesh.data.vertices):
                for g in v.groups:
                    if g.group == vg.index:
                        deformed_mesh.vertex_groups[new_vg.index].add([i], g.weight, 'REPLACE')
    
    print("  Applying deformations...")
    deform_and_remesh(deformed_mesh, original_mesh, armature_obj)
    
    # Transfer weights after decimation
    print("  Transferring weights...")
    transfer_weights(original_mesh, deformed_mesh, armature_obj)
    
    bpy.data.objects.remove(original_mesh, do_unlink=True)
    
    # Ensure armature modifier at top
    armature_mods = [mod for mod in deformed_mesh.modifiers if mod.type == 'ARMATURE']
    for mod in armature_mods:
        deformed_mesh.modifiers.remove(mod)
    armature_mod = deformed_mesh.modifiers.new("Armature", type='ARMATURE')
    armature_mod.object = armature_obj
    armature_mod.use_vertex_groups = True
    while deformed_mesh.modifiers.find(armature_mod.name) > 0:
        bpy.ops.object.modifier_move_up(modifier=armature_mod.name)
    
    # Export
    output_filename = get_output_filename(input_path, iteration)
    output_path = os.path.join(OUT_DIR, output_filename)
    export_model(deformed_mesh, armature_obj, output_path)
    print(f"  ✓ Generated {output_filename}")
    
    return output_path

def main():
    """Main function - handles both generation and cleanup modes based on command-line arguments."""
    # Parse command-line arguments (Blender passes args after --)
    # Accept --cleanup, -cleanup, or cleanup
    do_cleanup = any(arg in sys.argv for arg in ["--cleanup", "-cleanup", "cleanup"])
    
    if do_cleanup:
        # Cleanup mode: delete all GLBs except _001 files
        cleanup_directory(OUT_DIR)
    else:
        # Generate mode (default): create N variations for each input model
        total_models = len(INPUT_GLB_PATHS)
        total_variations = total_models * N
        
        print(f"=== Processing {total_models} input model(s), generating {N} variation(s) each ===")
        print(f"Total variations to generate: {total_variations}\n")
        
        for model_idx, input_path in enumerate(INPUT_GLB_PATHS, 1):
            print(f"\n{'='*60}")
            print(f"Processing model {model_idx}/{total_models}: {input_path}")
            print(f"{'='*60}")
            
            # Always start from the original input file for each iteration
            for i in range(N):
                print(f"\n=== Generating variation {i+1}/{N} for {os.path.basename(input_path)} ===")
                try:
                    process_model(input_path, i + 1)  # iteration is 1-indexed for output numbering
                except Exception as e:
                    print(f"  ERROR generating variation {i+1} for {input_path}: {e}")
                    import traceback
                    traceback.print_exc()
                    # Continue with next variation instead of breaking
                    continue

if __name__ == "__main__":
    main()
    print("DONE.")