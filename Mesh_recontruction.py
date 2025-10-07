#http://redwood-data.org/indoor_lidar_rgbd/download.html

import open3d as o3d
import numpy as np
import os

# -----------------------------
# 1️⃣ Load or generate the mesh
# -----------------------------
mesh_path = "bedroom_mesh_simplified.ply"
rewrite = False

if os.path.exists(mesh_path) and not rewrite:
    print("✅ Using precomputed mesh.")
    mesh = o3d.io.read_triangle_mesh(mesh_path)

else:
    print("⏳ Building mesh from point cloud (Poisson)...")

    # Load and downsample
    pcd = o3d.io.read_point_cloud("bedroom.ply")
    pcd = pcd.voxel_down_sample(voxel_size=0.01)
    o3d.visualization.draw_geometries([pcd], window_name="Downsampled point cloud")
    print("⏳ Downsample complete")

    # Estimate and orient normals
    pcd.estimate_normals(search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=0.05, max_nn=30))
    pcd.orient_normals_consistent_tangent_plane(50)
    print("⏳ Normals estimated and oriented")

    # Poisson reconstruction
    mesh, densities = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(pcd, depth=10)
    print("⏳ Poisson reconstruction complete")

    # Remove low-density vertices (common cleanup step)
    densities = np.asarray(densities)
    density_threshold = np.quantile(densities, 0.02)  # remove 2% lowest density
    vertices_to_remove = densities < density_threshold
    mesh.remove_vertices_by_mask(vertices_to_remove)
    print("⏳ Cleaned low-density vertices")

    # Compute normals again
    mesh.compute_vertex_normals()

    # Simplify mesh to reduce triangle count
    target_triangles = 50_000
    mesh = mesh.simplify_quadric_decimation(target_triangles)
    mesh.remove_degenerate_triangles()
    mesh.remove_duplicated_triangles()
    mesh.remove_non_manifold_edges()
    mesh.compute_vertex_normals()
    print("⏳ Mesh simplified and cleaned")

    # Save for next runs
    o3d.io.write_triangle_mesh(mesh_path, mesh)
    print(f"💾 Mesh saved at {mesh_path}")

# -----------------------------
# 2️⃣ Visualize result
# -----------------------------
mesh.paint_uniform_color([0.7, 0.7, 0.7])
o3d.visualization.draw_geometries([mesh], window_name="Final Poisson Mesh")
