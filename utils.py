

import open3d as o3d
import numpy as np

##########################################################
#   CARGA Y NORMALIZACIÓN DE LA ESCENA
##########################################################
def load_mesh_and_pointcloud(mesh_path, pcd_path):
    """
    Carga una malla (entorno) y una nube de puntos real o simulada.

    Parámetros:
        mesh_path : str
            Ruta al archivo de malla (.ply), usado para raycasting.
        pcd_path : str
            Ruta a la nube de puntos del entorno original (dataset base).

    Retorna:
        mesh : o3d.geometry.TriangleMesh
            Malla centrada y normalizada.
        pcd : o3d.geometry.PointCloud
            Nube de puntos original (dataset base) centrada y escalada.
        mesh_center : np.ndarray
            Centro original de la malla antes de normalizar.
        scale_factor : float
            Factor de escala aplicado para normalizar.

    Notas:
        - La malla se usa para simular los rayos del LiDAR (geometría física).
        - La nube de puntos original (pcd) proviene del dataset base.
    """
    mesh = o3d.io.read_triangle_mesh(mesh_path)
    if not mesh.has_vertex_normals():
        mesh.compute_vertex_normals()

    pcd = o3d.io.read_point_cloud(pcd_path)

    # Centrar ambos modelos y escalar
    mesh_center = mesh.get_center()
    mesh.translate(-mesh_center)
    pcd.translate(-mesh_center)

    scale_factor = 1.0 / np.max(mesh.get_axis_aligned_bounding_box().get_extent())
    mesh.scale(scale_factor, center=(0, 0, 0))
    pcd.scale(scale_factor, center=(0, 0, 0))

    print(f"✅ Mesh & PCD centrados y escalados ({scale_factor:.3f})")
    return mesh, pcd, mesh_center, scale_factor