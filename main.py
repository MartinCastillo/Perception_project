"""
main.py

Descripción:
Script principal que coordina la ejecución del pipeline completo:
- Carga de la malla y nube base.
- Inicialización del simulador LiDAR.
- Extracción de keypoints globales.
- Filtrado de keypoints visibles según FOV y oclusión.
- Proyección angular y visualización.

Entradas: rutas de los archivos .ply.
Salidas: visualizaciones 2D/3D y archivos de keypoints.
Propósito: servir como punto de entrada para experimentos de simulación,
percepción y visibilidad LiDAR.
"""
import numpy as np
from LiDARSimulator import LiDARSimulator
from Visualizer import Visualizer
from FeatureProcessor import FeatureProcessor
from utils import load_mesh_and_pointcloud

##########################################################
#   PIPELINE PRINCIPAL
##########################################################
if __name__ == "__main__":
    mesh_path = "bedroom_mesh_simplified.ply"
    pcd_path = "bedroom.ply"

    # === (1) Cargar dataset original (malla + nube base)
    mesh, pcd, center, scale = load_mesh_and_pointcloud(mesh_path, pcd_path)

    # === (2) Configurar sensor LiDAR
    h_fov, v_fov = (-25, 25), (-25, 25)
    lidar_res, bin_res = (100, 100), (20, 20)
    lidar = LiDARSimulator(mesh, h_res=lidar_res[0], v_res=lidar_res[1],
                           h_fov=h_fov, v_fov=v_fov)
    lidar_pos = np.array([0.0, 0.0, 0.0])
    lidar_ori = np.eye(3)

    # === (3) Simular escaneo (opcional, nube observada)
    local_scan = lidar.simulate(lidar_pos, lidar_ori)

    # === (4) Extraer keypoints del dataset original
    processor = FeatureProcessor()
    global_kp = processor.extract_features(pcd, save_path="bedroom_keypoints.ply")

    # === (5) Determinar keypoints visibles desde LiDAR (FOV + oclusión)
    visible_kp, _ = processor.visible_features_from_pose(global_kp, lidar_pos, lidar_ori,
                                                         lidar.scene, h_fov, v_fov)

    # === (6) Proyectar visibles en bins angulares
    bins, mask = processor.bin_keypoints_to_image(visible_kp, lidar_pos, lidar_ori,
                                                  h_res=bin_res[0], v_res=bin_res[1],
                                                  h_fov=h_fov, v_fov=v_fov)

    # === (7) Visualización
    viz = Visualizer()
    lines = viz.create_ray_lines(lidar_pos, bins, sample_bins=1000)
    viz.lidar_image(bins, v_res=bin_res[0], h_res=bin_res[1])
    viz.show_scene(lidar_pos, global_kp, visible_kp, lines)
