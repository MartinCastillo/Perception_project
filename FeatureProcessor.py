"""
FeatureProcessor.py

Descripción:
Contiene la clase FeatureProcessor, encargada de detectar y procesar keypoints 
(puntos característicos) dentro del entorno.
Incluye funciones para:
- extracción de puntos distintivos (ISS),
- filtrado de visibilidad considerando FOV y oclusión,
- proyección angular para mapear puntos a una "imagen" tipo LiDAR.

Clases:
- FeatureProcessor
    - extract_features(pcd, voxel_size, save_path)
        Detecta keypoints sobre la nube original del dataset.
        Entradas: PointCloud original, tamaño de voxel y ruta de guardado.
        Salida: subconjunto de keypoints (PointCloud).

    - visible_features_from_pose(global_kp, lidar_pos, lidar_ori, scene, h_fov, v_fov)
        Filtra los keypoints visibles desde la posición del LiDAR.
        Entradas: keypoints globales, posición/orientación, escena 3D, FOV.
        Salida: subconjunto visible y sus índices.

    - bin_keypoints_to_image(kp, lidar_pos, lidar_ori, h_res, v_res, h_fov, v_fov)
        Proyecta los keypoints visibles a un mapa angular 2D.
        Salida: estructura de bins (listas) y coordenadas de proyección (u,v).

    Propósito general:
    Analizar qué partes del entorno son visibles desde una vista dada, y estructurar 
    esos datos en forma angular para análisis o visualización posterior.
"""

import open3d as o3d
import numpy as np
import os

##########################################################
#   CLASE FEATURE PROCESSOR
##########################################################
class FeatureProcessor:
    """
    Procesamiento de características (keypoints) de la nube global.
    Incluye detección, visibilidad y proyección angular.
    """

    @staticmethod
    def extract_features(pcd, voxel_size=0.02, save_path="keypoints.ply"):
        """
        Extrae keypoints (puntos característicos) usando ISS.

        Parámetros:
            pcd : o3d.geometry.PointCloud
                Nube de puntos original (del dataset base).
            voxel_size : float
                Tamaño de vecindad para estimación de normales.
            save_path : str
                Ruta de guardado/carga del archivo de keypoints.

        Retorna:
            keypoints : o3d.geometry.PointCloud
                Subconjunto de puntos característicos del dataset original.

        Notas:
            - Estos keypoints provienen del **dataset original** (no del LiDAR simulado).
            - Representan geometría relevante (bordes, esquinas, etc).
        """
        if os.path.exists(save_path):
            keypoints = o3d.io.read_point_cloud(save_path)
            print(f"✅ {len(keypoints.points)} keypoints cargados desde {save_path}")
            return keypoints

        pcd.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=voxel_size * 2, max_nn=30))
        keypoints = o3d.geometry.keypoint.compute_iss_keypoints(pcd)
        o3d.io.write_point_cloud(save_path, keypoints)
        print(f"💾 Guardados {len(keypoints.points)} keypoints en {save_path}")
        return keypoints

    @staticmethod
    def visible_features_from_pose(global_kp, lidar_pos, lidar_ori, scene, h_fov, v_fov):
        """
        Filtra keypoints visibles desde el LiDAR, considerando:
        - Campo de visión (FOV)
        - Oclusiones (raycasting)

        Parámetros:
            global_kp : o3d.geometry.PointCloud
                Keypoints globales del dataset original.
            lidar_pos : np.ndarray
                Posición del sensor LiDAR.
            lidar_ori : np.ndarray (3x3)
                Orientación del sensor.
            scene : o3d.t.geometry.RaycastingScene
                Escena 3D usada para verificar oclusión.
            h_fov, v_fov : tuple(float, float)
                Límites angulares en grados.

        Retorna:
            visible_kp : o3d.geometry.PointCloud
                Keypoints visibles desde el LiDAR.
            visible_indices : np.ndarray
                Índices de los keypoints visibles.

        Notas:
            - Estos puntos son un subconjunto de los keypoints globales.
            - Están dentro del FOV **y no están ocluidos** por otros objetos.
        """
        points = np.asarray(global_kp.points)
        directions = points - lidar_pos
        distances = np.linalg.norm(directions, axis=1)
        directions /= distances[:, None]

        # Transformar a coordenadas del LiDAR
        local_coords = (np.linalg.inv(lidar_ori) @ directions.T).T
        h_angles = np.degrees(np.arctan2(local_coords[:, 1], local_coords[:, 0]))
        v_angles = np.degrees(np.arctan2(local_coords[:, 2],
                                         np.linalg.norm(local_coords[:, :2], axis=1)))

        fov_mask = ((h_angles >= h_fov[0]) & (h_angles <= h_fov[1]) &
                    (v_angles >= v_fov[0]) & (v_angles <= v_fov[1]))

        # Chequear oclusión con raycasting
        rays = np.hstack([np.tile(lidar_pos, (len(points), 1)), directions])
        rays = o3d.core.Tensor(rays, dtype=o3d.core.Dtype.Float32)
        ans = scene.cast_rays(rays)
        t_hit = ans["t_hit"].numpy()

        visible_mask = (t_hit + 1e-6 >= distances) & fov_mask
        visible_indices = np.where(visible_mask)[0]
        visible_kp = global_kp.select_by_index(visible_indices)

        print(f"✅ {len(visible_indices)}/{len(points)} keypoints visibles (FOV + no ocluidos)")
        return visible_kp, visible_indices

    @staticmethod
    def bin_keypoints_to_image(kp, lidar_pos, lidar_ori, h_res, v_res, h_fov, v_fov):
        """
        Proyecta los keypoints visibles en un grid angular (imagen tipo LiDAR).

        Parámetros:
            kp : o3d.geometry.PointCloud
                Keypoints visibles (después de FOV + oclusión).
            lidar_pos : np.ndarray
                Posición del sensor.
            lidar_ori : np.ndarray
                Orientación del sensor.
            h_res, v_res : int
                Resolución del grid angular.
            h_fov, v_fov : tuple
                Límites del FOV en grados.

        Retorna:
            bins : lista 2D (v_res x h_res)
                Cada celda contiene los puntos proyectados en ese ángulo.
            (v,u) : índices de proyección angular.
        """
        points = np.asarray(kp.points)
        if len(points) == 0:
            return [[[] for _ in range(h_res)] for _ in range(v_res)], ([], [])

        local_coords = (np.linalg.inv(lidar_ori) @ (points - lidar_pos).T).T
        h_angles = np.degrees(np.arctan2(local_coords[:, 1], local_coords[:, 0]))
        v_angles = np.degrees(np.arctan2(local_coords[:, 2],
                                         np.linalg.norm(local_coords[:, :2], axis=1)))

        mask = ((h_angles >= h_fov[0]) & (h_angles <= h_fov[1]) &
                (v_angles >= v_fov[0]) & (v_angles <= v_fov[1]))

        points, h_angles, v_angles = points[mask], h_angles[mask], v_angles[mask]
        u = ((h_angles - h_fov[0]) / (h_fov[1] - h_fov[0]) * h_res).astype(int)
        v = ((v_angles - v_fov[0]) / (v_fov[1] - v_fov[0]) * v_res).astype(int)
        u, v = np.clip(u, 0, h_res - 1), np.clip(v, 0, v_res - 1)

        bins = [[[] for _ in range(h_res)] for _ in range(v_res)]
        for vi, ui, pt in zip(v, u, points):
            bins[vi][ui].append(pt)
        return bins, (v, u)

