"""
Visualizer.py

Descripción:
Agrupa las rutinas de visualización tanto en 2D (imágenes tipo LiDAR) como en 3D (escena completa).
Permite observar:
- keypoints del dataset original,
- keypoints visibles desde el sensor, y
- rayos trazados desde el LiDAR hacia dichos puntos.

Clases:
- Visualizer
    - create_ray_lines(lidar_pos, bins, sample_bins, randomize)
        Genera un LineSet 3D con rayos desde el LiDAR hacia keypoints visibles.

    - lidar_image(bins, v_res, h_res, title)
        Muestra un mapa de densidad de puntos por bin angular.

    - show_scene(origin, global_kp, visible_kp, lines)
        Visualiza todo el escenario 3D (puntos originales, visibles, rayos y sensor).

    Entradas: estructuras de puntos y bins.
    Salidas: visualizaciones en Open3D o matplotlib.
    Propósito: analizar visualmente qué regiones del entorno son observadas y desde qué ángulos.
"""
import open3d as o3d
import numpy as np
import matplotlib.pyplot as plt

##########################################################
#   CLASE VISUALIZER
##########################################################
class Visualizer:
    """
    Módulo de visualización 3D y 2D de resultados LiDAR.
    """

    @staticmethod
    def create_ray_lines(lidar_pos, bins, sample_bins=1000, randomize=True):
        """
        Dibuja líneas desde el LiDAR hacia puntos seleccionados de los bins.

        Parámetros:
            lidar_pos : np.ndarray
                Posición del LiDAR.
            bins : lista 2D
                Estructura con keypoints visibles agrupados por ángulo.
            sample_bins : int
                Número de rayos a dibujar.
            randomize : bool
                Si True, elige puntos aleatoriamente; si False, distribuidos.

        Retorna:
            o3d.geometry.LineSet : líneas 3D visuales.
        """
        all_points = [kp for v_row in bins for bin_col in v_row for kp in bin_col]
        n_total = len(all_points)
        if n_total == 0:
            print("⚠️ No hay keypoints para líneas.")
            return o3d.geometry.LineSet()

        sample_bins = min(sample_bins, n_total)
        idx = np.random.choice(n_total, sample_bins, replace=False) if randomize \
              else np.linspace(0, n_total - 1, sample_bins, dtype=int)
        sampled_points = np.array(all_points)[idx]

        pts, idxs = [], []
        for i, p in enumerate(sampled_points):
            pts.append(lidar_pos)
            pts.append(p)
            idxs.append([2 * i, 2 * i + 1])

        lines = o3d.geometry.LineSet()
        lines.points = o3d.utility.Vector3dVector(pts)
        lines.lines = o3d.utility.Vector2iVector(idxs)
        lines.paint_uniform_color([1, 1, 0])
        print(f"✅ {sample_bins} rayos generados desde {n_total} keypoints visibles.")
        return lines

    @staticmethod
    def lidar_image(bins, v_res, h_res, title="LiDAR Keypoints per Bin"):
        """
        Visualiza mapa 2D de densidad de keypoints por ángulo.
        """
        img = np.zeros((v_res, h_res), dtype=int)
        for vi in range(v_res):
            for ui in range(h_res):
                img[vi, ui] = len(bins[vi][ui])

        plt.figure(figsize=(10, 4))
        plt.imshow(img, cmap="hot", origin="lower")
        plt.colorbar(label="Número de keypoints")
        plt.xlabel("Bins horizontales")
        plt.ylabel("Bins verticales")
        plt.title(title)
        plt.show()

    @staticmethod
    def show_scene(origin, global_kp, visible_kp, lines):
        """
        Visualiza la escena completa:
        - Keypoints globales (dataset base) → rojo
        - Keypoints visibles (FOV + sin oclusión) → verde
        - Posición del LiDAR → esfera verde
        - Rayos lanzados → amarillo
        """
        origin_sphere = o3d.geometry.TriangleMesh.create_sphere(radius=0.01)
        origin_sphere.translate(origin)
        origin_sphere.paint_uniform_color([0, 0.5, 0.1])

        global_kp.paint_uniform_color([1, 0, 0])   # 🔴 Dataset original
        visible_kp.paint_uniform_color([0, 1, 0])  # 🟢 Keypoints visibles
        lines.paint_uniform_color([1, 1, 0])       # 🟡 Rayos

        o3d.visualization.draw_geometries(
            [origin_sphere, global_kp, visible_kp, lines],
            window_name="LiDAR Visible & Projected Keypoints"
        )