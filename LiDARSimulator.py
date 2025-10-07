"""
LidarSimulator.py

Descripción:
Implementa la clase LiDARSimulator, que simula un sensor LiDAR 3D mediante raycasting sobre una malla.
Genera nubes de puntos virtuales que representan lo que un sensor real observaría desde una posición y 
orientación específicas.

Clases:
- LiDARSimulator(mesh, h_res, v_res, h_fov, v_fov)
    - Constructor: inicializa la malla, resoluciones y campo de visión, y precomputa las direcciones de 
    los rayos.
    - simulate(position, orientation)

    Entradas: posición y orientación del sensor (matriz 3x3).
    Salidas: nube de puntos (o3d.geometry.PointCloud) generada por la intersección de rayos con la malla.
    Propósito: emular el barrido de un sensor LiDAR y generar datos sintéticos observados desde una vista específica.
"""
import open3d as o3d
import numpy as np

##########################################################
#   CLASE LiDAR SIMULATOR
##########################################################
class LiDARSimulator:
    """
    Simulador de sensor LiDAR 3D basado en raycasting.

    Genera una nube de puntos simulada lanzando rayos sobre la malla del entorno.
    """
    def __init__(self, mesh, h_res=360, v_res=16, h_fov=(-180, 180), v_fov=(-15, 15)):
        """
        Parámetros:
            mesh : o3d.geometry.TriangleMesh
                Malla del entorno (escena física para raycasting).
            h_res : int
                Resolución angular horizontal (# de rayos en azimut).
            v_res : int
                Resolución angular vertical (# de rayos en elevación).
            h_fov, v_fov : tuple(float, float)
                Límites del campo de visión en grados (°).
        """
        self.mesh = mesh
        self.h_res, self.v_res = h_res, v_res
        self.h_fov, self.v_fov = h_fov, v_fov

        # Construcción de direcciones base para cada rayo del LiDAR
        h_angles = np.linspace(np.deg2rad(h_fov[0]), np.deg2rad(h_fov[1]), h_res)
        v_angles = np.linspace(np.deg2rad(v_fov[0]), np.deg2rad(v_fov[1]), v_res)

        dirs = []
        for v in v_angles:
            for h in h_angles:
                x = np.cos(v) * np.cos(h)
                y = np.cos(v) * np.sin(h)
                z = np.sin(v)
                dirs.append([x, y, z])

        self.base_dirs = np.array(dirs, dtype=np.float32)
        self.base_dirs /= np.linalg.norm(self.base_dirs, axis=1)[:, None]

        # Escena de raycasting en Open3D
        self.scene = o3d.t.geometry.RaycastingScene()
        mesh_t = o3d.t.geometry.TriangleMesh.from_legacy(mesh)
        self.scene.add_triangles(mesh_t)

    def simulate(self, position, orientation=np.eye(3)):
        """
        Simula un escaneo LiDAR desde una posición y orientación dadas.

        Parámetros:
            position : np.ndarray
                Posición 3D del sensor LiDAR.
            orientation : np.ndarray (3x3)
                Matriz de rotación (orientación del sensor).

        Retorna:
            pcd : o3d.geometry.PointCloud
                Nube de puntos generada por el LiDAR (impactos de rayos).

        Notas:
            - Cada punto simulado representa una intersección de un rayo con la malla.
            - Estos puntos corresponden a una “escena observada” por el LiDAR.
        """
        dirs_world = (orientation @ self.base_dirs.T).T
        origins = np.tile(position, (dirs_world.shape[0], 1))
        rays = np.hstack([origins, dirs_world])
        rays = o3d.core.Tensor(rays, dtype=o3d.core.Dtype.Float32)

        ans = self.scene.cast_rays(rays)
        t_hit = ans["t_hit"].numpy()

        mask = np.isfinite(t_hit)
        hit_points = position + dirs_world[mask] * t_hit[mask, None]

        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(hit_points)
        return pcd
