# LiDAR Feature Visibility Project

Este proyecto implementa un pipeline modular para simular un sensor LiDAR sobre una escena 3D, detectar keypoints del entorno y determinar cuáles son visibles considerando el campo de visión (FOV) y oclusiones.

## Dataset

Los datos provienen del [Redwood Indoor LiDAR RGBD dataset](http://redwood-data.org/indoor_lidar_rgbd/download.html), donde se utiliza un escaneo LiDAR ya **fusionado y remuestreado** (merged & resampled 0.2GB) para cada habitación.
![Dataset](assets/dataset.png)

## Malla 3D

La malla (`.ply`) se reconstruyó a partir del point cloud usando **Poisson Surface Reconstruction** en el script `Mesh_reconstruction.py`.  
El resultado se simplificó y limpió para reducir el número de triángulos y eliminar artefactos.

## Visualización de resultados

### 1️⃣ Escaneo LiDAR simulado
![LiDAR Simulation](assets/lidar_simulated2.png)

### 2️⃣ Keypoints visibles considerando FOV y oclusión
![Visible Keypoints](assets/visibility_check.png)

## Estructura del repositorio

- **utils.py** → carga y normaliza la malla y la nube del entorno.
- **LidarSimulator.py** → genera escaneos LiDAR sintéticos mediante raycasting.
- **FeatureProcessor.py** → detecta keypoints y calcula visibilidad (FOV + oclusión).
- **Visualizer.py** → visualiza los resultados 3D y 2D.
- **Mesh_reconstruction.py** → reconstruye la malla 3D a partir del point cloud original.
- **main.py** → orquesta todo el flujo de simulación.

## PERCEPTION_PROJECT
|-> assets: Images

|-> .gitignore

|-> bedroom_keypoints.ply

|-> bedroom_mesh_simplified.ply

|-> bedroom.ply

|-> FeatureProcessor.py

|-> LiDARSimulator.py

|-> Mesh_recontruction.py

|-> main.py

|-> utils.py

|-> Visualizer.py

## Requisitos

- Python 3.9+
- [Open3D](http://www.open3d.org/)
- NumPy, Matplotlib

```bash
pip install open3d numpy matplotlib