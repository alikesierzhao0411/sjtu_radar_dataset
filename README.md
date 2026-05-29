# SJTU Radar Dataset Tools

Python tools for preparing camera-aligned depth ground truth from ROS1 bags.
The current default setup uses the middle camera (`camera2`) and a single Livox
HAP (`/livox/lidar_192_168_1_100`) as the depth source.

The repository contains code and calibration/configuration only. Large ROS bag
files, generated depth maps, and visualizations are intentionally ignored.

## Environment

```bash
conda env create -f environment.yml
conda activate hap-projection
pip install -e .
```

## Default Sensors

- Image topic: `/camera2/color/image_raw`
- Depth LiDAR topic: `/livox/lidar_192_168_1_100`
- Radar topic: `/radar_v_points`
- Calibration/config: `configs/default.yaml`

Selected HAP-to-camera2 extrinsic:

```yaml
R_lidar_to_cam:
  - [0.02651291, -0.9996394, -0.00425836]
  - [0.03391131, 0.00515681, -0.99941149]
  - [0.99907306, 0.0263529, 0.0340358]
T_lidar_to_cam: [0.05427828, 0.08598747, -0.11187822]
```

## Create a Small Working Bag

For fast iteration, first cut a short bag that keeps camera, LiDAR, and radar
topics:

```bash
hap-split-bag \
  --bag "/path/to/2024-11-05-16-09-32.bag" \
  --output outputs/sample_20s_camera_lidar_radar.bag \
  --start-sec 0 \
  --duration-sec 20 \
  --topics /camera2/color/image_raw \
  --topics /livox/lidar_192_168_1_100 \
  --topics /livox/lidar_192_168_1_3 \
  --topics /velodyne_points \
  --topics /radar_v_points
```

## Export Depth Ground Truth

Export camera-aligned sparse depth from the selected single HAP source:

```bash
hap-export-depth \
  --bag outputs/sample_20s_camera_lidar_radar.bag \
  --config configs/default.yaml \
  --output outputs/depth_gt_hap100_single \
  --max-frames 200
```

Output layout:

- `image/`: synchronized camera images
- `depth_png_mm/`: `uint16` depth maps in millimeters
- `depth_npy_m/`: `float32` depth maps in meters plus per-pixel counts
- `overlay/`: LiDAR projection preview images
- `metadata.json`: timestamps, source topic, extrinsic, and valid-pixel stats

For depth-estimation training, prefer the `.npy` depth files when distances may
exceed `65.535m`, because `uint16` PNG stores millimeters.

## Project HAP Points for Visual Checks

```bash
hap-project-bag \
  --bag outputs/sample_20s_camera_lidar_radar.bag \
  --config configs/default.yaml \
  --output outputs/hap100_projection \
  --max-frames 20
```

Use `--accumulate-frames 5` only for static visual inspection. For ground-truth
depth export, keep `accumulate_frames: 1` unless motion compensation is added.

## Convert Livox CustomMsg to PointCloud2

```bash
hap-custommsg-to-pc2 \
  --bag outputs/sample_20s_camera_lidar_radar.bag \
  --output outputs/sample_20s_pc2.bag
```

By default this converts all `livox_ros_driver2/CustomMsg` topics to
`sensor_msgs/PointCloud2` topics with a `/points` suffix.

## Project Radar PointCloud2

The radar calibration in `configs/default.yaml` is currently a candidate and
should be treated as a visual/debug aid, not depth ground truth.

```bash
hap-project-pc2 \
  --bag outputs/sample_20s_camera_lidar_radar.bag \
  --config configs/default.yaml \
  --output outputs/radar_projection \
  --max-frames 20
```

## Notes

- No bag files or generated outputs are tracked by git.
- `outputs/` is ignored and can be safely deleted/regenerated.
- The selected depth ground truth intentionally uses one HAP only; other LiDARs
  and radar are kept for analysis and visualization.
