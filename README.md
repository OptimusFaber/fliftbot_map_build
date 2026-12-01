# fliftbot_map_build

[English](README.md) | [Русский](README.ru.md)

Offline pipeline: **M360RAW1 / RPLRAW1 + odometry → canonical recording → Cartographer → map and trajectory → ceiling markers → web/deploy bundle**. ROS bags are not required. The integrated working branch is `main`.

![Map building pipeline](docs/images/pipeline.svg)

## Installation

Supported setup: Linux, Python **3.10+**, Cartographer (ROS 2 Humble environment). Python scripts can run without ROS being active. Cartographer sources are not included; install the system library that provides `cartographerConfig.cmake`.

```bash
git clone git@github.com:OptimusFaber/fliftbot_map_build.git
cd fliftbot_map_build
sudo apt update
sudo apt install -y build-essential cmake pkg-config libeigen3-dev libcairo2-dev libzip-dev python3-venv python3-pip ros-humble-cartographer
source /opt/ros/humble/setup.bash
find /opt/ros/humble -iname '*cartographer*config.cmake'
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
cmake -S src/standalone_cartographer -B src/standalone_cartographer/build \
  -DCMAKE_PREFIX_PATH=/opt/ros/humble -DCMAKE_BUILD_TYPE=Release
cmake --build src/standalone_cartographer/build -j"$(nproc)"
```

If CMake cannot find Cartographer, install its development package or build the library and add its installation prefix to `CMAKE_PREFIX_PATH`. A Python package or ROS executable alone is not sufficient.

For **new video detection**, install the additional dependencies:

```bash
python -m pip install -r requirements-video.txt
```

`src/auto_map/model.onnx` and the `CameraModel` implementation are included. Reprocessing existing `observations.json` files uses the core dependencies and does not require YOLO/Torch. GUI tools need a graphical session; other stages can run headless. Run all commands below **from the repository root** after activating `.venv`. Replace `/data/...` with your paths.

## Marker profiles

| Parameter | `warehouse` — high warehouses | `test_site` — low test areas |
|---|---:|---:|
| Config | `configs/markers/warehouse.json` | `configs/markers/test_site.json` |
| Minimum camera travel | 0.75 m | 0.25 m |
| Spatial block size for block CV | 0.20 m | 0.05 m |
| Minimum distinct camera positions | 20 | 8 |
| Camera-position grouping radius | 0.02 m | 0.02 m |
| Maximum share of frames from one position | 0.5 | 0.5 |
| Height uncertainty / instability | 0.25 / 0.30 m | 0.25 / 0.30 m |
| Merge radius for repeated tracks of one marker | 0.60 m | 0.60 m |

Block CV requires at least six spatial track blocks. Both profiles estimate height per track, validate it with `block_cv`, and exclude observations with insufficient travel from the combined height estimate. Default profile: **warehouse**. `--marker-profile warehouse|test_site` is supported by `build_from_raw.py`, `build_from_canonical.py`, `build_map.py`, `run_pipeline.py` and `process_markers.py`. Explicit CLI options take precedence over profile values.

With the same camera angle and speed, a low marker is usually visible over a shorter path: for an upward-facing camera, the visible-region size is proportional to the height difference between the marker and camera. This is not a universal time limit; speed, viewing angle, occlusions and detector performance also matter. The test-site profile therefore reduces required **travel** while retaining the stability checks. It has been checked on synthetic short tracks; accuracy at a real low test site still needs measurement. The warehouse profile reproduces a saved, validated map. If real markers are closer than 0.60 m, reduce `--merge-radius-m` to avoid merging neighbors.

Height is measured in meters **above the floor**, not above the camera. Profiles do not enforce a common height or a warehouse-specific height limit. Add a measured upper bound with `--max-marker-height-m 14.5`. For markers on one measured plane, `--ceiling-z 3.2` switches the calculation to that plane; do not combine it with `--per-track-height`. Legacy quality options are `--height-quality-method legacy`, `--no-stationary-height-filter` and `--no-per-track-height` (the common plane is estimated from tracks).

Weak candidates may be saved with `ceiling_z_m: null`, meaning their height is not reliable. Ambiguous weak tracks may remain separate candidates for one physical marker. `marker_id` is assigned by sorting and is not stable between runs. Decoded marker codes are not used to merge geometry. See [height validation](docs/marker_height_block_cv.md).

## Sensor geometry

Marker profile selection is independent of sensor calibration:

- `configs/dephan/` — camera, DePHAN M360 profiles and robot geometry;
- `configs/rplidar/` — camera, RPLIDAR profiles and robot geometry;
- `configs/camera_intrinsics.json` — intrinsics; its path is specified in `camera.config`;
- `configs/cartographer/fliftbot_2d_offline.lua` — main offline Cartographer config; `fliftbot_2d.lua` contains its base settings.

Each sensor set contains `camera.config`, a LiDAR profile and `liftbot_up.config` using schema `fliftbot.component_config.v1`. Coordinates are relative to the robot rotation axis in meters; orientations are in degrees. Physical LiDAR orientation and `mapping_orientation_deg` are separate. Check your robot's mount and camera intrinsics before processing; room type does not determine calibration.

Canonical data must contain `lidar.config`. Camera and robot config are optional; fallbacks are camera `(1.077, -0.274, 1.248)` m, yaw `-90°`, wheelbase `1.34` m. For accurate marker positions, provide measured geometry explicitly.

`--fork-position raised|lowered` defaults to `raised`. For `lowered`, `--lowered-forks-offset-m` (default **0.05 m**) is added to camera.x, lidar.x and wheelbase. Do not apply it again if the config already describes the lowered-fork geometry. `--camera-x/y/z`, `--camera-roll/pitch/yaw`, `--lidar-x/y/z`, `--lidar-roll/pitch/yaw`, `--wheelbase` and `--mapping-yaw` override config values. Nonzero LiDAR roll/pitch is unsupported in 2D.

Legacy sidecar `--camera-position-file /data/camera.txt` stores coordinates in **centimeters** on line 1 and roll/pitch[/yaw] in **radians** on line 2. If `camera.config` is present, coordinates come from the config and roll/pitch from the sidecar; explicit `--camera-*` options are then applied.

## Full run from raw data

```bash
python src/map_build/build_from_raw.py \
  --scan /data/scan.m360 --odometry /data/move_logger.log \
  --camera-config configs/dephan/camera.config \
  --lidar-config configs/dephan/lidar_platform_up.config \
  --robot-config configs/dephan/liftbot_up.config \
  --canonical-output /data/recordings/run01/canonical \
  --output /data/results --name run01 \
  --video /data/camera.mp4 --frame-timestamps /data/frame_timestamps.csv \
  --marker-profile warehouse
```

For RPLIDAR, use `/data/scan.rplidar`, `/data/wheel_encoder_data.csv` and the `configs/rplidar/` set. LiDAR format is detected from the file header, not its extension. Without `--video/--frame-timestamps` or `--observations`, marker processing is skipped. `--lidar-only` disables odometry in Cartographer; the encoder file is still required by the canonical contract. Raw input and existing results are not overwritten; choose a new canonical directory for a new conversion.

Instead of video, pass `--observations /data/observations.json`. `--labels2coords /data/labels2coords.json` is optional and is used only for decoding video. Without it, track IDs are saved with `code=-1`. Ground-truth coordinates are not used to build the map or tune geometry.

Camera and LiDAR timestamps must use the same Unix time base. Frame CSV columns: `frame_index,time_take_img_sec`; observations may contain `frame_timestamps` in their JSON, otherwise provide a nearby `frame_timestamps.csv`. Encoder CSV columns: `timestamp_sec,linear_velocity_m_per_s,wheel_angle_rad`. Move logger `.log` columns: `enc_t,enc_v,enc_dgr`, with timestamps `YYYY_MM_DD_HH_MM_SS_microseconds` in Europe/Moscow and steering angle in degrees. `enc_t` values from 1970 are ignored.

M360 conversion defaults to `--m360-point-time-mode packet-host`; experimental timing is `device-linear`. RPLIDAR defaults to `--rplidar-point-time-mode azimuth-device-end`, which reconstructs beam times from azimuth. See `--help` for other modes. `--lidar-start-unix/--lidar-end-unix` are supported for M360; for RPLRAW1, trim the completed canonical run with `scripts/slice_canonical_interval.py`.

## Re-run from canonical data

```bash
python src/map_build/build_from_canonical.py \
  --recording /data/recordings/run01/canonical \
  --output /data/results --name run01 \
  --observations /data/observations.json --marker-profile test_site
```

Configs are read from canonical by default; override any with `--camera-config`, `--lidar-config` or `--robot-config`. Canonical data contains `horizon/*.npz`, `encoder.jsonl`, configs and `conversion_report.json`. NPZ fields are `xy` (N×2, meters), `t` (beam times) and `stamp` (scan time). Packet names preserve time order.

`--encoder-speed-sign -1|1` and `--steering-sign -1|1` set sign conventions. Automatic speed sign: metadata `odometry_kind=log` → `-1`, `csv` → `+1`, otherwise use `lidar.config`. For M360, `mapping_yaw=180` and steering sign `+1` have been validated; RPLIDAR mount yaw is usually `0`. For unusual recording contracts, pass explicit values from a successful run.

`--odometry-time-offset SEC` is added to encoder timestamps; `--marker-time-offset SEC` is added to frame timestamps, otherwise the camera's `time_offset_s` is used. These are separate corrections. Encoder gaps of 0.5–1.5 s are linearly interpolated and reported in `map/run_stats.json`; a gap over 1.5 s during motion is rejected by the validator. Interpolation does not replace a good motion recording.

`--dry-run` validates canonical data and creates Cartographer inputs and parameters without running Cartographer. In `build_from_raw.py --dry-run`, raw data is still **converted**. Runs are written to `OUTPUT/YYYYMMDD_HHMMSS_NAME`.

## Recordings from fliftbot_sim

```bash
PYTHONNOUSERSITE=1 /usr/bin/python3 src/map_build/import_sim_recording.py \
  --recording /data/sim_run --output /data/canonical/sim01
PYTHONNOUSERSITE=1 /usr/bin/python3 src/map_build/build_from_canonical.py \
  --recording /data/canonical/sim01 --output /data/results --name sim01 \
  --deploy-output /data/deploy/sim01
```

Import accepts RUN or RUN/lidar, converts the old LiDAR config to the component schema, and copies NPZ plus measured encoder data; GT and global odometry fields are excluded. The source run is unchanged. Times remain in simulation time; physical LiDAR parameters are not applied to simulation data. To live-test the same map, use `fliftbot_lidar_nav/nav.sh sim --map-dir /data/deploy/sim01`. See the [end-to-end guide](../fliftbot_lidar_nav/docs/pipeline.md).

## Reprocess markers only

```bash
python src/map_build/process_markers.py \
  --run-dir /data/results/20261030_120000_run01 \
  --observations /data/observations.json \
  --marker-profile warehouse
```

Trajectory, map, camera sidecars and LiDAR config are taken from the run. If observations are already listed in `run_parameters.json` or saved in `input/video/`, do not pass them again. To use a different source, override `--trajectory`, `--map-dir`, `--camera-position`, `--camera-json` or `--lidar-config`; use `--out-dir` for a separate result. Reprocessing with a new profile requires explicit `--marker-profile`; the default is always `warehouse`.

`--time-offset-s` overrides the saved camera offset. `--camera-config` regenerates sidecars and reads its time offset; saved rays are **not rebuilt**. When calibration changes, recreate observations or use `scripts/rebuild_observation_rays.py`.

Main outputs in `markers/`:

- `marker_points_stored_ray_corrected.json` — XYZ, height quality, tracks and code votes;
- `stored_ray_corrected_map.png`, `stored_ray_corrected_map_closeup.png` — marker maps;
- `run_parameters.json` — final parameters, command, profile contents and SHA-256;
- `markers_map.json`, `markers_map.csv`, `markers_map.png` — pbstream/local/web coordinates, if the run has `web_map/`.

When processing the standard `RUN/markers/`, coordinate exports, previews and `artifacts.json` are updated. With a separate `--out-dir`, only marker results are created and the source bundle is unchanged. Check `status`: `abstained` means the marker map was not accepted (fewer than three candidates or no common plane in the selected mode); a successful CLI exit alone does not mean the marker map was accepted.

## Web map, origin and navigation handoff

A full run creates `map/` with PBStream, occupancy, trajectory and `track.png`; `web_map/` with dark/light JPEGs, metadata and matrices; plus parameters, validation reports and `artifacts.json` with SHA-256. `map/processing.log` and glog files contain Cartographer diagnostics; `map/run_stats.json` contains scan, odometry and constraint counts. Progress is printed in the terminal.

For a manual crop/rotation:

```bash
python src/map_build/edit_web_map.py \
  --map-dir /data/results/RUN/map --output /data/results/RUN/web_map --gui
```

To set the origin during a full run, add `--origin-marker-id marker_001` or `--origin-map-xy X Y`, and optionally `--origin-yaw-deg DEG`. Standalone command:

```bash
python src/map_build/set_map_origin.py \
  --web-map /data/results/RUN/web_map --origin-map-xy 1.0 2.0 --yaw-deg 0
```

This changes the coordinate system; pixels do not move. After editing the web map or origin, rerun `process_markers.py` to update marker coordinates, then validate and package:

```bash
python src/map_build/validate_bundle.py /data/results/RUN --json /data/results/RUN/validation_report.json
python src/map_build/package_bundle.py --run /data/results/RUN --output /data/deploy/run01
```

Alternatively, pass `--deploy-output /data/deploy/run01` to the full run. Deploy contains `map.pbstream`, occupancy, web images, matrices, `map_metadata.json`, `origin_reference.json`, `navigation_config.json` and a SHA-256 manifest. PBStream is required for continuous Cartographer localization; JPEG/PGM do not replace it. Effective LiDAR and odometry calibration is stored in `navigation_config.json`. Validate with `fliftbot_lidar_nav/nav.sh check-map --map-dir /data/deploy/run01`; `live --sensor dephan --map-dir /data/deploy/run01` starts localization. ContinuousNav pose output is controlled by `send_to_navigation:=true|false`. See the [coordinate contract](docs/pipeline_contract.md).

## Validation and layout

```bash
python src/map_build/validate_recording.py /data/recordings/run01/canonical
python src/map_build/validate_bundle.py /data/results/RUN
```

All public tools provide `--help`: `convert_recording.py`, `build_from_raw.py`, `build_from_canonical.py`, `build_map.py`, `build_web_map.py`, `edit_web_map.py`, `process_markers.py`, `set_map_origin.py`, `validate_recording.py`, `validate_bundle.py`, `package_bundle.py` and `import_sim_recording.py`. `scripts/` contains additional analysis and conversion tools with their own CLIs.

```text
src/map_build/                   pipeline stages and shared marker profiles
src/standalone_cartographer/     C++ runner using system Cartographer
src/auto_map/                    YOLO, BoT-SORT, decoder and ONNX model
src/fliftbot_navigation/         CameraModel
src/realtime_mapping_scripts/    raw LiDAR converters
src/fliftbot_mapping/evaluation/ working marker geometry
configs/                         equipment and two marker profiles
scripts/                         helper tools
docs/                            contracts and height-estimation method
```

Videos, raw/canonical recordings, ground truth and results are not included in source. Build outputs, `.venv`, cache and `results/` are excluded by `.gitignore`.
