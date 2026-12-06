# AutoCam-DriveView

Reconstruct a drive from synchronized cameras and LiDAR, then view it from a virtual camera. Drag in the viewer to orbit the car and change the downward angle. The renderer also accepts a camera position in vehicle coordinates.

The example below uses the D preset. Its camera faces forward from 7.60 m behind the rear bumper and 6.80 m above the local road, looking down at 29.52°. The unbranded hatchback is generated from project geometry.

[한국어 사용 안내](README.ko.md)

[![Camera road view on the left and the hybrid D view on the right](media/urban-hybrid-comparison.jpg)](media/urban-hybrid-comparison.mp4)

**[Watch the five-second hybrid D view](media/urban-hybrid.mp4)** · [Side-by-side comparison](media/urban-hybrid-comparison.mp4) · [Camera road view](media/urban-road.mp4) · [Original completed view with Fixer](media/urban-D-fixer.mp4)

The default **hybrid** view uses the original completed reconstruction within a horizontal radius of 12 m around the car. It keeps the appearance of nearby pavement, markings and vehicles, including estimates in blind spots. Beyond that radius, it shows the depth-confirmed surfaces and photographed road from the camera road view. Unsupported distant pixels are black.

The video uses the D preset, 50 consecutive frames from PandaSet sequence 097 at 10 Hz and four preceding scans per frame. For each frame the near region takes its RGB from the original full-frame NVIDIA Fixer result. The far region takes its RGB from the camera road render. The interactive viewer shows the hybrid before the optional Fixer pass. Source footage by Scale AI, Inc. and Hesai Photonics Technology Co., Ltd. [Attribution and terms](THIRD_PARTY_NOTICES.md)

## How the view is made

1. The input adapter aligns LiDAR returns, camera exposures and vehicle poses. The PandaSet adapter reads world-coordinate points. The NVIDIA PAI adapter also compensates for motion during each scan.
2. The default renderer projects nearby LiDAR samples onto the virtual camera and interpolates between samples with compatible depths. A source photograph can color a surface when the range measured from that camera agrees. Where several current cameras qualify, the highest-weight exposure supplies the color. Recent observations can recover small gaps in measured road when their positions and depths agree.
3. In `--style road`, a gap can also take color from a camera that sees the local road. The renderer checks nearby road returns, depth discontinuities, raised obstacles and consistency with photographed pavement. It tries current cameras first, then pose-aligned older exposures. Labels distinguish these projected road pixels from depth-confirmed color and both can receive optional Fixer enhancement. Select `--style observed` to see depth-confirmed output alone.
4. Select `--style photo` or the completed viewer mode for the completed reconstruction. It can use tracked vehicle measurements, road extrapolation, LaMa and a separate Fixer pass. The hybrid renderer uses this completed layer for the near field. All four modes run offline on a CPU.

## Run

Run these commands from the repository root with Python 3.12 on Linux. The renderer and the optional CPU Fixer use separate environments.

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m unittest discover -v
.venv/bin/python -m driveview.enhancement.completion
.venv/bin/python examples/pandaset-097/fetch.py work/data/097
.venv/bin/python -m driveview.pipelines.render_clip work/data/097 097 work/D --dataset pandaset --first-spin 30 --frames 50
.venv/bin/python -m driveview.enhancement.fixer_video work/D work/urban-hybrid-raw.mp4 --as-rendered --fps 10
```

This produces a pre-Fixer MP4, masks in `work/D/evidence/`, full completed frames for Fixer in `work/D/completion/` and sensor timings. Use `--near-radius 8` on the render command for an 8 m near field. The `road` and `observed` modes run without model weights. [Reproduce the hybrid Fixer video](docs/reproduce.md#render-the-sensor-frames)

For an interactive single-scan example, run `.venv/bin/python -m driveview.datasets.kitti`, then `.venv/bin/python -m driveview.web.server --port 3000` and open `http://localhost:3000/`. The sample downloads separately under the KITTI terms. The server also accepts calibrated live inputs and locally staged PAI recordings. [Viewer and PAI usage](docs/reproduce.md#other-inputs)

## Repository guide

```text
driveview/
├── datasets/       KITTI, PandaSet and NVIDIA PAI adapters and camera calibration
├── rendering/      Virtual cameras, surfaces, vehicle geometry and evidence masks
├── perception/     Road-user tracking and static landmarks
├── enhancement/    Image completion, Fixer integration and video encoding
├── pipelines/      Sequence rendering, camera holdout and viewpoint comparison
└── web/            HTTP server and viewer.html
tests/              Regression tests and synthetic sensor fixtures
examples/           Pinned PandaSet inputs, evaluation and release verification
experiments/        Sidewalk reconstruction experiment
tools/fixer_cpu/    Standalone CPU model environment
docs/               Reproduction guide
media/              Demo videos, previews and frame manifest
```

The README organization takes inspiration from [AutoCam-BEV](https://github.com/BinnHong/autocam-bev). AutoCam-DriveView uses the sensor calibrations supplied with each recording.

## License

Built on NVIDIA Cosmos. The completed demo uses NVIDIA Fixer V2 for its final image enhancement.

Original code, vehicle geometry and project documentation use Apache License 2.0. The PandaSet-derived media use CC BY 4.0 with the PandaSet Dataset Terms. External models and optional data have their own terms. [LICENSE](LICENSE) · [Third-party notices](THIRD_PARTY_NOTICES.md)
