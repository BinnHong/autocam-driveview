# AutoCam-DriveView

Reconstruct a drive from synchronized cameras and LiDAR, then view it from a virtual camera. Drag in the viewer to orbit the car and change the downward angle. The renderer also accepts a camera position in vehicle coordinates.

The example below uses the D preset. Its camera faces forward from 7.60 m behind the rear bumper and 6.80 m above the local road, looking down at 29.52°. The unbranded hatchback is generated from project geometry.

[한국어 사용 안내](README.ko.md)

[![The same PandaSet D view with depth-confirmed color on the left and camera road infill on the right](media/urban-road-comparison.jpg)](media/urban-road-comparison.mp4)

**[Watch the road comparison](media/urban-road-comparison.mp4)** · [Camera road D view](media/urban-road.mp4) · [Depth-confirmed D view](media/urban-observed.mp4) · [Completed D view with Fixer](media/urban-D-fixer.mp4)

The default view uses real camera pixels to fill local road where LiDAR is sparse. It first projects surfaces with confirming depth. It then uses the fitted road plane to project photographs into remaining road gaps. Vehicles, buildings and other surfaces keep the original depth checks. Dark gray marks insufficient evidence, including pavement in the cameras’ blind spot. The center hatchback shows the ego pose.

In this drive, camera road infill increases the photographic share of the full screen from 30.83% to 50.81%. Both sides use the same 50 frames of PandaSet sequence 097 at 10 Hz and up to four earlier scans (0.4 s) per frame. The road comparison uses sensor photographs without neural enhancement. Source footage by Scale AI, Inc. and Hesai Photonics Technology Co., Ltd. [Attribution and terms](THIRD_PARTY_NOTICES.md)

## How the view is made

1. The input adapter aligns LiDAR returns, camera exposures and vehicle poses. The PandaSet adapter reads world-coordinate points. The NVIDIA PAI adapter also compensates for motion during each scan.
2. The default renderer projects nearby LiDAR samples onto the virtual camera and interpolates between samples with compatible depths. A source photograph can color a surface when the range measured from that camera agrees. Where several current cameras qualify, the highest-weight exposure supplies the color. Recent observations can recover small gaps in measured road when their positions and depths agree.
3. In `--style road`, a gap can also take color from a camera that sees the local road. The renderer checks nearby road returns, depth discontinuities, raised obstacles and consistency with photographed pavement. It tries current cameras first, then pose-aligned older exposures. Labels distinguish these projected road pixels from depth-confirmed color and both can receive optional Fixer enhancement. Select `--style observed` to see depth-confirmed output alone.
4. Select `--style photo` or the completed viewer mode for the completed reconstruction. It can use tracked vehicle measurements, road extrapolation, LaMa and a separate Fixer pass. All three modes render offline on a CPU.

## Run

Use Python 3.12 on Linux. The renderer and the optional CPU Fixer use separate environments.

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m unittest discover -v
.venv/bin/python examples/pandaset-097/fetch.py work/data/097
.venv/bin/python render_clip.py work/data/097 097 work/D --dataset pandaset --first-spin 30 --frames 50
.venv/bin/python fixer_video.py work/D work/urban-road.mp4 --as-rendered --fps 10
```

This produces numbered PNGs, matching masks under `work/D/evidence/`, sensor timings and a five-second MP4. Both photographic modes run without model weights. See the example measurements and the optional CPU and GPU Fixer workflows. [Reproduction and evaluation](docs/reproduce.md)

For an interactive single-scan example, run `.venv/bin/python sample.py`, then `.venv/bin/python server.py --port 3000` and open `http://localhost:3000/`. The sample downloads separately under the KITTI terms. The server also accepts calibrated live inputs and locally staged PAI recordings. [Viewer and PAI usage](docs/reproduce.md#other-inputs)

## Repository guide

| Path | Role |
| --- | --- |
| `pandaset_clip.py`, `pai.py` | Read calibrated sensor packets from the two supported recording formats |
| `render_clip.py` | Select a contiguous interval, warm up the four-scan history and render D frames |
| `reality.py`, `surfaces.py`, `multiview.py`, `road_photos.py` | Reprojection, depth testing, surface rasterization and observation history |
| `perception.py`, `vehicle_surfaces.py`, `vehicle.py` | Detect and track road users, collect observed vehicle surfaces and draw the ego car |
| `evidence.py` | Label convention and mask enforcement for corrected frames |
| `fixer_video.py`, `tools/fixer_cpu/` | Run upstream GPU inference or the CPU adapter and encode corrected frames |
| `server.py`, `viewer.html` | Inspect new views and diagnostic overlays interactively |
| `examples/pandaset-097/`, `media/` | Pinned input checksums, example media and production manifest |

The README organization takes inspiration from [AutoCam-BEV](https://github.com/BinnHong/autocam-bev). AutoCam-DriveView uses the sensor calibrations supplied with each recording.

## License

Built on NVIDIA Cosmos. The completed demo uses NVIDIA Fixer V2 for its final image enhancement.

Original code, vehicle geometry and project documentation use Apache License 2.0. The PandaSet-derived media use CC BY 4.0 with the PandaSet Dataset Terms. External models and optional data have their own terms. [LICENSE](LICENSE) · [Third-party notices](THIRD_PARTY_NOTICES.md)
