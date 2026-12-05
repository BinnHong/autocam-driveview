# AutoCam-DriveView

Reconstruct a drive from synchronized cameras and LiDAR, then view it from a virtual camera. Drag in the viewer to orbit the car and change the downward angle. The renderer also accepts a camera position in vehicle coordinates.

The example below uses the D preset. Its camera faces forward from 7.60 m behind the rear bumper and 6.80 m above the local road, looking down at 29.52°. The unbranded hatchback is generated from project geometry.

[한국어 사용 안내](README.ko.md)

[![Same PandaSet drive in observed mode on the left and with completion and Fixer on the right](media/urban-comparison.jpg)](media/urban-comparison.mp4)

**[Watch the five-second comparison](media/urban-comparison.mp4)** · [Observed view](media/urban-observed.mp4) · [Completed view with Fixer](media/urban-D-fixer.mp4)

The **observed view** is the default. Dark gray means that the available LiDAR and photographs provide insufficient evidence to draw the surface from this angle. This can cover a large part of the road next to the recording vehicle. The center hatchback shows the ego pose. The optional **completed view** estimates the appearance of gaps and can contain doubled vehicles or plausible details from an incorrect surface.

Both videos use the same 50 sensor frames from PandaSet sequence 097 at 10 Hz, with up to four preceding scans (0.4 s) per frame. Source footage by Scale AI, Inc. and Hesai Photonics Technology Co., Ltd. Changes include reprojection, an original vehicle overlay and, in the completed video, gap filling and NVIDIA Fixer V2. [Attribution and terms](THIRD_PARTY_NOTICES.md)

## How the view is made

1. The input adapter aligns LiDAR returns, camera exposures and vehicle poses. The PandaSet adapter reads world-coordinate points. The NVIDIA PAI adapter also compensates for motion during each scan.
2. The default renderer projects nearby LiDAR samples onto the virtual camera and interpolates between samples with compatible depths. A source photograph can color a surface when the range measured from that camera agrees. Where several current cameras qualify, the highest-weight exposure supplies the color. Recent observations can recover small gaps in measured road when their positions and depths agree.
3. Remaining gaps stay dark gray. Each lossless frame has a separate evidence mask for unknown pixels, photographic support, the ego overlay and LiDAR-only returns. The optional Fixer step can change photographic pixels in this mode. The mask protects the other three classes before encoding.
4. Select `--style photo` or the second viewer mode for the completed reconstruction. It can use tracked vehicle measurements, road extrapolation, LaMa and a separate Fixer pass. Both pipelines render offline on a CPU.

## Run

Use Python 3.12 on Linux. The renderer and the optional CPU Fixer use separate environments.

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m unittest discover -v
.venv/bin/python examples/pandaset-097/fetch.py work/data/097
.venv/bin/python render_clip.py work/data/097 097 work/D --dataset pandaset --first-spin 30 --frames 50
.venv/bin/python fixer_video.py work/D work/urban-observed.mp4 --as-rendered --fps 10
```

This produces numbered PNGs, matching masks under `work/D/evidence/`, sensor timings and a five-second MP4. The observed render runs without model weights. See the example measurements and the optional CPU and GPU Fixer workflows. [Reproduction and evaluation](docs/reproduce.md)

For an interactive single-scan example, run `.venv/bin/python sample.py`, then `.venv/bin/python server.py --port 3000` and open `http://localhost:3000/`. The sample downloads separately under the KITTI terms. The server also accepts calibrated live inputs and locally staged PAI recordings. [Viewer and PAI usage](docs/reproduce.md#other-inputs)

## Repository guide

| Path | Role |
| --- | --- |
| `pandaset_clip.py`, `pai.py` | Read calibrated sensor packets from the two supported recording formats |
| `render_clip.py` | Select a contiguous interval, warm up the four-scan history and render D frames |
| `reality.py`, `surfaces.py`, `multiview.py` | Reprojection, depth testing, surface rasterization and observation history |
| `perception.py`, `vehicle_surfaces.py`, `vehicle.py` | Detect and track road users, collect observed vehicle surfaces and draw the ego car |
| `evidence.py` | Label convention and mask enforcement for corrected frames |
| `fixer_video.py`, `tools/fixer_cpu/` | Run upstream GPU inference or the CPU adapter and encode corrected frames |
| `server.py`, `viewer.html` | Inspect new views and diagnostic overlays interactively |
| `examples/pandaset-097/`, `media/` | Pinned input checksums, example media and production manifest |

The README organization takes inspiration from [AutoCam-BEV](https://github.com/BinnHong/autocam-bev). AutoCam-DriveView uses the sensor calibrations supplied with each recording.

## License

Built on NVIDIA Cosmos. The example uses NVIDIA Fixer V2 for its final image enhancement.

Original code, vehicle geometry and project documentation use Apache License 2.0. The PandaSet-derived media use CC BY 4.0 with the PandaSet Dataset Terms. External models and optional data have their own terms. [LICENSE](LICENSE) · [Third-party notices](THIRD_PARTY_NOTICES.md)
