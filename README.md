# AutoCam-DriveView

Reconstruct a drive from synchronized cameras and LiDAR, then view it from a virtual camera. Drag in the viewer to orbit the car and change the downward angle. The renderer also accepts a camera position in vehicle coordinates.

The example below uses the D preset. Its camera faces forward from 7.60 m behind the rear bumper and 6.80 m above the local road, looking down at 29.52°. The unbranded hatchback is generated from project geometry.

[한국어 사용 안내](README.ko.md)

[![Five seconds of a PandaSet city drive from the elevated D view](media/urban-preview.gif)](media/urban-D-fixer.mp4)

**[Watch the full-resolution video](media/urban-D-fixer.mp4)** · [Pipeline and reproduction](docs/reproduce.md) · [Frame manifest](media/urban-run.json)

The example follows a city intersection in PandaSet sequence 097. It contains 50 consecutive sensor frames at 10 Hz, rendered at 960 × 600. Each frame uses the current scan and four previous scans. NVIDIA Fixer V2 processes all 50 frames independently. The camera images and geometry anchor the road and buildings; close moving vehicles can appear doubled at occlusion boundaries. Surfaces hidden from the sensors are estimates.

Footage adapted from PandaSet by Scale AI, Inc. and Hesai Photonics Technology Co., Ltd. Changes include multi-camera reprojection, the virtual vehicle, gap filling and neural image enhancement. [Dataset terms and attribution](THIRD_PARTY_NOTICES.md)

## How the view is made

1. The input adapter aligns photographs, LiDAR returns and vehicle poses in a common coordinate system. PandaSet provides world-coordinate points. The NVIDIA PAI adapter also compensates for motion during each scan using individual return times.
2. The renderer fits the local road, projects measured surfaces into the virtual camera, and samples calibrated photographs with depth and visibility checks. Recent observations can supply additional road texture and measurements of tracked vehicles. The scene history contains sensor observations.
3. The renderer draws the ego vehicle and fills supported gaps. Fixer enhances each completed RGB frame at 1024 × 576, then restores the 960 × 600 output size. The 10 Hz playback rate describes the recording and the encoded video. The full CPU workflow runs offline.

## Run

Use Python 3.12 on Linux. The renderer and the optional CPU Fixer use separate environments.

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m unittest discover -v
.venv/bin/python completion.py
.venv/bin/python examples/pandaset-097/fetch.py work/data/097
.venv/bin/python render_clip.py work/data/097 097 work/D --dataset pandaset --first-spin 30 --frames 50
```

This produces numbered PNGs and a sensor timing manifest. Follow the CPU or upstream GPU instructions to apply Fixer and encode the five-second MP4. [Reproduce the released video](docs/reproduce.md)

For an interactive single-scan example, run `.venv/bin/python sample.py`, then `.venv/bin/python server.py --port 3000` and open `http://localhost:3000/`. The sample downloads separately under the KITTI terms. The server also accepts calibrated live inputs and locally staged PAI recordings. [Viewer and PAI usage](docs/reproduce.md#other-inputs)

## Repository guide

| Path | Role |
| --- | --- |
| `pandaset_clip.py`, `pai.py` | Read calibrated sensor packets from the two supported recording formats |
| `render_clip.py` | Select a contiguous interval, warm up the four-scan history and render D frames |
| `reality.py`, `surfaces.py`, `multiview.py` | Reprojection, depth testing, surface rasterization and observation history |
| `perception.py`, `vehicle_surfaces.py`, `vehicle.py` | Detect and track road users, collect observed vehicle surfaces and draw the ego car |
| `fixer_video.py`, `tools/fixer_cpu/` | Run upstream GPU inference or the CPU adapter and encode corrected frames |
| `server.py`, `viewer.html` | Inspect new views and diagnostic overlays interactively |
| `examples/pandaset-097/`, `media/` | Pinned input checksums, example media and production manifest |

The README organization takes inspiration from [AutoCam-BEV](https://github.com/BinnHong/autocam-bev). AutoCam-DriveView uses the sensor calibrations supplied with each recording.

## License

Built on NVIDIA Cosmos. The example uses NVIDIA Fixer V2 for its final image enhancement.

Original code, vehicle geometry and project documentation use Apache License 2.0. The PandaSet-derived media use CC BY 4.0 with the PandaSet Dataset Terms. External models and optional data have their own terms. [LICENSE](LICENSE) · [Third-party notices](THIRD_PARTY_NOTICES.md)
