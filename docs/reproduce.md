# Reproduce the five-second city drive

[English overview](../README.md) · [한국어 사용 안내](../README.ko.md) · [Hybrid comparison](../media/urban-hybrid-comparison.mp4)

## Recording and geometry

| Setting | Value |
| --- | --- |
| Sequence | PandaSet 097 |
| Selected LiDAR records | 30 through 79 inclusive, zero-based |
| Warm-up records | 26 through 29 |
| Cameras | Front, front-left, front-right, left, right and back |
| D view | Yaw 0°, downward pitch 29.5167°, height 6.80 m above road, distance 7.60 m behind the rendered rear bumper |
| Output | 50 frames, 960 × 600, 10 fps, H.264, YUV 4:2:0, 5.00 s |
| Enhancement in the completed video | NVIDIA Fixer V2, one pass per frame, timestep 250, 1024 × 576, no flow stabilization |

PandaSet stores points in world coordinates. Its local rig uses right, forward and up axes. The renderer uses forward, left and up. The adapter reads the provided per-sensor poses, selects the latest available image for each camera and takes LiDAR returns in the 100 ms ending at the packet timestamp. A frame can therefore contain slightly different exposure times. Moving vehicles and newly revealed surfaces are the most common sources of visible ghosting. Each output has four historical observations, about 0.4 s between the oldest and newest scan timestamps. Successive LiDAR timestamps in the selected segment are 99.939 to 100.056 ms apart.

The example downloader reads selected ZIP members from a pinned copy of the dataset and checks every input against SHA-256. It only needs the inputs for this sequence and interval. The LiDAR reader also checks compressed bytes against the published manifest before loading the original Pandas format. [Source archive](https://huggingface.co/datasets/georghess/pandaset/tree/e2e123aea3b3132c67f4b395ec6120f63e190271) · [Dataset terms](../licenses/PandaSet-Terms.txt) · [Input checksums](../examples/pandaset-097/inputs.json)

## Render the sensor frames

The README renders the default hybrid D sequence in `work/D`. The near field uses the original completed reconstruction, including object tracking and available LaMa weights. The cutoff defaults to 12 m, the near-road radius used by the completed renderer. The distance is horizontal in the vehicle frame, measured from the ego center. A measured surface takes priority over the road-plane intersection along the same virtual-camera ray. A ray with neither depth nor ground support stays outside the near field. A LiDAR-only packet displays individual returns.

Keep the numbered RGB frames together with `evidence/`, `completion/` and `sensors.json`. Each hybrid mask identifies its mode in PNG metadata. Label 0 denotes unknown, 1 a depth-confirmed photograph, 2 ego geometry, 3 an intensity return, 4 a camera road sample and 5 the near completed layer. Label 5 may include estimated pavement, paint or objects. Hybrid unknowns are black in the lossless PNG. Unknowns in the separate `road` and `observed` modes use RGB (40, 40, 40).

For the released hybrid video, Fixer sees each full completed frame. Its pixels are copied inside the near region and ego overlay before H.264 encoding. The mask protects far photographic surfaces and black gaps from both inference and optional flow stabilization. If the corresponding completed Fixer PNGs already exist, reuse them directly. Each must be from the same timestamp, pose, resolution and full completed render.

```sh
.venv/bin/python -m driveview.enhancement.fixer_video work/D work/urban-hybrid.mp4 --fixed-frames work/fixed --fps 10
```

To run the CPU model on the hybrid export itself, use the CPU environment below and run the following commands. The upstream GPU wrapper likewise selects frames from `completion/` when passed a hybrid input folder.

```sh
tools/fixer_cpu/.venv/bin/python tools/fixer_cpu/run.py work/D work/hybrid-fixed --all --threads 1
.venv/bin/python -m driveview.enhancement.fixer_video work/D work/urban-hybrid.mp4 --fixed-frames work/hybrid-fixed --fps 10
```

Use an empty output directory for each render. To reproduce the completed video, download the optional verified model files and render the same camera pose and timestamps using `--style photo`. The Fixer examples below use this directory.

```sh
.venv/bin/python -m driveview.enhancement.completion
.venv/bin/python -m driveview.pipelines.render_clip work/data/097 097 work/D-completed --dataset pandaset --first-spin 30 --frames 50 --style photo
```

For a separate `--style road` or `--style observed` render, pass its frame folder as the input to both Fixer and the encoder. Corrected pixels are composited inside the photo-supported mask. The encoder reapplies the current mask after optional stabilization. Keep the lossless masks for analysis because video compression can change the color at an edge.

## Hybrid release verification

Before encoding, all 50 near regions and ego overlays matched the corresponding original Fixer PNGs pixel for pixel. Every supported far pixel matched the camera road render from the same timestamp and every unknown far pixel was RGB (0, 0, 0). Across this sequence the near completed layer covered 62.13% of the image, the ego overlay 2.61%, distant photographed surfaces 17.86% and distant unknowns 17.39%. The moving car on the left retains some doubling from the original completion. H.264 compression can change pixel values along the edge of the black mask.

## Evaluate the observed view

The road pass runs after depth-confirmed projection. It tests nearby LiDAR returns on the fitted local plane, screens for foreground in both views and samples only calibrated camera pixels. At an empty source-depth cell the photograph must resemble nearby measured pavement. The current frame has priority. An older photograph must also have a road return near the sampling position in its own coordinate frame. Similar-colored objects or pavement at a different height can still be misclassified, especially around moving vehicles and abrupt slopes.

```sh
.venv/bin/python -m driveview.pipelines.render_clip work/data/097 097 work/D-road --dataset pandaset --first-spin 30 --frames 50 --style road
.venv/bin/python examples/pandaset-097/evaluate_observed.py work/data/097 work/D-road
```

The 50-frame D-view comparison uses the same sensor inputs, timestamps and camera pose. Percentages are shares of the full screen.

| D-view result | Depth-confirmed | With camera road |
| --- | ---: | ---: |
| Depth-confirmed photograph | 30.83% | 30.83% |
| Additional road photograph | 0% | 19.98% |
| Unknown | 66.56% | 46.58% |
| Ego overlay | 2.61% | 2.61% |

Every newly filled pixel was unknown in the baseline. RGB values and labels outside the added road matched across all 50 lossless frames. Excluding the ego overlay in either frame, 12.13% of screen positions changed between known and unknown in adjacent frames, compared with 11.70% for the depth-confirmed view. Vehicle motion and changes in sensor coverage both affect this measure. The edge of the unknown region can still flicker.

For a check against real RGB, the evaluator withholds all front-camera images from current and historical inputs. It predicts that view from the other five cameras for spins 30, 55 and 79, scoring the upper two thirds at half resolution (960 × 360). The new road pass added 1,205 pixels across the three images, with RGB mean absolute error of 17.52 on a 0–255 scale for those pixels. Coverage rose from 16.33% to 16.45% in that crop. This small sample covers a different viewpoint. The elevated D camera has no recorded reference.

## Apply Fixer on a CPU

Use Linux x86-64, Python 3.12 and a recent CPU with BF16 support. The two model files require approximately 4.3 GB of storage. Use separate directories for different checkpoints, resolutions and input sequences.

```sh
python3.12 -m venv tools/fixer_cpu/.venv
tools/fixer_cpu/.venv/bin/python -m pip install --index-url https://download.pytorch.org/whl/cpu 'torch==2.6.0+cpu'
tools/fixer_cpu/.venv/bin/python -m pip install 'numpy==2.5.5' 'Pillow==13.0.0' 'einops==0.8.2' 'huggingface-hub==2.5.0'
tools/fixer_cpu/.venv/bin/python tools/fixer_cpu/prepare.py
tools/fixer_cpu/.venv/bin/python tools/fixer_cpu/run.py work/D-completed work/fixed --all --threads 1
.venv/bin/python -m driveview.enhancement.fixer_video work/D-completed work/urban-D-fixer.mp4 --fixed-frames work/fixed --fps 10
```

The release used parallel workers, each with one inference thread. Directory mode supports `--workers N --worker I` with a unique index from zero to N−1 for each process. The workers may share an output folder for the same input and settings. Each completed PNG has a checksum receipt. Rerunning a partition reuses frames whose inputs, settings, weights and output checksums match. The adapter uses the full Fixer transformer and fine-tuned tokenizer with PyTorch attention. The model's empty text conditioning permits skipping the bias-free cross-attention output. No training is required. [Fixer model card](https://huggingface.co/nvidia/Fixer/blob/ca20a25b55baa15dfc557db4c9b99168da8c2e14/README.md)

## Apply Fixer using the upstream GPU implementation

Set up the official Fixer inference environment, check out revision `b39dfcaf4eeec90dc943b057ff368c16252c6c6e`, and place the checkpoint and base assets at the paths expected by that checkout. The wrapper invokes the upstream script in its own environment. GPU and CPU kernels can produce different pixels. [Upstream repository](https://github.com/nv-tlabs/Fixer/tree/b39dfcaf4eeec90dc943b057ff368c16252c6c6e)

```sh
.venv/bin/python -m driveview.enhancement.fixer_video work/D-completed work/urban-D-fixer.mp4 \
  --fixer-repo /path/to/Fixer --model-python /path/to/fixer-environment/bin/python \
  --checkpoint /path/to/Fixer/models/pretrained/pretrained_fixer.pkl --fps 10
```

## Verify the release

The manifest gives the input spin, output timing, histories and pixel hashes for all 50 frames. The compressed MP4 has a separate file hash. Lossy video encoding, hardware and library changes can affect exact bytes. To verify the checked-in MP4 with the renderer environment, run the following command.

```sh
.venv/bin/python examples/verify_video.py media/urban-D-fixer.mp4 media/urban-run.json
```

To build all three release assets from a full run using the CPU settings above, install the FFmpeg command-line tool and run the packaging script. It verifies each encoded frame against the corrected PNG, writes the checksum manifest and creates the animated preview.

```sh
.venv/bin/python examples/pandaset-097/package.py work/D-completed work/fixed work/media
```

For the released sequence, all 50 decoded presentation times match the 0.1 s grid. The largest frame-average RGB difference between the H.264 decode and its corresponding lossless Fixer PNG was 1.71 on a 0–255 scale. This measures encoding loss. The elevated camera has no directly recorded reference image. Repackaging the same corrected PNGs produced byte-identical MP4 and GIF files.

## Other inputs

For an authorized NVIDIA PAI dataset, set `CLIP_ID` to the chosen dataset UUID. The adapter expects the calibration tables, ego motion, a LiDAR Parquet file and matching video and timestamp files. Use as many cameras as the selected clip supports. The D-view command below expects a clip with four prior scans available at the chosen position. [PAI SDK](https://github.com/NVlabs/physical_ai_av) · [Dataset terms](../THIRD_PARTY_NOTICES.md#other-supported-data)

```sh
.venv/bin/python -m driveview.datasets.pai "$CLIP_ID" work/pai --cameras \
  camera_front_wide_120fov camera_front_tele_30fov camera_cross_left_120fov \
  camera_cross_right_120fov camera_rear_left_70fov camera_rear_right_70fov camera_rear_tele_30fov
.venv/bin/python -m driveview.pipelines.render_clip work/pai "$CLIP_ID" work/pai-D --first-spin 39 --frames 50
.venv/bin/python -m driveview.web.server --data work/pai --clip "$CLIP_ID" --port 3000
```

The viewer also accepts packets through `POST /frame`. Each packet carries a timestamp in microseconds, XYZ points in meters and an intensity per return. Optional camera fields carry an image, pinhole intrinsics and a camera-to-ego transform. Use `GET /view.png` for the rendered image and `GET /status` for the current packet. The extended Korean guide covers the controls, rendering modes, sensor schema and camera holdout experiment. [Extended guide](../README.ko.md)
