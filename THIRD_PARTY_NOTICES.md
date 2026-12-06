# Third-party notices

## Example footage

The files in `media/` are adaptations of **PandaSet**, sequence 097, by **Scale AI, Inc. and Hesai Photonics Technology Co., Ltd.** The sequence includes its own Dataset Terms of Use. They grant CC BY 4.0 with additional terms on privacy, publicity and other matters. Those terms apply to data derived from the dataset. Retain the attribution, link to the license, terms and description of changes when sharing the example. The licensors have not endorsed this project. [Original project](https://github.com/scaleapi/pandaset-devkit) · [Dataset copy used](https://huggingface.co/datasets/georghess/pandaset/tree/e2e123aea3b3132c67f4b395ec6120f63e190271) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) · [Sequence terms](licenses/PandaSet-Terms.txt)

Changes to the example include transforming LiDAR and images from six cameras to an elevated forward-facing view, combining observations from successive scans, and drawing an original unbranded hatchback. The depth-confirmed version marks unsupported regions in gray. The camera road version adds pose-aligned road photographs to gaps in the local pavement. The completed version fills gaps and applies Fixer to each frame. The hybrid video combines that result around the ego vehicle with the camera road view in the distance and marks far unknowns black. The comparison resizes and labels both versions. The GIF preview is resized and color-quantized. The project supplies its contributions to the distributed demo media under CC BY 4.0 subject to the source dataset terms.

## Software and model weights

| Component | Use in AutoCam-DriveView | Upstream terms |
| --- | --- | --- |
| NVIDIA Fixer / Cosmos | Fixer V2 enhancement. The CPU adapter substitutes PyTorch operations for GPU-specific operators in the pinned Cosmos implementation. | [Fixer source, Apache-2.0](https://github.com/nv-tlabs/Fixer/tree/b39dfcaf4eeec90dc943b057ff368c16252c6c6e), [upstream notices](licenses/Fixer-THIRD-PARTY.txt), [Cosmos Predict2 1.0.9](https://pypi.org/project/cosmos-predict2/1.0.9/) |
| NVIDIA Fixer V2 checkpoint and tokenizer | Fetched separately for inference. The official model card identifies the applicable license. | [Model card](https://huggingface.co/nvidia/Fixer/blob/ca20a25b55baa15dfc557db4c9b99168da8c2e14/README.md), [NVIDIA Open Model License](https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-open-model-license/) |
| YOLOX-S | ONNX detector for road users, downloaded from the upstream release. | [YOLOX source and release](https://github.com/Megvii-BaseDetection/YOLOX), [Apache-2.0](https://github.com/Megvii-BaseDetection/YOLOX/blob/main/LICENSE) |
| LaMa | Optional inpainting of gaps; the example uses the FP32 ONNX export. | [Upstream project, Apache-2.0](https://github.com/advimman/lama), [ONNX export model card, Apache-2.0](https://huggingface.co/Carve/LaMa-ONNX/blob/c3c0c9e468934d62e79c329e35d82dd09ff8c444/README.md) |
| NVIDIA Physical AI AV devkit | Calibration and reading an authorized local PAI sequence. | [Devkit, MIT](https://github.com/NVlabs/physical_ai_av) |

Built on NVIDIA Cosmos. NVIDIA's Open Model License states that NVIDIA claims no ownership rights in model outputs and makes the user responsible for their subsequent uses. The PandaSet terms apply to the source drive and the distributed adaptations. [NVIDIA agreement](https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-open-model-license/) · [Agreement text dated October 24, 2025](licenses/NVIDIA-Open-Model.txt) · [Source of that text](https://github.com/NVlabs/GRAIL/blob/2cd24b37f73749a32c8315910ba0759c30fb4c48/imports/SONIC/decoupled_wbc/sim2mujoco/resources/robots/g1/policy/NVIDIA%20Open%20Model%20License)

The project installs its numerical, media and inference libraries as dependencies. Their distributions retain their own copyright notices, licenses and any codec or binary-build terms. Weights, upstream Python wheels and raw sensor recordings are downloaded separately.

## Other supported data

- **NVIDIA PhysicalAI Autonomous Vehicles.** Sections 1–3 of the dataset agreement govern internal use and authorized users. Section 3 includes dataset output and benchmarking results in confidential information. Section 4.6 restricts creating derivative works and hosting or distributing the dataset. The repository provides an adapter for appropriately authorized users. The published demonstration uses PandaSet. [Official dataset agreement](https://huggingface.co/datasets/nvidia/PhysicalAI-Autonomous-Vehicles/blob/6383064e5c0f00cd69426728a334125ba8c8378e/LICENSE.pdf)
- **KITTI.** The optional viewer example retrieves a KITTI sample from the OpenMMLab repository at a pinned revision. KITTI distributes its datasets under CC BY-NC-SA 3.0. Consult KITTI for commercial licensing. [KITTI terms](https://www.cvlibs.net/datasets/kitti/) · [Sample location](https://github.com/open-mmlab/mmdetection3d/tree/fe25f7a51d36e3702f961e198894580d83c4387b/demo/data/kitti) · [CC BY-NC-SA 3.0](https://creativecommons.org/licenses/by-nc-sa/3.0/)

## Original vehicle and project sources

The hatchback in the example is generated by the project. The original renderer, vehicle generator, adapters and documentation are provided under Apache-2.0. Historical asset credits are recorded separately. [Project license](LICENSE) · [Vehicle attribution](assets/ATTRIBUTION.md)
