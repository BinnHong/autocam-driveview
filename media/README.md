# Urban D-view demonstration

[Hybrid D view](urban-hybrid.mp4) · [Hybrid comparison](urban-hybrid-comparison.mp4) · [Hybrid still](urban-hybrid-comparison.jpg) · [Camera road comparison](urban-road-comparison.mp4) · [Camera road still](urban-road-comparison.jpg) · [Camera road D view](urban-road.mp4) · [Depth-confirmed vs completed](urban-comparison.mp4) · [Comparison still](urban-comparison.jpg) · [Observed D view](urban-observed.mp4) · [Completed D view with Fixer](urban-D-fixer.mp4)

The footage adapts PandaSet sequence 097 by Scale AI, Inc. and Hesai Photonics Technology Co., Ltd. Each version uses LiDAR spins 30–79, with four preceding spins for initialization. Both show 50 consecutive frames at 10 fps from the same virtual camera. The hatchback is an original ego overlay.

The hybrid comparison shows the previous camera road view on the left and the hybrid output on the right. Within 12 m of the ego center, the hybrid video uses the matching full-frame Fixer result from the completed release. Outside that radius it uses the camera road view with unknown areas rendered black. All stated pixel matches refer to the lossless frames before H.264 encoding.

The road comparison shows the original depth-confirmed view on the left and the same frames with camera-based road infill on the right. Existing projected surfaces and the synthetic ego overlay retain their original colors. The road comparison uses no Fixer pass.

In the separate completion comparison, the left view shows photographed surfaces with supporting depth. The renderer marks insufficient evidence with a uniform dark gray before video compression. The right view fills gaps and applies NVIDIA Fixer V2 to all 50 frames. The passing car on the left of the road illustrates how completion can repeat parts of a moving object. The GIF and frame manifest document the completed release. [Animated preview](urban-preview.gif) · [Completed frame manifest](urban-run.json) · [Measurements](../docs/reproduce.md#evaluate-the-observed-view)

Source data and these adaptations are distributed under CC BY 4.0 with the additional PandaSet Dataset Terms. [Source](https://huggingface.co/datasets/georghess/pandaset/tree/e2e123aea3b3132c67f4b395ec6120f63e190271) · [Attribution](../THIRD_PARTY_NOTICES.md) · [CC BY 4.0](../licenses/CC-BY-4.0.txt) · [PandaSet terms](../licenses/PandaSet-Terms.txt)
