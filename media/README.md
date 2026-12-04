# Urban D-view demonstration

[Full-resolution MP4](urban-D-fixer.mp4) · [Animated preview](urban-preview.gif) · [Frame manifest](urban-run.json)

All three files relate to sequence 097 of PandaSet by Scale AI, Inc. and Hesai Photonics Technology Co., Ltd. The example uses spins 30–79 with four preceding spins for initialization. The MP4 contains 50 consecutively observed frames at 10 fps. The preview shows the same sequence at a reduced size.

The original camera images and LiDAR point clouds were transformed into a virtual-camera view. The project combined past observations, filled gaps, added an original vehicle and applied NVIDIA Fixer V2 to all frames. A car passing on the left can appear in multiple positions near an occlusion boundary. The result is a reconstruction.

Source data and these adaptations are distributed under CC BY 4.0 with the additional PandaSet Dataset Terms. [Source](https://huggingface.co/datasets/georghess/pandaset/tree/e2e123aea3b3132c67f4b395ec6120f63e190271) · [Attribution](../THIRD_PARTY_NOTICES.md) · [CC BY 4.0](../licenses/CC-BY-4.0.txt) · [PandaSet terms](../licenses/PandaSet-Terms.txt)
