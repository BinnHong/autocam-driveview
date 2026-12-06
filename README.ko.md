# AutoCam-DriveView

[English](README.md) · [5초 근거리 보완 · 원거리 관측 영상](media/urban-hybrid.mp4) · [전후 비교](media/urban-hybrid-comparison.mp4) · [도로 보완 D뷰](media/urban-road.mp4) · [깊이 확인 D뷰](media/urban-observed.mp4) · [PandaSet 재현 방법](docs/reproduce.md)

PandaSet 또는 NVIDIA PAI의 카메라와 LiDAR로 주행 장면을 재구성하고, 차량 뒤나 비스듬한 각도에서 본 960×600 이미지를 CPU로 렌더링합니다. 기본 **근거리 보완 · 원거리 관측** 뷰는 차량 중심 반경 12 m 안에 기존 생성 보완 결과를 사용합니다. 그 바깥은 관측한 표면과 카메라로 보완한 도로만 보이고, 근거가 부족한 곳은 검게 표시됩니다. 중앙 차량은 자차 모델입니다. 공개 영상은 근거리에 기존 Fixer 결과를 적용했고, 대화형 뷰어는 Fixer 이전의 합성 결과를 표시합니다.

PAI 주행 뷰어는 기본 구도 D에서 시작합니다. 카메라는 뒷범퍼 뒤 7.60 m, 노면 위 6.80 m에서 진행 방향을 보고 하향각은 29.52°입니다. ‘후방 시점’을 누르면 이 구도로 돌아옵니다. 노면의 사진 이력은 직전 4개 스캔(약 0.4초)을 사용합니다.

현재 카메라 여러 대가 같은 표면을 보면 촬영 각도와 영상 경계를 고려해 한 대의 색을 선택합니다. 현재 사진을 우선 사용하고, 빈 도로는 같은 위치의 노면이 과거에 측정됐을 때 당시의 사진도 사용할 수 있습니다. 차량·연석 가까이와 깊이가 급격히 바뀌는 경계는 보완 대상에서 제외합니다. 각 PNG의 마스크는 미관측(0), 깊이 확인 사진(1), 자차(2), LiDAR 반사점(3), 카메라 도로(4), 근거리 생성 보완(5)을 구분합니다. 기본 모드에서 Fixer는 전체 생성 보완 영상을 입력으로 받고 결과를 근거리와 자차에 적용합니다. 거리 기준은 `--near-radius`로 조절할 수 있습니다.

선택 모드인 **생성 보완 뷰**에서 객체 검출을 켜면 현재 검출된 차량의 라이다 점을 분리합니다. 같은 차량의 직전 네 스캔을 자차 움직임에 맞춰 옮기고, 현재 표면과 깊이가 일치하는 점을 그대로 모아 현재 카메라 사진을 투영합니다. 검출이 끊긴 차량은 이 과정에서 새 표면을 만들지 않습니다.

### D 렌더를 NVIDIA Fixer로 보정해 영상 만들기

`driveview.enhancement.fixer_video`는 번호가 연속된 `frame-00.png`, `frame-01.png` 등의 렌더를 입력받습니다. NVIDIA Fixer V2는 완성된 RGB 프레임을 한 장씩 1024×576에서 보정합니다. 출력 영상은 입력 프레임 크기와 초당 10프레임을 사용합니다. 공식 GPU 환경에서 체크아웃과 체크포인트를 준비한 뒤 실행할 수 있습니다. [NVIDIA 공식 코드](https://github.com/nv-tlabs/Fixer) · [체크포인트](https://huggingface.co/nvidia/Fixer)

```sh
python -m driveview.enhancement.fixer_video render-frames D-fixer.mp4 --fixer-repo /work --checkpoint /work/models/pretrained/pretrained_fixer.pkl
```

CPU나 다른 머신에서 이미 보정한 PNG가 있으면 다음 명령으로 MP4를 만듭니다. 두 폴더의 파일명이 일치해야 합니다. `--stabilize`를 추가하면 OpenCV의 양방향 광류가 일치하는 픽셀에서 이전 보정 프레임의 저주파 색 변화를 일부 반영합니다. 0.4초의 센서 이력으로 만든 프레임을 10Hz에서 이렇게 혼합하면 가장 오래된 센서 입력은 약 0.5초 전입니다. 이 옵션에는 `opencv-python-headless`가 필요합니다.

```sh
.venv/bin/python -m driveview.enhancement.fixer_video render-frames D-fixer.mp4 --fixed-frames corrected-frames
```

## 코드 구조

센서 입력과 카메라 보정은 `driveview/datasets/`, 장면 렌더링은 `driveview/rendering/`, 객체 추적은 `driveview/perception/`에 있습니다. 영상 보정·인코딩은 `driveview/enhancement/`, 시퀀스 처리와 검증은 `driveview/pipelines/`, 웹 서버와 화면은 `driveview/web/`에서 관리합니다. 공통 테스트 데이터와 회귀 테스트는 `tests/`에 있습니다.

## 실행

저장소 루트에서 Python 3.12로 다음 명령을 실행합니다.

```sh
python -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m driveview.datasets.kitti
.venv/bin/python -m unittest -v
.venv/bin/python -m driveview.web.server --port 3000
```

3000 포트에서 뷰어를 열면 KITTI 실측 샘플이 표시됩니다. 드래그나 방향키로 회전할 수 있습니다. 이 샘플은 전방 카메라와 전방 시야의 LiDAR를 담고 있습니다. “KITTI 샘플 처리”는 같은 원시 입력 한 장을 다시 처리합니다. 표시 메뉴에서 **근거리 보완 · 원거리 관측**, **도로 카메라 보완 뷰**, **깊이 확인 뷰**, **생성 보완 뷰**, **LiDAR 관측점**을 전환할 수 있습니다. 생성 보완 뷰는 표면에 카메라 사진을 투영하고, 관측 사이의 빈 픽셀에는 추정한 외관을 사용합니다. LiDAR 관측점 모드에서는 원래 스캔에서 얻은 점만 배경에 그립니다. 중앙 차량은 크기와 방향을 보여 주는 공통 3D 모델입니다.

선택 명령 `.venv/bin/python -m driveview.enhancement.completion`는 보정 영상용 LaMa와 주행 시각화용 YOLOX-S의 공개 ONNX 가중치를 받은 뒤 각각 고정된 SHA-256을 검증합니다. 다운로드한 파일은 `.models/`에 저장됩니다. 가중치가 있으면 CPU에서 프레임별 인페인팅을 실행하고, 없으면 기하 기반 보정만 사용합니다. [모델 설명](https://huggingface.co/Carve/LaMa-ONNX) · [자차 메시 제작 방식](assets/ATTRIBUTION.md)

## 주행 시각화

**LiDAR 스캔**은 실측 반사점을 청색 계열로 그리고 추적 객체의 추정 범위에 들어온 반사점을 주황색으로 강조합니다. 자차 위치와 앞 방향은 평면 화살표로 표시합니다. 희미한 민트색 선은 추정한 차선입니다.

**실사 오버레이**는 전방 광각 카메라 원본에 같은 노출의 2D 검출 모서리와 카메라로 투영한 차선을 겹칩니다. 전방 광각 입력이 없으면 사용 가능한 카메라 중 차량 앞쪽을 향한 각도가 가장 가까운 영상을 사용합니다. 시점은 카메라에 고정됩니다. 두 모드의 PNG는 `style=scan`, `style=camera`로 요청할 수 있습니다.

**3D 모델** 모드에서 밝은 차량은 자차, 회청색 차량과 황토색 보행자는 센서로 검출한 객체입니다. 흰 선은 추정한 차선 경계, 옅은 단차는 LiDAR가 관측한 도로 가장자리입니다.

- YOLOX-S가 각 카메라에서 승용차·트럭·버스·보행자를 검출합니다. 보정된 영상의 검출 상자 속 LiDAR 반사점으로 거리와 방위를 추정하고 겹치는 카메라 관측을 합칩니다. 차종별 대표 크기와 메시를 사용합니다.
- 객체는 차량 자세로 공통 좌표계에 옮겨 거리 기반 할당과 속도 필터로 추적합니다. 가려진 객체는 마지막 관측 후 최대 0.3초 동안 유지합니다. 짧게 본 차량은 앞뒤 방향을 구별하기 어렵습니다.
- 차선은 노면에 투영한 사진에서 주변보다 밝은 가느다란 표시를 찾고 가까운 구간을 직선으로 맞춥니다. 도로 경계는 평평한 노면에서 바깥쪽으로 이어지는 낮은 단차를 찾습니다. 근거가 약한 구간은 비워 두므로 빗물과 가림에 따라 표시 길이가 달라집니다. 흰 선은 추정 경로이며 실제 도색의 실선·점선 구분을 나타내지 않습니다.
- 매 스캔의 센서 데이터와 그때까지의 추적 기록만 사용합니다. YOLOX-S 가중치만 따로 설치할 때는 `.venv/bin/python -m driveview.perception.tracking`를 실행합니다. [YOLOX 공개 모델 및 라이선스](https://github.com/Megvii-BaseDetection/YOLOX)

## NVIDIA Physical AI Autonomous Vehicles

LiDAR와 원하는 카메라가 함께 있는 **같은 클립**을 선택합니다. 공식 데이터셋 사용 권한이 있는 머신에서 아래와 같이 원본 멤버를 준비할 수 있습니다. 준비된 디렉터리를 클라우드 환경으로 가져오면 뷰어는 오프라인으로 실행됩니다. 아래의 CLIP_ID는 선택한 클립 UUID로 바꿉니다.

```sh
.venv/bin/python -m driveview.datasets.pai CLIP_ID /tmp/pai-clip --cameras camera_front_wide_120fov camera_cross_left_120fov camera_cross_right_120fov
.venv/bin/python -m driveview.web.server --data /tmp/pai-clip --clip CLIP_ID --port 3000
```

각 버튼 입력이 LiDAR 한 스캔을 소비합니다. “연속 처리”를 누르면 현재 출력이 완료되는 대로 다음 스캔을 처리합니다. 캘리브레이션은 카메라의 원래 f-theta 모델을 사용합니다. 생성 보완 뷰의 스캔 처리 과정은 다음과 같습니다.

1. Parquet 행에서 Draco 점 좌표, 강도와 점별 타임스탬프를 복원합니다.
2. 점을 센서 좌표에서 차량 좌표로 옮기고, 스캔 완료 시점까지의 차량 자세로 자차 운동을 보정합니다. 마지막 자세 관측부터 스캔 끝까지는 마지막 자세를 유지합니다.
3. 각 카메라에서 스캔 완료 시점 이전의 가장 최근 영상을 고릅니다. 시간 차가 110 ms를 넘으면 해당 카메라를 건너뜁니다. 영상의 노출 시각으로 좌표를 변환하고 가까운 표면의 RGB를 결합합니다.
4. PAI 연속 입력에서는 현재 카메라 사진에 직전 최대 네 스캔(420 ms 이내)의 사진을 추가합니다. 차량 자세로 좌표를 정렬하고 가까운 노면·낮은 연석에서 과거 LiDAR 측정과 일치하는 부분에만 색을 합칩니다. 현재 카메라의 가중치가 높은 곳과 장애물 근처는 제외합니다. 첫 스캔과 자세 이력이 없는 개별 HTTP 입력은 현재 센서 묶음으로 렌더링합니다.
5. 가상 시점에서 가까운 반사점들을 삼각형으로 연결합니다. 노면과 차체 사이처럼 화면에서는 가깝지만 센서에서 본 거리가 크게 달라지는 경계는 잘라냅니다. 사진에 더 가까운 물체가 찍힌 곳은 그 뒤 표면의 색을 합성할 때 제외합니다. 보이는 표면에 카메라 영상을 투영하고, 여러 카메라가 겹치면 촬영 각도와 영상 가장자리까지의 거리로 색을 혼합합니다.
6. 자차 주변 사각지대는 근처에서 관측된 노면의 기울기와 색으로 근사합니다. 원본 사진이 전혀 닿지 않는 노면에는 주변 아스팔트의 명암 대비에 맞춘 미세 질감을 도로 좌표에 고정해 표시합니다. 최근 관측에서 사각지대 양쪽에 폭과 방향이 일치하는 가로 도색이 있으면 두 끝 사이의 모양을 보간합니다. 장애물 주변이나 도색과 모순되는 노면 사진이 있는 구간은 제외합니다. 나머지 가림 영역은 현재 영상의 마스크를 사용해 LaMa로 보정합니다. 자차의 차체·유리·휠에는 현재 카메라 영상의 조명과 반사를 반영합니다. 추정한 픽셀은 다음 프레임의 관측 이력에 넣지 않습니다. 자차는 직접 설계한 무상표 해치백 메시를 사용합니다.

기존에 추출한 데이터도 사용할 수 있습니다. 한 디렉터리에 다음 파일을 둡니다.

| 파일 | 내용 |
| --- | --- |
| camera_intrinsics.parquet, sensor_extrinsics.parquet | 공식 청크 보정표(clip_id 인덱스 포함) 또는 단일 클립의 센서별 보정표 |
| CLIP_ID.egomotion.parquet | timestamp, 위치 x/y/z, 쿼터니언 qx/qy/qz/qw |
| CLIP_ID.lidar_top_360fov.parquet | draco_encoded_pointcloud 안의 점별 timestamp(µs)와 intensity. 구형 RGB 패킹 형식은 reference_timestamp도 사용 |
| CLIP_ID.CAMERA.mp4, CLIP_ID.CAMERA.timestamps.parquet | 카메라별 영상과 프레임 timestamp |

[데이터셋 및 이용 조건](https://huggingface.co/datasets/nvidia/PhysicalAI-Autonomous-Vehicles) · [NVIDIA 공식 개발 키트와 포맷 문서](https://github.com/NVlabs/physical_ai_av/wiki)

### 같은 순간의 정면 근접 사진 비교

아래 명령은 지정한 시각에 도달한 첫 스캔으로 960×600 PNG 33장과 촬영 설정표 `presets.csv`를 만듭니다. 이력을 비교할 수 있도록 직전 스캔 4개가 있는 시각을 지정합니다.

```sh
.venv/bin/python -m driveview.pipelines.near_views /tmp/pai-clip CLIP_ID 5000000 /tmp/near-views
```

정면 구도에서 카메라는 뒷범퍼 뒤 3.60 m에 있습니다. A·B·C는 노면 위 높이(1.85, 2.20, 2.55 m), 1·2·3은 하향각(8°, 12°, 16°)입니다. H0·H2·H4는 현재 스캔에 더하는 직전 스캔 수입니다. B2에는 차량 중심을 기준으로 같은 거리에 카메라를 두고 수평각을 −4°와 +4°로 바꾼 사진도 있습니다.

## 라이브 입력

센서 어댑터에서 `reconstruct(timestamp_us, xyz, intensity, cameras)`를 호출하거나 HTTP로 프레임을 보냅니다. 다음 예시는 LiDAR 두 점만으로 장면 하나를 제출하고 PNG 응답을 저장합니다.

```sh
curl --fail-with-body -H 'Content-Type: application/json' --data '{"timestamp_us":100000,"xyz":[[10,1,1],[10,1.2,1.1]],"intensity":[170,210]}' http://127.0.0.1:3000/frame -o /tmp/frame.png
```

`xyz`는 현재 차량 좌표계(전방 x, 좌측 y, 상방 z, 미터)에서 이미 시각 보정한 점입니다. `intensity`는 점마다 0~255 값 하나입니다. 선택적 `cameras` 배열에 각 영상의 Base64 JPEG/PNG를 `image`, 정류 영상의 3×3 내부행렬을 `K`, 영상 시점에서 현재 차량 좌표계로의 4×4 변환을 `camera_to_ego`로 넣습니다. 왜곡된 PAI 원본은 전용 어댑터를 사용합니다. 카메라 없이 들어온 스캔은 개별 LiDAR 반사점의 강도를 회색으로 표시합니다. 외부 장치가 입력을 보내면 뷰어도 최신 장면으로 갱신됩니다.

`GET /status`는 프레임 번호, 시각, 반사점 수, RGB가 매칭된 점 수를 제공합니다. `GET /view.png?yaw=30&pitch=25`는 최신 장면을 다른 시점에서 렌더링합니다(단위 °). `style=points`를 추가하면 보정 전의 실측점 분포를 확인할 수 있습니다. `GET /view.png?style=driving`은 최신 PAI 주행 시각화를 반환합니다. `POST /next?style=driving`은 다음 스캔을 처리하고 주행 시각화 PNG를 바로 반환합니다. `POST /next`는 근거리 보완 · 원거리 관측 PNG를 반환합니다. `style=road`로 도로 카메라 보완 뷰를 선택할 수 있습니다. `style=observed`로 깊이 확인 뷰를 선택할 수 있습니다. `style=photo`로 생성 보완 뷰를 선택할 수 있습니다. 클립 끝에서는 HTTP 410을 반환합니다.

## 공개 구현에서 참고한 점

| 사례 | 입력에서 화면까지 | 이번 구현과의 관계 |
| --- | --- | --- |
| FaceNinja DIY Tesla FSD Reality View | Argoverse 2 주행 카메라에서 깊이를 추정하고 주행 전체를 Gaussian 지도에 학습합니다. 후방 시점으로 렌더링한 뒤 선택적으로 Difix로 보정합니다. | 후방 시점과 자차 표시를 참고했습니다. 장면을 미리 학습하는 단계는 사용하지 않습니다. |
| Out of Body | ARKit 자세와 단안 깊이를 프레임마다 3D 지도에 누적하고 가상 카메라에서 그립니다. 선택적으로 GPU 서버가 생성 보정을 수행합니다. | 새 입력을 받아 재구성하는 흐름을 참고했습니다. PAI 연속 입력에서는 가까운 노면의 최근 관측도 사용합니다. |

[FaceNinja 구현](https://github.com/faceninjahq/diy-tesla-fsd-reality-view) · [Out of Body 구현](https://github.com/alanfeiyuchang/out-of-body)

## 검증 범위

KITTI 실측 샘플과, 보정 Parquet·MP4·Draco 스캔 두 개를 생성하는 PAI 포맷 테스트를 제공합니다. 테스트는 RGB가 바뀌면 새 렌더가 바뀌는지, 라이브 점 위치 변경이 반영되는지, 미래 차량 자세 변경이 현재 결과에 영향을 주는지 확인합니다. KITTI 샘플의 해시와 출처는 `driveview/datasets/kitti.py`에 있습니다. 샘플은 설치 시 별도로 받습니다.

두 사진 기반 뷰에서 회색은 근거 부족을 뜻합니다. 생성 보완 뷰는 주변 관측과 모델로 외관을 추정합니다. 두 모드 모두 센서 간 촬영 시각 차이로 이동 차량의 경계가 어긋날 수 있습니다. PandaSet 097의 D뷰 50프레임에서 사진으로 표시된 화면 비율은 도로 보완 전 30.83%에서 보완 후 50.81%로 늘었습니다. 회색 영역은 66.56%에서 46.58%로 줄었습니다. 추가된 노면 바깥의 픽셀과 마스크는 모든 프레임에서 일치했습니다. [검증 방법과 범위](docs/reproduce.md#evaluate-the-observed-view)

## 실제 카메라 시점 검증

전방 광각 카메라의 RGB를 현재와 직전 네 스캔에서 제외한 뒤, 해당 카메라의 노출 시각·위치·렌즈 보정값으로 사진을 재투영합니다. 시야 상단 2/3을 절반 해상도로 검사하고, 사진 근거가 부족한 픽셀은 회색으로 표시합니다. 원본 영상은 예측을 모두 저장한 뒤 채점 단계에서 엽니다.

```sh
.venv/bin/python -m driveview.pipelines.camera_holdout /path/to/extracted/clip CLIP_ID /tmp/holdout --start-us 5000000 --frames 50 --display-frame 44
```

`windows.csv`에는 입력 스캔과 정답 사진의 시각이 기록됩니다. `metrics.csv`는 두 시점에 투영한 LiDAR 깊이가 맞는 영역, 그 안의 깊이 경계와 내부, 독립적으로 깊이를 확인할 수 없는 영역으로 나누어 오차를 집계합니다. RGB 평균 절대 오차는 각 그룹의 `rgb_abs_sum` 합을 해당 픽셀 수 합의 세 배로 나눈 값입니다. 지정한 프레임의 표준 보정 결과는 `display-044.png`에 저장됩니다. 프레임별 NPZ의 `rescued`와 `oblique_rgb`에는 약한 입력에서 비스듬한 촬영각 가중치를 완화했을 때 깊이를 확인할 수 있는 픽셀과 그 색상이 들어 있습니다.

[KITTI 실측 샘플 출처](https://github.com/open-mmlab/mmdetection3d/tree/fe25f7a51d36e3702f961e198894580d83c4387b/demo/data/kitti) · [KITTI 데이터 이용 조건](https://www.cvlibs.net/datasets/kitti/)
