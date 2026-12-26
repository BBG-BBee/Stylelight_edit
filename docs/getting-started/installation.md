# 환경 설정

이 가이드는 학습과 추론에 필요한 환경을 Linux(WSL2 포함)에서 구성하는 방법을 설명합니다.

## 요구사항

| 항목 | 버전 | 비고 |
|------|------|------|
| Python | 3.10 | torch 2.7은 Python 3.9 이상 필요 |
| PyTorch | `2.7.1+cu128` | RTX 5090(`sm_120`)에는 CUDA 12.8 빌드가 필요 |
| torchvision | `0.22.1+cu128` | |
| NVIDIA 드라이버 | 570 이상 (5090 기준) | |

torch 2.1 + CUDA 12.1 빌드에는 `sm_120`이 없어 RTX 5090에서 동작하지 않습니다.

---

## 설치

```bash
git clone https://github.com/BBG-BBee/Stylelight_edit.git
cd Stylelight_edit
conda create -n stylelight_cu128 python=3.10
conda activate stylelight_cu128
pip install torch==2.7.1+cu128 torchvision==0.22.1+cu128 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

`requirements.txt`는 버전이 고정되어 있으며, 이 조합으로 시험했습니다.

---

## 확인

```bash
python setup_diagnoze.py
python -B -m pytest tests -q
```

- **`setup_diagnoze.py`:** 마지막 항목 "GPU 아키텍처 지원"이 `[OK]`인지 확인하세요. RTX 5090이면 장치 아키텍처가 `sm_120`으로 나옵니다. nvcc와 GCC 경고는 아래의 custom op를 켤 때만 해당합니다.
- **`pytest`:** 대부분 CPU와 소형 네트워크로 돌며 GPU가 없어도 실행됩니다. GPU가 있으면 512×1024 학습 1스텝까지 시험합니다. 처음 실행하면 AlexNet 가중치를 내려받습니다.

!!! note "`python -B`"
    저장소에 다른 Python 버전(3.7, 3.8, 3.9, 3.14)의 `__pycache__`가 추적되고 있어, 그 버전으로 실행하면 git에 변경으로 잡힙니다. `python -B`로 실행하면 바이트코드를 쓰지 않습니다.

---

## 미리 받을 가중치

| 가중치 | 용도 | 저장 위치 |
|--------|------|-----------|
| VGG16 (`vgg16.pt`) | inversion 구조 손실 | `~/.cache/dnnlib/downloads` (자동) |
| AlexNet (`alexnet-owt-7be5be79.pth`) | L_consist | `~/.cache/torch/hub/checkpoints` (자동) |
| Inception (`inception-2015-12-05.pt`) | FID (`--metrics`로 켤 때) | `~/.cache/dnnlib/downloads` (자동) |
| SwinIR (`001_classicalSR_DF2K_s64w8_SwinIR-M_x2.pth`) | 초해상도 | [직접 다운로드](https://github.com/JingyunLiang/SwinIR/releases/download/v0.0/001_classicalSR_DF2K_s64w8_SwinIR-M_x2.pth) 후 저장소 루트에 두고 `--sr_model`로 지정 |

위의 셋은 처음 쓸 때 자동으로 내려받습니다. 클라우드에서는 학습 도중 실패하지 않도록 저장소 루트에서 다음을 한 번 실행해 미리 받으세요.

```bash
python -B - <<'EOF'
import dnnlib, torchvision
base = 'https://nvlabs-fi-cdn.nvidia.com/stylegan2-ada-pytorch/pretrained/metrics/'
for name in ('vgg16.pt', 'inception-2015-12-05.pt'):
    dnnlib.util.open_url(base + name).close()
torchvision.models.alexnet(weights='DEFAULT')
EOF
```

---

## 따로 설치할 도구

이 환경에 들어 있지 않습니다. 학습 코드를 실행하는 데는 필요 없습니다.

| 도구 | 용도 | 비고 |
|------|------|------|
| [panoLANet](https://github.com/LWT3437/LANet) | Stage 1 pseudo-HDR 변환 | TensorFlow 1.15가 필요해 별도 conda 환경을 씁니다 |
| [evalglare](https://github.com/LBNL-ETA/Radiance) | 추론 결과의 DGP 계산 | Radiance에 들어 있습니다 |

---

## Custom CUDA op (선택)

`torch_utils/ops`의 custom op(`upfirdn2d`, `bias_act`)는 기본적으로 끄고 PyTorch 참조 구현을 씁니다. 결과는 같고, 컴파일러나 CUDA 툴킷 없이 동작합니다.

`STYLELIGHT_CUSTOM_OPS=1`로 켜면 512×1024 학습이 약 33% 빨라집니다(RTX 4070 Laptop에서 장당 1.01초 → 0.68초). 며칠씩 걸리는 본 학습에서는 켜는 것을 권합니다. 이때만 다음이 필요합니다.

```bash
conda install -c conda-forge gxx_linux-64=12
conda install -c nvidia cuda-nvcc=12.8 cuda-cccl
```

`setup_env.py`가 `CUDA_HOME`과 CCCL 헤더 경로를 찾아 설정하고, 학습 스크립트와 `test_lighting.py`가 시작할 때 호출합니다. 빌드에 문제가 있으면 `rm -rf ~/.cache/torch_extensions/` 후 다시 시도하세요. `Unknown CUDA arch` 오류가 나면 `TORCH_CUDA_ARCH_LIST`에 쓰는 GPU만 적으세요(5090은 `12.0`, 4070은 `8.9`).

---

## 문제 해결

| 증상 | 조치 |
|------|------|
| `torch.cuda.is_available()`이 False | `nvidia-smi`로 드라이버를 확인하고, `pip show torch`에서 `+cu128`인지 확인합니다 |
| `no kernel image is available` | PyTorch 빌드에 해당 GPU 아키텍처가 없습니다. `torch==2.7.1+cu128`을 설치합니다 |
| `TorchScript` 또는 `grid_sample` 관련 오류 | 전체 `pytest`를 실행해 어느 단계인지 확인합니다 |
| WSL에서 메모리 부족 (exit 137) | 512×1024 backward를 CPU로 돌리지 마세요. 8GB GPU에서 512×1024 학습은 1스텝 확인까지만 가능합니다 |
| WSL `/mnt` 읽기 `ENOMEM` | 커널이 큰 메모리 블록을 할당하지 못한 것입니다. 7초에 걸쳐 세 번 더 읽어 보고, 그래도 안 되면 멈춥니다. 다른 프로그램을 닫거나 `wsl --shutdown`으로 다시 시작한 뒤 이어서 실행하세요 |
