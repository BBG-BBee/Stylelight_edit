# 환경 설정

이 가이드는 학습과 추론에 필요한 환경을 Linux(WSL2 포함)에서 구성하는 방법을 설명합니다.

## 요구사항

| 항목 | 버전 | 비고 |
|------|------|------|
| Python | 3.10 | torch 2.7은 Python 3.9 이상 필요 |
| PyTorch | `2.7.1+cu128` | RTX 5090(`sm_120`)에는 CUDA 12.8 빌드가 필요 |
| torchvision | `0.22.1+cu128` | |
| NVIDIA 드라이버 | 570 이상 (5090 기준) | |

기존 문서의 torch 2.1 + CUDA 12.1 빌드에는 `sm_120`이 없어 RTX 5090에서 동작하지 않습니다.

---

## 설치

```bash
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

`setup_diagnoze.py`는 GPU 아키텍처 지원 여부를 포함해 환경을 점검합니다. 다음 값을 확인하세요.

```python
import torch
torch.cuda.get_arch_list()           # sm_120 포함
torch.cuda.get_device_capability()   # RTX 5090은 (12, 0)
```

테스트는 CPU와 소형 네트워크로 돌며 GPU가 없어도 실행됩니다. 처음 실행하면 AlexNet 가중치를 내려받습니다.

!!! note "`python -B`"
    `__pycache__`가 git에 추적되고 있어 실행만 해도 변경으로 잡힙니다. `python -B`로 실행하면 바이트코드를 쓰지 않습니다. `python -I`는 이 설정을 무시하니 쓰지 마세요.

---

## 미리 받을 가중치

클라우드에서 학습 도중 내려받다 실패하지 않도록 미리 캐시하세요.

| 가중치 | 용도 | 받는 위치 |
|--------|------|-----------|
| VGG16 (`vgg16.pt`) | inversion 구조 손실 | 처음 사용 시 `~/.cache/dnnlib/downloads` |
| AlexNet (`alexnet-owt-7be5be79.pth`) | L_consist | 처음 사용 시 `~/.cache/torch/hub/checkpoints` |
| Inception (`inception-2015-12-05.pt`) | FID (`--metrics`로 켤 때) | 처음 사용 시 `~/.cache/dnnlib/downloads` |
| SwinIR (`001_classicalSR_DF2K_s64w8_SwinIR-M_x2.pth`) | 초해상도 | [직접 다운로드](https://github.com/JingyunLiang/SwinIR/releases/download/v0.0/001_classicalSR_DF2K_s64w8_SwinIR-M_x2.pth) 후 `--sr_model`로 지정 |

---

## Custom CUDA op (선택)

`torch_utils/ops`의 custom op(`upfirdn2d`, `bias_act`)는 기본적으로 끄고 PyTorch 참조 구현을 씁니다. 결과는 같고, 컴파일러나 CUDA 툴킷 없이 동작합니다.

속도 차이를 시험하려면 `STYLELIGHT_CUSTOM_OPS=1`로 켭니다. 이때만 다음이 필요합니다.

```bash
conda install -c conda-forge gxx_linux-64=12
conda install -c nvidia cuda-nvcc=12.8 cuda-cccl
```

`setup_env.py`가 `CUDA_HOME`과 CCCL 헤더 경로를 찾아 설정하고, 학습 스크립트와 `test_lighting.py`가 시작할 때 호출합니다. 빌드에 문제가 있으면 `rm -rf ~/.cache/torch_extensions/` 후 다시 시도하세요.

---

## 문제 해결

| 증상 | 조치 |
|------|------|
| `torch.cuda.is_available()`이 False | `nvidia-smi`로 드라이버를 확인하고, `pip show torch`에서 `+cu128`인지 확인합니다 |
| `no kernel image is available` | PyTorch 빌드에 해당 GPU 아키텍처가 없습니다. `torch==2.7.1+cu128`을 설치합니다 |
| `TorchScript` 또는 `grid_sample` 관련 오류 | 전체 `pytest`를 실행해 어느 단계인지 확인합니다 |
| WSL에서 메모리 부족 (exit 137) | 512×1024 backward를 CPU로 돌리지 마세요. RTX 4070 8GB에서 512×1024는 1스텝 확인까지만 권장합니다 |
| WSL `/mnt` 읽기 `ENOMEM` | 커널의 큰 페이지 할당 실패입니다. 메모리를 비우세요. 데이터 도구는 재시도합니다 |
