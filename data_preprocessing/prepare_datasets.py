"""
Laval Photometric 데이터셋 전처리

512×1024 Equirectangular로 맞추고 학습/평가 분할 파일을 만듭니다.
Stage 1 데이터는 prepare_stage1.py를 사용합니다.

사용법:
    python prepare_datasets.py --dataset laval --input_dir /path/to/laval --output_dir /path/to/output
    python prepare_datasets.py --dataset validate --input_dir /path/to/output
    python prepare_datasets.py --dataset laval_split --input_dir /path/to/output --output_json data_splits/laval_split.json
"""

import os
import sys
import json
import argparse
import numpy as np
from tqdm import tqdm
from pathlib import Path

# 프로젝트 루트를 path에 추가
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from skylibs import ezexr
from utils.hdr_utils import log_domain_resize, read_hdr_cdm2

HDR_EXTENSIONS = ('.exr', '.hdr', '.pic')


def _collect_hdr_files(input_dir: str) -> list:
    """대소문자와 상관없이 HDR 파일을 수집합니다."""
    return sorted(p for p in Path(input_dir).rglob('*') if p.is_file() and p.suffix.lower() in HDR_EXTENSIONS)


def prepare_laval_photometric(input_dir: str, output_dir: str, target_resolution: tuple = (512, 1024)):
    """
    Laval Photometric 데이터셋을 512x1024 FP32 EXR로 변환

    EXR은 값을 그대로 쓰고, Radiance(.hdr)는 EXPOSURE와 179 계수를 반영해 cd/m²로 바꿉니다.
    리사이즈는 로그 도메인이므로 Ev와 피크가 줄어듭니다. utils.hdr_utils.log_domain_resize를 참고하세요.

    Args:
        input_dir: Laval 원본 데이터 경로
        output_dir: 변환된 데이터 저장 경로
        target_resolution: (height, width) 형태의 목표 해상도

    Returns:
        processed_count: 새로 처리한 이미지 수
    """
    target_h, target_w = target_resolution
    input_files = _collect_hdr_files(input_dir)
    if len(input_files) == 0:
        print(f"Error: No HDR files found in {input_dir}")
        return 0

    outputs = {}
    for file_path in input_files:
        output_path = Path(output_dir) / file_path.relative_to(input_dir).with_suffix('.exr')
        if output_path in outputs:
            raise ValueError(f'출력 이름이 겹칩니다: {outputs[output_path]} / {file_path}')
        outputs[output_path] = file_path

    print(f"Found {len(input_files)} HDR files in {input_dir}")
    print(f"Target resolution: {target_h}x{target_w}")

    processed_count = 0
    skipped_count = 0
    failed_files = []
    medians = []
    for output_path, file_path in tqdm(outputs.items(), desc="Processing Laval Photometric"):
        if output_path.exists():
            skipped_count += 1
            continue
        try:
            image_hdr = read_hdr_cdm2(str(file_path))
            luminance = 0.2126 * image_hdr[:, :, 0] + 0.7152 * image_hdr[:, :, 1] + 0.0722 * image_hdr[:, :, 2]
            present = luminance > 1e-6
            if present.any():
                medians.append(float(np.median(luminance[present])))
            if image_hdr.shape[0] != target_h or image_hdr.shape[1] != target_w:
                image_hdr = log_domain_resize(image_hdr, target_h, target_w)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            ezexr.imwrite(str(output_path), image_hdr.astype(np.float32), pixeltype='FLOAT')
            processed_count += 1
        except Exception as e:
            print(f"\nError processing {file_path}: {e}")
            failed_files.append(str(file_path))

    if medians:
        print(f"\n이미지별 휘도 중앙값 p10/p50/p90 (cd/m²): {np.percentile(medians, 10):.2f} / {np.percentile(medians, 50):.2f} / {np.percentile(medians, 90):.2f}")
    print(f"\n=== 전처리 결과 ===")
    print(f"전체 파일: {len(input_files)}개, 처리 {processed_count}개, 건너뜀 {skipped_count}개, 실패 {len(failed_files)}개")
    for f in failed_files[:5]:
        print(f"  - {f}")
    return processed_count


def validate_dataset(data_dir: str, expected_shape: tuple = (512, 1024, 3)):
    """
    전처리된 데이터셋의 유효성 검사

    Args:
        data_dir: 데이터셋 경로
        expected_shape: 예상 이미지 형태 (H, W, C)

    Returns:
        valid_count: 유효한 이미지 수
        invalid_files: 유효하지 않은 파일 목록
    """
    hdr_files = _collect_hdr_files(data_dir)

    valid_count = 0
    invalid_files = []

    for file_path in tqdm(hdr_files, desc="Validating"):
        try:
            image = ezexr.imread(str(file_path))

            if image.shape != expected_shape:
                invalid_files.append((str(file_path), f"Shape mismatch: {image.shape}"))
                continue

            if not np.isfinite(image).all():
                invalid_files.append((str(file_path), "Contains NaN or Inf"))
                continue

            if np.min(image) < 0:
                invalid_files.append((str(file_path), f"Negative values: min={np.min(image):.4f}"))
                continue

            valid_count += 1

        except Exception as e:
            invalid_files.append((str(file_path), str(e)))

    print(f"\nValidation Results:")
    print(f"  Valid: {valid_count}/{len(hdr_files)}")
    print(f"  Invalid: {len(invalid_files)}")

    if invalid_files:
        print("\nInvalid files:")
        for path, reason in invalid_files[:10]:
            print(f"  - {path}: {reason}")
        if len(invalid_files) > 10:
            print(f"  ... and {len(invalid_files) - 10} more")

    return valid_count, invalid_files


def make_laval_split(data_dir: str, output_json: str, val_files: int = 100, seed: int = 0,
                     train_list: str = None, test_list: str = None, selected_list: str = None) -> dict:
    """
    Laval 학습/평가 분할을 만듭니다. 같은 prefix(파일명의 '-' 앞)는 한 분할에만 넣습니다.

    - test: test_org.txt의 prefix
    - test_selected: test_selected.txt의 파일 (test의 부분집합)
    - train: train_org.txt의 prefix + 미할당 prefix
    - val: 미할당 prefix 중 val_files장 이상이 될 때까지 무작위로 선택

    Returns:
        split: {'train': [...], 'val': [...], 'test': [...], 'test_selected': [...]}
    """
    def read_list(path):
        with open(path, 'rt') as f:
            return [line.strip().split('.')[0] for line in f if line.strip()]

    train_prefixes = {name.split('-')[0] for name in read_list(train_list or PROJECT_ROOT / 'train_org.txt')}
    test_prefixes = {name.split('-')[0] for name in read_list(test_list or PROJECT_ROOT / 'test_org.txt')}
    selected_stems = set(read_list(selected_list or PROJECT_ROOT / 'test_selected.txt'))

    groups = {}
    for file_path in _collect_hdr_files(data_dir):
        groups.setdefault(file_path.name.split('-')[0], []).append(file_path.name)

    unassigned = sorted(prefix for prefix in groups if prefix not in train_prefixes and prefix not in test_prefixes)
    rng = np.random.default_rng(seed)
    rng.shuffle(unassigned)
    val_prefixes = set()
    count = 0
    for prefix in unassigned:
        if count >= val_files:
            break
        val_prefixes.add(prefix)
        count += len(groups[prefix])

    split = dict(train=[], val=[], test=[], test_selected=[])
    for prefix, names in sorted(groups.items()):
        key = 'test' if prefix in test_prefixes else 'val' if prefix in val_prefixes else 'train'
        split[key].extend(sorted(names))
    split['test_selected'] = [name for name in split['test'] if os.path.splitext(name)[0] in selected_stems]

    os.makedirs(os.path.dirname(os.path.abspath(output_json)), exist_ok=True)
    with open(output_json, 'wt') as f:
        json.dump(split, f, indent=0)
    print({key: len(value) for key, value in split.items()})
    return split


def main():
    parser = argparse.ArgumentParser(description='Laval HDR Dataset Preprocessing')

    parser.add_argument('--dataset', type=str, required=True,
                        choices=['laval', 'validate', 'laval_split'],
                        help='Operation to run')
    parser.add_argument('--input_dir', type=str, required=True,
                        help='Input directory containing HDR files')
    parser.add_argument('--output_dir', type=str, default=None,
                        help='Output directory for processed files')
    parser.add_argument('--output_json', type=str, default=str(PROJECT_ROOT / 'data_splits' / 'laval_split.json'),
                        help='Output path of the split file (laval_split only)')
    parser.add_argument('--height', type=int, default=512,
                        help='Target height (default: 512)')
    parser.add_argument('--width', type=int, default=1024,
                        help='Target width (default: 1024)')

    args = parser.parse_args()

    if args.output_dir is None:
        args.output_dir = args.input_dir + '_processed'

    target_resolution = (args.height, args.width)

    if args.dataset == 'laval':
        prepare_laval_photometric(args.input_dir, args.output_dir, target_resolution=target_resolution)
    elif args.dataset == 'validate':
        validate_dataset(args.input_dir, expected_shape=(*target_resolution, 3))
    elif args.dataset == 'laval_split':
        make_laval_split(args.input_dir, args.output_json)


if __name__ == '__main__':
    main()
