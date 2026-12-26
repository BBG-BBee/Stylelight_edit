import pytest

import train_stage1
import train_stage2
from test_dataset_mixed import _tree


@pytest.mark.parametrize('module, setup', [
    (train_stage1, 'setup_stage1_training_kwargs'),
    (train_stage2, 'setup_stage2_training_kwargs'),
])
def test_multi_gpu_is_rejected(module, setup):
    # 데이터나 체크포인트를 확인하기 전에 거부합니다.
    with pytest.raises(module.UserError, match='다중 GPU'):
        getattr(module, setup)(gpus=2)


@pytest.mark.parametrize('batch, expected', [(None, 4), (16, 4), (8, 4), (6, 2), (2, 2)])
def test_stage1_batch_gpu_defaults_to_four(tmp_path, batch, expected):
    _tree(str(tmp_path))
    _desc, args = train_stage1.setup_stage1_training_kwargs(data=str(tmp_path), res=32, batch=batch)
    assert args.batch_gpu == expected and args.batch_size % args.batch_gpu == 0
    _desc, args = train_stage1.setup_stage1_training_kwargs(data=str(tmp_path), res=32, batch=16, batch_gpu=8)
    assert args.batch_gpu == 8


def test_stage1_refuses_to_start_without_a_source(tmp_path):
    _tree(str(tmp_path), counts=dict(structured3d=1, realsee=1))
    with pytest.raises(train_stage1.UserError, match='real'):
        train_stage1.setup_stage1_training_kwargs(data=str(tmp_path), res=32)
    train_stage1.setup_stage1_training_kwargs(data=str(tmp_path), res=32, shares='structured3d=0.5,realsee=0.5')
