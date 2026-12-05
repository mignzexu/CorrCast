from pathlib import Path

import pytest
import torch

from CorrCast.methods import CorrCast
from CorrCast.models import CorrCastModel
from CorrCast.modules import CorrCastSubBlock
from CorrCast.utils.checkpoint_utils import resolve_checkpoint_path


def small_model_config():
    return dict(
        in_shape=(2, 1, 8, 16),
        hid_S=4, hid_T=8, N_S=2, N_T=2,
        mlp_ratio=2., drop_path=0.,
    )


def test_corrcast_model_forward():
    model = CorrCastModel(**small_model_config()).eval()
    x = torch.randn(1, 2, 1, 8, 16)
    with torch.no_grad():
        y = model(x)
    assert y.shape == x.shape
    assert torch.isfinite(y).all()
    assert isinstance(model.hid.enc[0].block, CorrCastSubBlock)
    assert 'CorrCastModel' in repr(model)


@pytest.mark.parametrize('aft_seq_length', [1, 2, 3, 4, 5])
def test_corrcast_method_forward(aft_seq_length):
    method = CorrCast(
        **small_model_config(), pre_seq_length=2, aft_seq_length=aft_seq_length,
        dataname='weather_tp_5_625', data_name='tp', metrics=['mse', 'mae'],
    ).eval()
    with torch.no_grad():
        y = method(torch.randn(1, 2, 1, 8, 16))
    assert y.shape == (1, aft_seq_length, 1, 8, 16)
    assert torch.isfinite(y).all()


def test_uploaded_checkpoint_loads_strictly():
    root = Path(__file__).resolve().parents[2]
    try:
        checkpoint_path = resolve_checkpoint_path(str(root / 'work_dirs' / 'CorrCast_5_625_tp'))
    except FileNotFoundError:
        pytest.skip('Download the pretrained 5.625-degree checkpoint to run this test.')

    model = CorrCastModel(
        in_shape=(12, 1, 32, 64), hid_S=32, hid_T=256, N_S=2, N_T=8,
    )
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    state_dict = {
        key.removeprefix('model.'): value
        for key, value in checkpoint['state_dict'].items()
    }
    model.load_state_dict(state_dict, strict=True)
