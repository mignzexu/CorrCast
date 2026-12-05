import runpy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

import CorrCast.api.exp as experiment_module
from CorrCast.api import BaseExperiment
from CorrCast.methods import CorrCast, method_maps
from CorrCast.utils import create_parser, update_config
from CorrCast.utils.checkpoint_utils import resolve_checkpoint_path


def make_checkpoint(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.touch()
    return str(path)


@pytest.mark.parametrize('method', [None, 'corrcast', 'CorrCast', 'CORRCAST'])
def test_corrcast_method_name(method):
    argv = [] if method is None else ['--method', method]
    args = create_parser().parse_args(argv)
    assert args.method == 'corrcast'
    assert method_maps[args.method] is CorrCast


def test_corrcast_config():
    root = Path(__file__).resolve().parents[2]
    config = runpy.run_path(str(root / 'configs' / 'CorrCast.py'))
    config = {key: value for key, value in config.items() if not key.startswith('__')}
    args = create_parser().parse_args([])
    update_config(vars(args), config, exclude_keys=['method', 'val_batch_size'])
    assert args.method.lower() == 'corrcast'
    assert args.model_type == 'CorrCast'
    assert 'CorrCast' in create_parser().description


def test_new_checkpoint_directory(tmp_path):
    save_dir = tmp_path / 'CorrCast_5_625_tp'
    expected = make_checkpoint(save_dir / 'checkpoints' / 'best.ckpt')
    assert resolve_checkpoint_path(str(save_dir)) == expected


@pytest.mark.parametrize('suffix', ['', '_5_625_tp', '_2_8125_tp', '_1_40625_tp'])
def test_uploaded_checkpoint_directory(tmp_path, suffix):
    save_dir = tmp_path / ('CorrCast' + suffix)
    expected = make_checkpoint(tmp_path / ('STPANet' + suffix) / 'checkpoints' / 'best.ckpt')
    assert resolve_checkpoint_path(str(save_dir)) == expected
    assert not save_dir.exists()


def test_new_checkpoint_takes_precedence(tmp_path):
    save_dir = tmp_path / 'CorrCast_5_625_tp'
    expected = make_checkpoint(save_dir / 'checkpoints' / 'best.ckpt')
    make_checkpoint(tmp_path / 'STPANet_5_625_tp' / 'checkpoints' / 'best.ckpt')
    assert resolve_checkpoint_path(str(save_dir)) == expected


def test_explicit_checkpoint_takes_precedence(tmp_path):
    save_dir = tmp_path / 'CorrCast_5_625_tp'
    make_checkpoint(save_dir / 'checkpoints' / 'best.ckpt')
    expected = make_checkpoint(tmp_path / 'custom.ckpt')
    assert resolve_checkpoint_path(str(save_dir), expected) == expected


def test_missing_checkpoint(tmp_path):
    with pytest.raises(FileNotFoundError, match='--ckpt_path'):
        resolve_checkpoint_path(str(tmp_path / 'CorrCast_5_625_tp'))


def test_missing_explicit_checkpoint_does_not_fall_back(tmp_path):
    save_dir = tmp_path / 'CorrCast_5_625_tp'
    make_checkpoint(save_dir / 'checkpoints' / 'best.ckpt')
    with pytest.raises(FileNotFoundError, match='missing.ckpt'):
        resolve_checkpoint_path(str(save_dir), str(tmp_path / 'missing.ckpt'))


def test_experiment_loads_uploaded_checkpoint(tmp_path, monkeypatch):
    save_dir = tmp_path / 'CorrCast_5_625_tp'
    checkpoint_path = make_checkpoint(
        tmp_path / 'STPANet_5_625_tp' / 'checkpoints' / 'best.ckpt'
    )
    state_dict = {'model.weight': 'test weight'}
    load = Mock(return_value={'state_dict': state_dict})
    monkeypatch.setattr(experiment_module.torch, 'load', load)
    experiment = BaseExperiment.__new__(BaseExperiment)
    experiment.args = SimpleNamespace(test=True, ckpt_path=None, gpus=[0])
    experiment.save_dir = str(save_dir)
    experiment.method = Mock()
    experiment.data = Mock()
    experiment.trainer = Mock()

    experiment.test()

    load.assert_called_once_with(checkpoint_path, map_location='cuda:0', weights_only=False)
    experiment.method.load_state_dict.assert_called_once_with(state_dict)
    experiment.trainer.test.assert_called_once_with(experiment.method, experiment.data)
    assert experiment.save_dir == str(save_dir)
