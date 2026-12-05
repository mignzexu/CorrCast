import os.path as osp


def resolve_checkpoint_path(save_dir, checkpoint_path=None):
    """Find test weights without changing checkpoints from previous releases."""
    if checkpoint_path is not None:
        if not osp.isfile(checkpoint_path):
            raise FileNotFoundError(f'Checkpoint not found: {checkpoint_path}')
        return osp.normpath(checkpoint_path)

    checkpoint_path = osp.join(save_dir, 'checkpoints', 'best.ckpt')
    if osp.isfile(checkpoint_path):
        return checkpoint_path

    parent, experiment = osp.split(osp.normpath(save_dir))
    if experiment == 'CorrCast' or experiment.startswith('CorrCast_'):
        # The uploaded archives still use the previous experiment prefix.
        legacy_experiment = 'STPANet' + experiment[len('CorrCast'):]
        legacy_path = osp.join(parent, legacy_experiment, 'checkpoints', 'best.ckpt')
        if osp.isfile(legacy_path):
            return legacy_path

    raise FileNotFoundError(
        f'Checkpoint not found: {checkpoint_path}. '
        'Place the downloaded weights in this directory or pass --ckpt_path.'
    )
