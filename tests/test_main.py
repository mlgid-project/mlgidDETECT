import pytest

from mlgiddetect import main as cli
from mlgiddetect import model_cache


class _Stop(Exception):
    pass


def _config_of(monkeypatch, argv, default_config=None):
    """The config the command would run with (stopped when it gets to loading the models)."""
    seen = {}

    def load_sessions(config):
        seen['config'] = config
        raise _Stop()

    monkeypatch.setattr(cli, 'load_sessions', load_sessions)
    monkeypatch.setattr(cli, 'eval_on_dataset', lambda config, *a: load_sessions(config))
    monkeypatch.setattr(cli.mp, 'set_start_method', lambda *a, **k: None)
    with pytest.raises(_Stop):
        cli.main(argv, default_config)
    return seen['config']


def test_installed_commands_point_to_functions():
    assert callable(cli.main) and callable(model_cache.main)


def test_command_line_input_wins_over_the_config_file(monkeypatch, tmp_path):
    yaml = tmp_path / 'c.yaml'
    yaml.write_text('INPUT:\n  DATASET: set.h5\n  LABELED: True\n')
    assert _config_of(monkeypatch, [], str(yaml)).INPUT_DATASET == 'set.h5'
    config = _config_of(monkeypatch, ['--image_path', 'a.tif', '--onnx_path', 'faster_rcnn'], str(yaml))
    assert config.INPUT_DATASET is None and config.INPUT_IMGPATH == 'a.tif' and config.MODEL_ONNX_BASE == 'faster_rcnn'


def test_without_a_config_file_and_without_input(monkeypatch):
    assert _config_of(monkeypatch, ['--image_path', 'a.tif']).POSTPROCESSING_CLASSAWARE_NMS
    assert _config_of(monkeypatch, ['--image_path', 'a.tif', '--output_folder', 'out']).OUTPUT_FOLDER == 'out'
    with pytest.raises(SystemExit):
        _config_of(monkeypatch, [])
