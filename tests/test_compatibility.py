"""Settings and model names of earlier versions (and of programs built on mlgidDETECT, e.g. mlgidBASE) must not
break a run: they are replaced or ignored, with one line in the log."""
import logging

from mlgiddetect.configuration import Config
from mlgiddetect.inference import inference
from mlgiddetect.utils import path_utils


def _write(tmp_path, text):
    path = tmp_path / 'config.yaml'
    path.write_text(text)
    return str(path)


def test_unknown_settings_are_ignored_with_a_warning(tmp_path, caplog):
    path = _write(tmp_path, "MODEL:\n  TYPE: 'faster_rcnn'\nPOSTPROCESSING:\n  TTA: False\n  SCORE: 0.3\n"
                            "PREPROCESSING:\n  LINEAR_CONTRAST: True\n")
    with caplog.at_level(logging.WARNING):
        config = Config(path)
    assert config.MODEL_TYPE == 'faster_rcnn' and config.POSTPROCESSING_SCORE == 0.3
    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 1
    assert 'POSTPROCESSING.TTA' in warnings[0] and 'PREPROCESSING.LINEAR_CONTRAST' in warnings[0]
    assert 'SCORE' not in warnings[0] and 'TYPE' not in warnings[0]


def test_known_settings_give_no_warning(tmp_path, caplog):
    path = _write(tmp_path, "MODEL:\n  TENSORRT: True\n  ONNX_BASE: base\nGEO:\n  QXY_RANGE: [-3, 3]\nROI:\n"
                            "  ANGLE_RANGE: [10, 80]\nINPUT:\n  DATASET: a.h5\n  LABELED: True\nOUTPUT:\n  FOLDER: ./o\n"
                            "PREPROCESSING:\n  WINDOW_MODE: sliding\n")
    with caplog.at_level(logging.WARNING):
        Config(path)
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]


def test_the_config_files_of_the_repository_have_no_unknown_settings(caplog):
    from pathlib import Path
    with caplog.at_level(logging.WARNING):
        Config(str(Path(__file__).resolve().parent.parent / 'faster_rcnn.yaml'))
    assert not [r for r in caplog.records if 'Unknown settings' in r.getMessage()]


def test_removed_model_names_are_replaced_with_a_warning(monkeypatch, caplog):
    monkeypatch.setattr(path_utils, 'get_named_model_path', lambda config, key: f'/cache/{key}.onnx')
    monkeypatch.setattr(path_utils, 'get_model_path', lambda config: '/cache/dino.onnx')
    monkeypatch.setattr(inference, '_warned_removed', set())
    config = Config()
    with caplog.at_level(logging.WARNING):
        assert inference._resolve_onnx(config, 'ssl_pretrain') == '/cache/base_newbox.onnx'
        assert inference._resolve_onnx(config, 'ssl_pretrain') == '/cache/base_newbox.onnx'
        assert inference._resolve_onnx(config, 'dino_old') == '/cache/dino.onnx'
        config.MODEL_ONNX_BASE = 'dino_old'
        assert inference._base_model_path(config) == '/cache/dino.onnx'
    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 2            #once per name
    assert "'ssl_pretrain'" in warnings[0] and "'base_newbox'" in warnings[0]
    assert "'dino_old'" in warnings[1]


def test_a_removed_model_name_in_an_ensemble_config(monkeypatch):
    """The mlgidBASE example config: ONNX_BASE base, ONNX_ENSEMBLE ssl_pretrain, ensemble on."""
    monkeypatch.setattr(path_utils, 'get_named_model_path', lambda config, key: f'/cache/{key}.onnx')
    monkeypatch.setattr(path_utils, 'get_model_path', lambda config: '/cache/dino.onnx')
    loaded = []
    monkeypatch.setattr(inference, 'Inference', lambda config, model_path=None, **kw: loaded.append(model_path))
    config = Config()
    config.MODEL_ENSEMBLE_ENABLED, config.MODEL_ONNX_ENSEMBLE = True, 'ssl_pretrain'
    inference.load_sessions(config)
    assert loaded == ['/cache/dino.onnx', '/cache/base_newbox.onnx']
