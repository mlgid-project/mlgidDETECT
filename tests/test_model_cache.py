import os

import numpy as np
import onnx
from onnx import helper, TensorProto

from mlgiddetect import model_cache
from mlgiddetect.configuration import Config
from mlgiddetect.inference.inference import Inference


def _tiny_model(path, factor):
    """pred_logits = factor * image, pred_boxes = an empty slice of the image."""
    shape = [1, 1, 4, 8]
    nodes = [helper.make_node('Mul', ['image', 'factor'], ['pred_logits']),
             helper.make_node('Slice', ['image', 'zero', 'zero', 'axis'], ['pred_boxes'])]
    initializers = [helper.make_tensor('factor', TensorProto.FLOAT, [], [factor]),
                    helper.make_tensor('zero', TensorProto.INT64, [1], [0]),
                    helper.make_tensor('axis', TensorProto.INT64, [1], [2])]
    graph = helper.make_graph(nodes, 'g', [helper.make_tensor_value_info('image', TensorProto.FLOAT, shape)],
                              [helper.make_tensor_value_info('pred_logits', TensorProto.FLOAT, shape),
                               helper.make_tensor_value_info('pred_boxes', TensorProto.FLOAT, [1, 1, None, 8])],
                              initializers)
    onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid('', 17)], ir_version=9), path)


def test_model_cache_is_used_while_it_runs(tmp_path, capsys):
    path = str(tmp_path / 'tiny.onnx')
    _tiny_model(path, 3.0)
    config = Config()
    config.MODEL_FORCE_CPU = True
    image = np.arange(32, dtype=np.float32).reshape(1, 1, 4, 8)

    local = Inference(config, model_path=path)
    assert not isinstance(local.sess, model_cache.CachedSession)    #nothing running: as before
    expected = local._run(image)

    model_cache.main(['start', path, '--cpu'])
    try:
        cached = Inference(config, model_path=path)
        assert isinstance(cached.sess, model_cache.CachedSession) and cached.model_type == 'dino'
        for a, b in zip(cached._run(image), expected):
            assert a.dtype == b.dtype and a.shape == b.shape and np.array_equal(a, b) and a.flags.writeable
        assert cached._run(image)[1].size == 0
        capsys.readouterr()
        model_cache.main(['status'])
        status = capsys.readouterr().out
        assert 'tiny.onnx: CPU' in status and 'Memory used: ' in status
        assert ' GB RAM' in status or not os.path.exists('/proc/self/statm')
        os.symlink(path, tmp_path / 'link.onnx')                    #the same file under another name
        assert isinstance(Inference(config, model_path=str(tmp_path / 'link.onnx')).sess, model_cache.CachedSession)

        other = Config()                                            #other settings: loaded here
        other.MODEL_FORCE_CPU = False
        assert not isinstance(Inference(other, model_path=path).sess, model_cache.CachedSession)

        _tiny_model(path, 5.0)                                      #a changed file is not taken from the cache
        os.utime(path, ns=(1, 1))
        assert not isinstance(Inference(config, model_path=path).sess, model_cache.CachedSession)
    finally:
        model_cache.main(['stop'])

    #stopped while in use: the model is loaded here and the run goes on
    assert np.array_equal(cached._run(image)[0], image * 5.0)
    assert not isinstance(cached.sess, model_cache.CachedSession)
    assert not os.path.exists(os.path.join(os.environ['MLGIDDETECT_CACHE_DIR'], 'server.json'))
