# End-to-end tests for the code path downstream packages (mlgidBASE) drive:
# Config() -> Inference(config) -> standard_preprocessing -> infer -> standard_postprocessing.
#
# mlgidBASE's CI segfaulted (exit 139) because Inference used to request the CUDA
# execution provider whenever the onnxruntime-gpu wheel was installed, even on
# machines without a GPU/driver. These tests run the real provider selection and a
# real model on every supported Python (and therefore every pinned onnxruntime-gpu
# version), so a regression fails here before it ships to PyPI.

import os
import pytest

from mlgiddetect.configuration import Config
from mlgiddetect.inference import Inference
from mlgiddetect.inference import inference as inference_module
from mlgiddetect.inference import dino_graph, tensorrt_dino
from mlgiddetect.preprocessing import standard_preprocessing
from mlgiddetect.postprocessing import standard_postprocessing
from mlgiddetect.dataloader import load_img_from_disk

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXAMPLE_IMG = os.path.join(REPO_ROOT, 'inputs', 'w4_mapbbr32.tif')


def test_cuda_probe_does_not_crash():
    # Must return a plain bool on any machine, with or without a GPU/driver.
    assert inference_module._cuda_driver_usable() in (True, False)


def test_no_cuda_driver_selects_cpu(monkeypatch):
    # The mlgidBASE CI scenario: onnxruntime-gpu wheel installed (so
    # get_available_providers() lists CUDAExecutionProvider) but no usable
    # driver. Session creation must land on the CPU provider, not crash.
    monkeypatch.setattr(inference_module, '_cuda_driver_usable', lambda: False)
    sess = Inference(Config()).sess
    assert sess.get_providers() == ['CPUExecutionProvider']


def test_force_cpu_wins_over_gpu():
    config = Config()
    config.MODEL_FORCE_CPU = True
    sess = Inference(config).sess
    assert sess.get_providers() == ['CPUExecutionProvider']


def test_provider_selection_matches_environment():
    # With a real driver the CUDA provider must be first (with CPU fallback);
    # without one (e.g. GitHub runners) only CPU may be requested.
    import onnxruntime as rt
    sess = Inference(Config()).sess
    cuda_possible = ('CUDAExecutionProvider' in rt.get_available_providers()
                     and inference_module._cuda_driver_usable())
    if cuda_possible:
        assert sess.get_providers()[0] == 'CUDAExecutionProvider'
        assert 'CPUExecutionProvider' in sess.get_providers()
    else:
        assert sess.get_providers() == ['CPUExecutionProvider']


def test_tensorrt_unavailable_falls_back(monkeypatch):
    def missing(*args):
        raise ImportError('No module named tensorrt')
    monkeypatch.setattr(inference_module, 'TensorRTSession', missing)
    assert inference_module._tensorrt_session('model.onnx', False) is None


def test_tensorrt_flag_is_ignored_on_cpu():
    config = Config()
    config.MODEL_FORCE_CPU = True
    config.MODEL_TENSORRT = True
    sess = Inference(config).sess
    assert sess.get_providers() == ['CPUExecutionProvider']


def test_tensorrt_engine_cache_is_not_reused_for_a_changed_model_or_setting(tmp_path):
    model = tmp_path / 'model.onnx'
    model.write_bytes(b'first')
    path = lambda skip: tensorrt_dino.engine_path(str(model), skip, '10.14.1', 'some GPU')
    first = path(False)
    assert path(False) == first
    assert path(True) != first
    model.write_bytes(b'second version')
    assert path(False) != first


def _backbone_and_encoder_model():
    """A tiny graph with the node names of the dino export that the graph edits rely on."""
    onnx = pytest.importorskip('onnx')
    from onnx import helper
    nodes, tensor = [], 'images'
    for i in range(18):
        name = f'/model/backbone/backbone.0/layers.2/blocks.{i}/Add_1'
        nodes.append(helper.make_node('Relu', [tensor], [f'block{i}'], name=name))
        tensor = f'block{i}'
    for i in range(6):
        prefix = f'/model/transformer/encoder/layers.{i}/self_attn'
        for part in ('Reshape', 'Add', 'Reshape_3', 'Transpose_9', 'output_proj/MatMul'):
            source = [f'{prefix}/Transpose_9_out'] if part == 'output_proj/MatMul' else [tensor]
            nodes.append(helper.make_node('Relu', source, [f'{prefix}/{part}_out'], name=f'{prefix}/{part}'))
        tensor = f'{prefix}/output_proj/MatMul_out'
    value = lambda name: helper.make_tensor_value_info(name, onnx.TensorProto.FLOAT, [1])
    return helper.make_model(helper.make_graph(nodes, 'g', [value('images')], [value(tensor)]))


def test_skip_backbone_blocks():
    model = dino_graph.skip_backbone_blocks(_backbone_and_encoder_model())
    kept = [node for node in model.graph.node if '/layers.2/blocks.' in node.name]
    assert [int(node.name.split('blocks.')[1].split('/')[0]) for node in kept] == list(dino_graph.KEPT_BLOCKS)
    assert [node.input[0] for node in kept] == ['images', 'block0', 'block5', 'block10']


def test_use_plugin_attention():
    model = dino_graph.use_plugin_attention(_backbone_and_encoder_model())
    names = [node.name for node in model.graph.node]
    assert sum(node.op_type == 'MSDA' for node in model.graph.node) == 6
    assert not any(name.endswith('Transpose_9') for name in names)


def _vit_model(num_blocks, also_read=None):
    onnx = pytest.importorskip('onnx')
    from onnx import helper
    value = lambda name: helper.make_tensor_value_info(name, onnx.TensorProto.FLOAT, [1])
    nodes, last = [], 'x'
    for i in range(num_blocks):
        nodes.append(helper.make_node('Relu', [last], [f'out{i}'], name=f'{dino_graph._VIT}{i}/Add_1'))
        last = f'out{i}'
    outputs = [value(last)]
    if also_read is not None:
        nodes.append(helper.make_node('Relu', [f'out{also_read}'], ['tap'], name='/model/neck'))
        outputs.append(value('tap'))
    return helper.make_model(helper.make_graph(nodes, 'g', [value('x')], outputs))


def test_skip_backbone_blocks_of_the_flagship_models():
    model = dino_graph.skip_backbone_blocks(_vit_model(32, also_read=23))
    kept = [int(n.name.split('blocks.')[1].split('/')[0]) for n in model.graph.node if 'blocks.' in n.name]
    assert kept == [i for i in range(32) if i not in dino_graph.VIT_SKIPPED_BLOCKS]


@pytest.mark.parametrize('arguments', [(24,), (40,), (32, 25)])
def test_skip_backbone_blocks_leaves_other_vits_alone(arguments):
    """another depth, or a detector that reads one of the blocks that would be skipped"""
    with pytest.raises(dino_graph.NoSkippableBlocks):
        dino_graph.skip_backbone_blocks(_vit_model(*arguments))


def test_removing_unused_nodes_keeps_what_subgraphs_read():
    onnx = pytest.importorskip('onnx')
    from onnx import helper
    value = lambda name: helper.make_tensor_value_info(name, onnx.TensorProto.FLOAT, [1])
    inner = helper.make_graph([helper.make_node('Relu', ['outer'], ['result'])], 'branch', [], [value('result')])
    nodes = [helper.make_node('Constant', [], ['outer'], value_float=1.0),
             helper.make_node('If', ['flag'], ['out'], then_branch=inner, else_branch=inner)]
    graph = helper.make_graph(nodes, 'g', [value('flag')], [value('out')])
    dino_graph._remove_unused(graph, list(graph.node))
    assert [node.op_type for node in graph.node] == ['Constant', 'If']


def test_graph_edits_reject_an_unknown_model():
    onnx = pytest.importorskip('onnx')
    for edit in (dino_graph.skip_backbone_blocks, dino_graph.use_plugin_attention):
        with pytest.raises(ValueError):
            edit(onnx.ModelProto())


@pytest.mark.parametrize('model_type', ['dino', 'faster_rcnn'])
def test_full_detection_pipeline(model_type):
    # Mirrors mlgidBASE's _detect_test_dino/_detect_test_faster: default config,
    # auto-downloaded model, full preprocess -> infer -> postprocess.
    config = Config()
    config.MODEL_TYPE = model_type
    config.INPUT_IMGPATH = EXAMPLE_IMG

    img_container = load_img_from_disk(config)
    (img_container.converted_polar_image,
     img_container.raw_polar_image,
     img_container.converted_mask) = standard_preprocessing(config, img_container.raw_reciprocal)

    imp = Inference(config)
    raw_results = imp.infer(img_container)
    img_container = standard_postprocessing(img_container, raw_results)

    assert len(img_container.boxes) == len(img_container.scores)
    assert len(img_container.boxes) > 0, f'{model_type} found no peaks in the example image'


def test_model_keywords_and_the_model_type(monkeypatch):
    from mlgiddetect.inference import inference
    from mlgiddetect.utils import path_utils
    monkeypatch.setattr(path_utils, 'get_named_model_path', lambda config, key: f'/cache/{key}.onnx')
    config = Config()
    assert inference._base_model_path(config) == '/cache/dino.onnx'
    config.MODEL_ONNX_BASE = ''                       #an empty form field
    assert inference._base_model_path(config) == '/cache/dino.onnx'
    config.MODEL_ONNX_BASE = 'flagship_newbox'
    assert inference._base_model_path(config) == '/cache/flagship_newbox.onnx'
    #a chosen type wins over a dino keyword of a config file
    config.MODEL_TYPE = 'faster_rcnn'
    assert inference._base_model_path(config) == '/cache/frcnn.onnx'
    config.MODEL_ONNX_BASE = '/some/model.onnx'
    assert inference._base_model_path(config) == '/some/model.onnx'


def test_every_model_with_separate_weights_names_them_after_its_file():
    from mlgiddetect.utils import path_utils
    for key, url in path_utils.MODEL_DATA_URLS.items():
        assert key in path_utils.MODEL_URLS and url.split('?')[0].endswith(f'/{key}.onnx.data')


def test_split_rcnn_cuts_after_the_fixed_shape_part():
    onnx = pytest.importorskip('onnx')
    from onnx import helper
    value = lambda name: helper.make_tensor_value_info(name, onnx.TensorProto.FLOAT, [1, 4])
    nodes = [helper.make_node('Relu', ['image'], ['features'], name='/backbone/body/Relu'),
             helper.make_node('NonZero', ['features'], ['found'], name='/roi_heads/NonZero'),
             helper.make_node('Shape', ['image'], ['size'], name='/transform/Shape')]
    model = helper.make_model(helper.make_graph(nodes, 'g', [value('image')], [value('found'), value('size')]))
    front, tail = dino_graph.split_rcnn(model)
    assert [n.name for n in front.graph.node] == ['/backbone/body/Relu']
    assert [o.name for o in front.graph.output] == ['features']
    assert [n.name for n in tail.graph.node] == ['/roi_heads/NonZero', '/transform/Shape']
    assert [i.name for i in tail.graph.input] == ['image', 'features']
