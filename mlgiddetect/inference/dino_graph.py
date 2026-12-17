"""Edits of the dino ONNX graph, done on the loaded model; the .onnx file is not changed.

Needs only the onnx package. Both edits raise ValueError if the graph is not the dino model they were written for.
"""
#blocks of the third backbone stage that are kept; chosen for the least AP loss on the organic test data
KEPT_BLOCKS = (0, 5, 10, 15)
PLUGIN_DOMAIN = 'giwaxs'


class NoSkippableBlocks(ValueError):
    """The model has another backbone than the ones the block skipping was made for."""

#the DINOv3 ViT-H+ backbone of the flagship models; the detector reads blocks 15, 23 and 31. Late blocks only:
#skipping early ones destroys the detections
_VIT = '/model/backbone/backbone.0/body/blocks.'
_VIT_NUM_BLOCKS = 32
VIT_SKIPPED_BLOCKS = (22, 24, 25, 26, 27, 28, 29, 30)
_STAGE = '/model/backbone/backbone.0/layers.2/blocks.'
_NUM_BLOCKS = 18
_ENCODER = '/model/transformer/encoder/layers.{}/self_attn'
_NUM_ENCODER_LAYERS = 6


def _output_of(nodes, name):
    if name not in nodes:
        raise ValueError(f'unexpected model: node {name} not found')
    return nodes[name].output[0]


def _names_read(node):
    """The values a node reads, including those that only its subgraphs (If, Loop) refer to."""
    names = set(node.input)
    for attribute in node.attribute:
        for subgraph in ([attribute.g] if attribute.HasField('g') else []) + list(attribute.graphs):
            for inner in subgraph.node:
                names |= _names_read(inner)
    return names


def _remove_unused(graph, nodes):
    """Keep only the given nodes and weights that an output of the graph depends on."""
    needed = {output.name for output in graph.output}
    used = []
    for node in reversed(nodes):
        if needed.intersection(node.output):
            used.append(node)
            needed.update(_names_read(node))
    del graph.node[:]
    graph.node.extend(reversed(used))
    initializers = [tensor for tensor in graph.initializer if tensor.name in needed]
    del graph.initializer[:]
    graph.initializer.extend(initializers)
    del graph.value_info[:]


def _skippable_blocks(graph, nodes):
    """The node name prefix of the backbone blocks and the numbers of the blocks to skip."""
    if all(f'{_STAGE}{i}/Add_1' in nodes for i in range(_NUM_BLOCKS)):
        return _STAGE, [i for i in range(_NUM_BLOCKS) if i not in KEPT_BLOCKS]
    present = [f'{_VIT}{i}/Add_1' in nodes for i in range(_VIT_NUM_BLOCKS + 1)]
    if all(present[:-1]) and not present[-1]:
        #a model whose detector reads one of these blocks must not lose it
        for i in VIT_SKIPPED_BLOCKS:
            output = nodes[f'{_VIT}{i}/Add_1'].output[0]
            if any(output in node.input and not node.name.startswith(f'{_VIT}{i + 1}/') for node in graph.node):
                raise NoSkippableBlocks(f'the detector of this model reads backbone block {i}, which would be skipped')
        return _VIT, VIT_SKIPPED_BLOCKS
    raise NoSkippableBlocks('this model has no backbone that blocks can be skipped in (Swin-L or ViT-H+)')


def skip_backbone_blocks(model):
    """Skip backbone blocks, in place: 14 of the 18 blocks of the third stage of a Swin-L backbone, or 8 of the
    32 blocks of a ViT-H+ backbone. This changes the detections."""
    graph = model.graph
    nodes = {node.name: node for node in graph.node}
    prefix, skipped = _skippable_blocks(graph, nodes)
    #whoever read the output of a skipped block reads its input instead
    replaced = {}
    for i in skipped:
        block_input = _output_of(nodes, f'{prefix}{i - 1}/Add_1')
        replaced[_output_of(nodes, f'{prefix}{i}/Add_1')] = replaced.get(block_input, block_input)
    for node in graph.node:
        for k, name in enumerate(node.input):
            if name in replaced:
                node.input[k] = replaced[name]
    _remove_unused(graph, list(graph.node))
    return model


#the part of faster_rcnn with fixed shapes: backbone, feature pyramid and the convolutions of the region proposals
_RCNN_FRONT = ('/backbone/', '/rpn/head/')


def split_rcnn(model):
    """Cut faster_rcnn into the fixed-shape front part, which TensorRT can run, and the rest, whose tensor sizes
    depend on the detections and which stays in ONNX Runtime. Returns (front, tail); the outputs of the front
    are inputs of the tail."""
    import onnx
    from onnx import helper, shape_inference
    graph = model.graph
    front_nodes = [node for node in graph.node if node.name.startswith(_RCNN_FRONT)]
    if not front_nodes:
        raise ValueError('unexpected model: no faster_rcnn backbone found')
    names = {node.name for node in front_nodes}
    produced = {name for node in front_nodes for name in node.output}
    boundary = []
    for node in graph.node:
        if node.name not in names:
            boundary += sorted(name for name in _names_read(node) if name in produced and name not in boundary)

    front = onnx.ModelProto()
    front.CopyFrom(model)
    del front.graph.output[:]
    front.graph.output.extend(helper.make_tensor_value_info(name, onnx.TensorProto.FLOAT, None) for name in boundary)
    _remove_unused(front.graph, list(front.graph.node))
    front = shape_inference.infer_shapes(front)

    tail = onnx.ModelProto()
    tail.CopyFrom(model)
    for output in front.graph.output:
        dims = [d.dim_value or None for d in output.type.tensor_type.shape.dim]
        tail.graph.input.append(helper.make_tensor_value_info(output.name, onnx.TensorProto.FLOAT, dims or None))
    _remove_unused(tail.graph, [node for node in tail.graph.node if node.name not in names])
    #the image itself is only kept as an input if the rest of the model still reads it
    read = {name for node in tail.graph.node for name in _names_read(node)}
    inputs = [value for value in tail.graph.input if value.name in read]
    del tail.graph.input[:]
    tail.graph.input.extend(inputs)
    return front, tail


def use_plugin_attention(model):
    """Replace the sampling part of the encoder's deformable attention by one giwaxs::MSDA node per layer,
    in place. Only TensorRT with the plugin of tensorrt_dino can run the result."""
    from onnx import helper
    graph = model.graph
    nodes = {node.name: node for node in graph.node}
    plugin_nodes = {}
    for i in range(_NUM_ENCODER_LAYERS):
        prefix = _ENCODER.format(i)
        sampled = _output_of(nodes, f'{prefix}/Transpose_9')
        inputs = [_output_of(nodes, f'{prefix}/Reshape'),       #value  (N, tokens, heads, channels)
                  _output_of(nodes, f'{prefix}/Add'),           #locations (N, queries, heads, levels, points, 2)
                  _output_of(nodes, f'{prefix}/Reshape_3')]     #weights   (N, queries, heads, levels, points)
        consumer = nodes.get(f'{prefix}/output_proj/MatMul')
        if consumer is None or consumer.input[0] != sampled:
            raise ValueError(f'unexpected model: {prefix} has no matching output projection')
        consumer.input[0] = f'{prefix}/MSDA_output'
        plugin_nodes[consumer.name] = helper.make_node(
            'MSDA', inputs, [consumer.input[0]], name=f'{prefix}/MSDA', domain=PLUGIN_DOMAIN,
            plugin_version='1', plugin_namespace=PLUGIN_DOMAIN)
    ordered = []
    for node in graph.node:
        if node.name in plugin_nodes:
            ordered.append(plugin_nodes[node.name])
        ordered.append(node)
    _remove_unused(graph, ordered)
    model.opset_import.append(helper.make_opsetid(PLUGIN_DOMAIN, 1))
    return model
