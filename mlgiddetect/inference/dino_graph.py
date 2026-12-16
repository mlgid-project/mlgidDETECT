"""Edits of the dino ONNX graph, done on the loaded model; the .onnx file is not changed.

Needs only the onnx package. Both edits raise ValueError if the graph is not the dino model they were written for.
"""
#blocks of the third backbone stage that are kept; chosen for the least AP loss on the organic test data
KEPT_BLOCKS = (0, 5, 10, 15)
PLUGIN_DOMAIN = 'giwaxs'


class NoSkippableBlocks(ValueError):
    """The model has another backbone than the Swin-L that the block skipping was made for."""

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


def skip_backbone_blocks(model):
    """Skip 14 of the 18 blocks of the third backbone stage, in place. This changes the detections."""
    graph = model.graph
    nodes = {node.name: node for node in graph.node}
    if any(f'{_STAGE}{i}/Add_1' not in nodes for i in range(_NUM_BLOCKS)):
        raise NoSkippableBlocks('this model does not have the Swin-L backbone that blocks can be skipped in')
    #whoever read the output of a skipped block reads its input instead
    replaced = {}
    for i in range(_NUM_BLOCKS):
        if i not in KEPT_BLOCKS:
            block_input = _output_of(nodes, f'{_STAGE}{i - 1}/Add_1')
            replaced[_output_of(nodes, f'{_STAGE}{i}/Add_1')] = replaced.get(block_input, block_input)
    for node in graph.node:
        for k, name in enumerate(node.input):
            if name in replaced:
                node.input[k] = replaced[name]
    _remove_unused(graph, list(graph.node))
    return model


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
