"""TensorRT inference (MODEL.TENSORRT), in half precision.

For faster_rcnn only the backbone and the region proposal convolutions run in TensorRT, the rest of the model
works on data dependent tensor sizes and stays in ONNX Runtime.

For the dino models, the slowest part of the model under TensorRT, the deformable attention sampling of the encoder, is replaced
by one custom CUDA kernel with the same results. Needs the tensorrt Python bindings, onnx and cupy.
"""
import hashlib
import logging
import os
import sys
from pathlib import Path

import numpy as np

from mlgiddetect.inference import dino_graph
from mlgiddetect.utils import path_utils

#one thread per (query, head): weighted sum of 16 bilinear samples of a feature vector,
#equivalent to torch grid_sample(align_corners=False, padding_mode='zeros')
_KERNEL_SOURCE = r'''
#include <cuda_fp16.h>
#define D 32
extern "C" __global__ void msda(const half* __restrict__ value, const LOC* __restrict__ loc, const WEIGHT* __restrict__ weight,
                                const int* __restrict__ shapes, float* __restrict__ out, const int queries, const int M,
                                const int L, const int P, const int queries_per_image, const int tokens_per_image) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= queries * M) return;
    const int q = idx / M, m = idx % M;
    float acc[D]; for (int c = 0; c < D; ++c) acc[c] = 0.f;
    int start = (q / queries_per_image) * tokens_per_image;
    for (int l = 0; l < L; ++l) {
        const int H = shapes[2*l], W = shapes[2*l+1];
        for (int p = 0; p < P; ++p) {
            const int k = ((q*M + m)*L + l)*P + p;
            const float w = (float)weight[k];
            const float x = (float)loc[2*k] * W - 0.5f, y = (float)loc[2*k+1] * H - 0.5f;
            const float x0f = floorf(x), y0f = floorf(y);
            const int x0 = (int)x0f, y0 = (int)y0f;
            const float fx = x - x0f, fy = y - y0f;
            for (int dy = 0; dy < 2; ++dy) for (int dx = 0; dx < 2; ++dx) {
                const int xi = x0 + dx, yi = y0 + dy;
                if (xi < 0 || yi < 0 || xi >= W || yi >= H) continue;
                const float a = w * (dx ? fx : 1.f - fx) * (dy ? fy : 1.f - fy);
                const uint4* u = reinterpret_cast<const uint4*>(value + ((size_t)(start + yi*W + xi)*M + m)*D);
                const uint4 t[4] = {u[0], u[1], u[2], u[3]};        // one tap = 64 bytes, four 16 byte loads
                const half2* h = reinterpret_cast<const half2*>(t);
                for (int c = 0; c < D; c += 2) { const float2 f = __half22float2(h[c/2]); acc[c] += a*f.x; acc[c+1] += a*f.y; }
            }
        }
        start += H*W;
    }
    for (int c = 0; c < D; ++c) out[(size_t)idx*D + c] = acc[c];
}
'''
_plugin_registered = False


def _import_tensorrt():
    """Import TensorRT, with either the 'tensorrt' package or only the NVIDIA libs + bindings wheels."""
    try:
        import tensorrt_libs  # noqa: F401  (importing it loads the TensorRT libraries of the pip package)
    except ImportError:
        pass  # a system-wide TensorRT installation works as well
    try:
        import tensorrt
        import tensorrt.plugin
    except ImportError:
        import tensorrt_bindings as tensorrt
        sys.modules['tensorrt'] = tensorrt
        import tensorrt_bindings.plugin
        sys.modules['tensorrt.plugin'] = tensorrt_bindings.plugin
    return tensorrt


def _register_plugin(trt):
    """Make the sampling kernel known to TensorRT as the operator giwaxs::MSDA."""
    global _plugin_registered
    if _plugin_registered:
        return
    import cupy as cp
    plugin = sys.modules['tensorrt.plugin']
    types = {trt.DataType.HALF: ('half', cp.float16), trt.DataType.FLOAT: ('float', cp.float32)}
    kernels, level_shapes = {}, {}

    def as_cupy(tensor):
        dtype = types[tensor.dtype][1]
        shape = tuple(tensor.shape)
        memory = cp.cuda.UnownedMemory(tensor.data_ptr, int(np.prod(shape)) * np.dtype(dtype).itemsize, tensor)
        return cp.ndarray(shape, dtype=dtype, memptr=cp.cuda.MemoryPointer(memory, 0))

    @plugin.register(f'{dino_graph.PLUGIN_DOMAIN}::MSDA')
    def msda_descriptor(value: plugin.TensorDesc, loc: plugin.TensorDesc, weight: plugin.TensorDesc) -> plugin.TensorDesc:
        n, queries, heads = loc.shape_expr[0], loc.shape_expr[1], loc.shape_expr[2]
        return plugin.from_shape_expr((n, queries, value.shape_expr[2] * value.shape_expr[3]), value.dtype)

    @plugin.impl(f'{dino_graph.PLUGIN_DOMAIN}::MSDA')
    def msda_run(value, loc, weight, outputs, stream):
        with cp.cuda.ExternalStream(stream):
            v, l, w, out = as_cupy(value), as_cupy(loc), as_cupy(weight), as_cupy(outputs[0])
            images, queries_per_image, heads, levels, points, _ = l.shape
            queries, tokens = images * queries_per_image, v.shape[-3]
            if tokens not in level_shapes:
                #four feature levels of a 1:2 image, each half the size of the previous one
                height = round((tokens * 32 / 85) ** 0.5)
                sizes = [size for i in range(4) for size in (height >> i, (2 * height) >> i)]
                if levels != 4 or sum(h * w_ for h, w_ in zip(sizes[::2], sizes[1::2])) != tokens:
                    raise ValueError(f'unsupported feature map sizes for {tokens} tokens')
                level_shapes[tokens] = cp.asarray(np.array(sizes, np.int32))
            v = v.astype(cp.float16, copy=False)
            key = (types[loc.dtype][0], types[weight.dtype][0])
            if key not in kernels:
                source = _KERNEL_SOURCE.replace('LOC*', f'{key[0]}*').replace('WEIGHT*', f'{key[1]}*')
                kernels[key] = cp.RawKernel(source, 'msda', options=('--use_fast_math',))
            result = out if out.dtype == cp.float32 else cp.empty(out.shape, cp.float32)
            kernels[key](((queries * heads + 127) // 128,), (128,), (
                v, l, w, level_shapes[tokens], result, cp.int32(queries), cp.int32(heads), cp.int32(levels),
                cp.int32(points), cp.int32(queries_per_image), cp.int32(tokens)))
            if result is not out:
                out[...] = result.astype(out.dtype)

    _plugin_registered = True


def engine_path(model_path, skip_blocks, trt_version, gpu_name):
    """Where the compiled engine of one model is cached.

    The name changes with the model file, SKIP_BLOCKS, the code that builds the engine, the TensorRT version and the GPU,
    so an engine that does not fit any more is never loaded."""
    #models over 2 GB keep their weights in a second file
    files = [str(model_path)] + [name for name in (f'{model_path}.data', f'{model_path}_data') if os.path.exists(name)]
    stats = '|'.join(f'{os.stat(name).st_size}|{os.stat(name).st_mtime_ns}' for name in files)
    code = Path(__file__).read_bytes() + Path(dino_graph.__file__).read_bytes()
    key = f'{os.path.abspath(model_path)}|{stats}|{skip_blocks}|{trt_version}|{gpu_name}'
    digest = hashlib.sha256(key.encode() + code).hexdigest()[:16]
    return path_utils.get_data_dir() / 'trt_cache' / f'{Path(model_path).stem}-{digest}' / 'model.engine'


def _build_engine(trt, model_path, skip_blocks, path):
    import onnx
    model = onnx.load(model_path, load_external_data=False)
    tail = None
    if 'pred_logits' in [output.name for output in model.graph.output]:     #dino
        if skip_blocks:
            dino_graph.skip_backbone_blocks(model)
        dino_graph.use_plugin_attention(model)
    else:                                                                   #faster_rcnn
        if skip_blocks:
            raise dino_graph.NoSkippableBlocks('blocks can only be skipped in dino models')
        model, tail = dino_graph.split_rcnn(model)
    logging.info('Building the TensorRT engine (first start only, a few minutes for large models): %s', path)
    logger = trt.Logger(trt.Logger.ERROR)
    builder = trt.Builder(logger)
    network = builder.create_network(0)
    parser = trt.OnnxParser(network, logger)
    #the path tells TensorRT where the weight files are that models over 2 GB keep beside the graph
    if not parser.parse(model.SerializeToString(), os.path.abspath(model_path)):
        errors = '; '.join(str(parser.get_error(i)) for i in range(parser.num_errors))
        raise RuntimeError(f'TensorRT could not read the rewritten model: {errors}')
    builder_config = builder.create_builder_config()
    builder_config.set_flag(trt.BuilderFlag.FP16)
    engine = builder.build_serialized_network(network, builder_config)
    if engine is None:
        raise RuntimeError('TensorRT engine build failed')
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f'{path.name}.{os.getpid()}')
    if tail is not None:
        onnx.save(tail, temporary)
        os.replace(temporary, path.with_name('tail.onnx'))
    temporary.write_bytes(bytes(engine))
    os.replace(temporary, path)     #other processes never see a half written engine


class _Tail:
    """The part of faster_rcnn that runs in ONNX Runtime, fed with the outputs of the engine on the GPU."""

    def __init__(self, path, buffers):
        import onnxruntime as rt
        options = rt.SessionOptions()
        options.log_severity_level = 3
        options.intra_op_num_threads = 1
        self._session = rt.InferenceSession(str(path), sess_options=options,
                                            providers=['CUDAExecutionProvider', 'CPUExecutionProvider'])
        self._buffers = buffers
        self.output_names = [output.name for output in self._session.get_outputs()]

    def run(self, input_feed):
        binding = self._session.io_binding()
        for value in self._session.get_inputs():
            if value.name in self._buffers:
                buffer = self._buffers[value.name]
                binding.bind_input(value.name, 'cuda', 0, np.float32, buffer.shape, buffer.data.ptr)
            else:
                binding.bind_cpu_input(value.name, np.ascontiguousarray(input_feed[value.name], dtype=np.float32))
        for name in self.output_names:
            binding.bind_output(name, 'cpu')
        self._session.run_with_iobinding(binding)
        return binding.copy_outputs_to_cpu()


class TensorRTSession:
    """A compiled engine (for faster_rcnn followed by the rest of the model in ONNX Runtime) with the parts of the onnxruntime.InferenceSession interface that are used here."""

    def __init__(self, model_path, skip_blocks=False):
        trt = _import_tensorrt()
        import cupy as cp
        self._cp = cp
        self.skips_blocks = skip_blocks
        _register_plugin(trt)
        gpu_name = cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)['name'].decode()
        path = engine_path(model_path, skip_blocks, trt.__version__, gpu_name)
        if not path.exists():
            _build_engine(trt, model_path, skip_blocks, path)
        self._runtime = trt.Runtime(trt.Logger(trt.Logger.ERROR))
        self._engine = self._runtime.deserialize_cuda_engine(path.read_bytes())
        if self._engine is None:
            path.unlink()
            raise RuntimeError(f'could not load the TensorRT engine {path}, it was deleted')
        self._context = self._engine.create_execution_context()
        self._stream = cp.cuda.Stream()
        dtypes = {trt.DataType.FLOAT: cp.float32, trt.DataType.HALF: cp.float16}
        self._inputs, self._outputs = {}, {}
        for i in range(self._engine.num_io_tensors):
            name = self._engine.get_tensor_name(i)
            buffer = cp.zeros(tuple(self._engine.get_tensor_shape(name)),
                              dtype=dtypes[self._engine.get_tensor_dtype(name)])
            self._context.set_tensor_address(name, buffer.data.ptr)
            is_input = self._engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT
            (self._inputs if is_input else self._outputs)[name] = buffer
        tail = path.with_name('tail.onnx')
        self._tail = _Tail(tail, self._outputs) if tail.exists() else None

    def get_providers(self):
        return ['TensorrtExecutionProvider']

    def get_inputs(self):
        from types import SimpleNamespace
        return [SimpleNamespace(name=name, shape=list(buffer.shape)) for name, buffer in self._inputs.items()]

    def get_outputs(self):
        from types import SimpleNamespace
        names = self._tail.output_names if self._tail else ('pred_logits', 'pred_boxes')
        return [SimpleNamespace(name=name) for name in names]

    def run(self, output_names, input_feed):
        for name, array in input_feed.items():
            self._inputs[name].set(np.ascontiguousarray(array, dtype=self._inputs[name].dtype))
        self._cp.cuda.get_current_stream().synchronize()
        if not self._context.execute_async_v3(self._stream.ptr):
            raise RuntimeError('TensorRT inference failed')
        self._stream.synchronize()
        if self._tail:
            return self._tail.run(input_feed)
        return [self._outputs[name].get() for name in (output_names or ('pred_logits', 'pred_boxes'))]
