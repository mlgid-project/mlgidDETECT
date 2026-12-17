# mlgidDETECT
[![Python version](https://img.shields.io/badge/python-3.9%7C3.10%7C3.11%7C3.12%7C3.13%7C3.14-blue.svg)](https://www.python.org/)

This package is included in the [`mlgidBASE` package](https://github.com/mlgid-project/mlgidBASE) and can be used as part of the `mlgid` pipeline. 

## Clone repository
* Clone with ssh (recommended)
```git clone git@github.com:mlgid-project/mlgidDETECT.git```
* If it fails, use https:
```git clone https://github.com/mlgid-project/mlgidDETECT.git```


## Installation

Use a new environment with Python 3.11 to 3.13 (other versions install, but 3.14 has no TensorRT yet):

```
conda create -n mlgiddetect python=3.12 pip
conda activate mlgiddetect
cd mlgidDETECT
```

Then pick **one** of the two:

**GPU (NVIDIA)**: installs everything, including the CUDA libraries, CuPy and TensorRT. Only the NVIDIA driver
has to be present on the machine. Downloads several GB. Tested on Linux x86_64 with Python 3.12.

```
pip install -e ".[gpu]"
```

**CPU**:

```
pip install -e .
```

On a machine without a GPU you can save a large download by installing the CPU build of PyTorch first:
`pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu`

Notes:
* Plain `pip install -e .` on a GPU machine installs a PyTorch with CUDA 13, which the pinned ONNX Runtime cannot
  use: a warning is logged and the model runs on the CPU. Use `.[gpu]` there.
* If `import cv2` fails with a missing `libGL` (servers without a desktop), run
  `pip uninstall -y opencv-python && pip install opencv-python-headless`.
* The package is also on PyPI: `pip install mlgiddetect`.

### Optional: preprocessing on the GPU

`PREPROCESSING CUDA: True` needs a special OpenCV build with CUDA, which is not on PyPI. The script below creates
a conda environment with it:

```
cd setup
python setup_cuda.py
conda activate mlgiddetect-gpu
conda env config vars set LD_LIBRARY_PATH=${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH}
conda deactivate
conda activate mlgiddetect-gpu
```

This environment mixes CUDA libraries from conda with ones from the system, which can make inference without
`TENSORRT` considerably slower than in the pip environment above.

## Usage

The installed `mlgiddetect` command and `python main.py` in a checkout take the same arguments. Without
`--config_file`, `python main.py` uses the `dino.yaml` next to it and `mlgiddetect` the built-in settings. A dataset or
image named on the command line wins over the one in the config file.

```bash
mlgiddetect --image_path=my_image.tif --output_folder=./outputs
```

### With a PyGIDDataset

```python main.py --input_dataset=/home/testuser/dataset.h5```

### With a single image

```python main.py --image_path=./w4_mapbbr32.tif```

### With a config file

```python main.py --config_file=./faster_rcnn.yaml```

### Images that are not a full first quadrant

By default an image is assumed to start at q = 0 (beam in the lower-left corner, angles 0–90°). Two other
cases work **with the existing models, without retraining**; tell mlgidDETECT the q range of the image
(`[min, max]` in Å⁻¹; rows are q_z, columns are q_xy):

```yaml
GEO:
  QXY_RANGE: [-3.5, 3.5]   # a) negative q_xy -> angles 0-180°
  QZ_RANGE: [0.0, 3.5]
```
```yaml
GEO:
  QXY_RANGE: [0.5, 3.5]    # b) beam (q = 0) is not in the image -> only part of the 0-90° wedge
  QZ_RANGE: [0.3, 3.5]
```

For pyGID datasets the q axes are read from `data/q_xy` / `data/q_z` automatically. When using the Python API
pass the axes to `ImageContainer.from_pygid(config, img, q_z[-1], q_xy[-1], 0, q_z_axis=q_z, q_xy_axis=q_xy)`
or set `config.GEO_QXY_RANGE` / `config.GEO_QZ_RANGE`.

How it works: the models see a fixed 512×1024 polar window (90° × r = 0…q_max), so the geometry of that window
is never changed. The polar grid is centred on the true q = 0 (possibly outside the image; missing regions are
zero) and has a fixed angular scale. Images spanning more than 90° are cut into 90° windows
(`PREPROCESSING.WINDOW_MODE`, default `sliding` = 50 % overlap), each window is contrast-corrected and run on its
own, and the boxes are merged in one coordinate system. Rings found in several windows are joined into one arc, also
across regions without data, such as the missing wedge around q_z that widens with q: the pieces on both sides are
joined if they have the same radius and width and both reach the gap. Such a ring is reported as one box that
includes the gap.
Detected peaks then carry `angle` in 0–180° and a negative `q_xy` for peaks left of the q_z axis.
All forward/inverse conversions live in `mlgiddetect/geometry.py` (`PolarGeometry`).

### Restricting detection to a region

To analyse only part of the image, set an angular and/or a radial q range. Everything else is not investigated
by the model:

```yaml
ROI:
  ANGLE_RANGE: [20, 70]    # polar angle in degrees from the +q_xy axis (0 = in-plane, 90 = q_z axis, 180 = -q_xy)
  Q_RANGE: [1.0, 2.6]      # radial |q| = sqrt(q_xy² + q_z²) in Å⁻¹; use null for an open end, e.g. [1.0, null]
```

- Pixels outside the region are zero in the model input (the contrast correction is therefore computed on the region only).
- For images wider than 90° only the windows needed to cover the region are run, e.g. `ANGLE_RANGE: [100, 170]` on a 0–180° image costs one model call instead of three.
- Detections whose centre is outside the region are dropped; the others are clipped to the region border.
- The model only sees the region, so very narrow regions change what it reports: a long ring seen through a thin wedge looks like a short segment. Use regions that contain a meaningful part of the peaks.
- Not supported together with `PREPROCESSING.QUAZIPOLAR` or without the polar conversion.

### Model selection & ensemble

Models are configured in the `MODEL` section of a config file. `ONNX_BASE` and `ONNX_ENSEMBLE` take a
**keyword** (a model that is downloaded once and cached in `~/.local/share/mlgiddetect/`) or a **path** to a local
`.onnx` file:

| keyword | model | download |
|---|---|---|
| `base` | the default model of `TYPE`: dino (Swin-L, old box ratio), or faster_rcnn | 1.2 GB / 0.1 GB |
| `base_newbox` | Swin-L dino, new box ratio (boxes with the Gaussian proportions of the peaks) | 1.2 GB |
| `flagship_oldbox` | DINOv3 ViT-H+ dino, old box ratio | 3.5 GB |
| `flagship_newbox` | DINOv3 ViT-H+ dino, new box ratio | 3.5 GB |
| `faster_rcnn` | faster_rcnn | 0.1 GB |

```yaml
MODEL:
  TYPE: 'dino'                 # 'dino' or 'faster_rcnn'
  ONNX_BASE: base              # a keyword or a path to an .onnx
  ENSEMBLE_ENABLED: False      # fuse the detections of ONNX_BASE and ONNX_ENSEMBLE
  ONNX_ENSEMBLE: base_newbox   # second model, used only when ENSEMBLE_ENABLED is True
```

- **faster_rcnn** is selected with `TYPE: 'faster_rcnn'` or `ONNX_BASE: faster_rcnn`. With `TYPE: 'faster_rcnn'`,
  a dino keyword in `ONNX_BASE` is ignored.
- **Ensemble** works with any two models. Detections of both are pooled. Two that describe the same peak (overlapping,
  or each centred inside the other) become one, with the higher score and, if `ONNX_BASE` found it, the box of
  `ONNX_BASE`. So put the model whose box sizes you want in `ONNX_BASE`. faster_rcnn has no ring / segment classes;
  in an ensemble, its arcs over more than 45 degrees count as rings.
- Measured AP (organic / 41 images): `base` + `base_newbox` 0.594 / 0.776, `flagship_oldbox` + `flagship_newbox`
  0.704 / 0.782. An ensemble costs the time of both models.
- A model kept in two files (`.onnx` and `.onnx.data`) needs both in the same folder, under their original names.

### Keeping models loaded between runs

Loading a model takes a few seconds, on every run. A model cache keeps models loaded in a background process:

```bash
mlgiddetect-cache start --config dino.yaml   # the models and settings of a config file
mlgiddetect-cache start base faster_rcnn     # or name the models (options: --tensorrt --skip-blocks --cpu)
mlgiddetect-cache status                     # cached models, RAM and GPU memory in use
mlgiddetect-cache stop                       # frees the memory
```

`python -m mlgiddetect.model_cache` does the same as `mlgiddetect-cache`. While it runs, `python main.py`, notebooks
and every other program that uses `Inference` find it on their own, from any folder or environment. Only the model
runs in the cache process; pre- and postprocessing stay where they were. Without a running cache nothing changes.

```python
from mlgiddetect.configuration import Config
from mlgiddetect.inference import Inference

model = Inference(Config('dino.yaml'))   # immediate if the cache holds the model, else loaded here
```

- A model is taken from the cache only if the file and `TENSORRT`, `SKIP_BLOCKS` and `FORCE_CPU` are the same as in
  the run. Otherwise it is loaded as usual, and a warning says why. `start` again to add models.
- The models stay in (GPU) memory until `stop` or a reboot. Restart the cache after updating mlgidDETECT.
- Sending the images to the cache process adds about 1 ms per model call. Several clients take turns.
- The cache serves only your user on this machine. Its log is `/tmp/mlgiddetect-cache-<user id>/server.log`.

### Using the PyPI package

Use [mlgidDETECT_tutorial.ipynb](https://github.com/mlgid-project/mlgidDETECT/blob/main/mlgidDETECT_tutorial.ipynb) to get started.


### GPU support
The pip package depends on the GPU build of ONNX Runtime, pinned per
Python version: `onnxruntime-gpu==1.26.0` on Python 3.11+, `1.23.2` on
3.10 and `1.19.2` on 3.9 (the last releases with wheels for those
Pythons). All three are CUDA 12 builds (the same CUDA generation the
conda GPU environment ships); newer `onnxruntime-gpu` wheels (1.27+)
require the CUDA 13 runtime and load it at import time, which breaks
environments without it. If the GPU build is installed and CUDA is
available, it is automatically used for inference.

For CPU-only machines, replace it with the CPU build (never install
both at the same time, they share the same `onnxruntime` module and
overwrite each other):

```
pip uninstall -y onnxruntime-gpu
pip install onnxruntime
```

To use CUDA for preprocessing, use the install instructions for GPU support.

### Faster inference (NVIDIA)

Two independent settings, both off by default:

```yaml
MODEL:
  TENSORRT: True        # run through TensorRT in half precision, practically the same detections
  SKIP_BLOCKS: True     # dino models only: skip backbone blocks, changes the detections
```

Time per model call on an RTX 5070 with the `.[gpu]` installation, and AP on two labelled test sets (organic,
41 images):

| model | ONNX Runtime | TensorRT | TensorRT + SKIP_BLOCKS | AP | AP with SKIP_BLOCKS |
|---|---|---|---|---|---|
| `base` | 128 ms | 18 ms | 12 ms | 0.550 / 0.761 | 0.542 / 0.756 |
| `base_newbox` | 128 ms | 18 ms | 13 ms | 0.509 / 0.751 | 0.515 / 0.738 |
| `flagship_oldbox` | 279 ms | 50 ms | 39 ms | 0.686 / 0.767 | 0.673 / 0.769 |
| `flagship_newbox` | 278 ms | 50 ms | 38 ms | 0.615 / 0.788 | 0.623 / 0.795 |
| `faster_rcnn` | 18 ms | 10 ms | - | 0.406 / 0.708 | - |

The new box ratio models are scored against the same labels as the others, so their wider boxes affect the matching.

`SKIP_BLOCKS` picks the blocks for the backbone of the model: 14 of the 18 blocks of the third stage of the Swin-L
models, 8 of the 32 blocks of the ViT-H+ flagship models. Other models run in full, with a warning. The blocks were
chosen on these test sets, so check the setting on your own data.

With faster_rcnn, only the backbone and the region proposal convolutions run in TensorRT. The rest works on tensor
sizes that depend on the detections and stays in ONNX Runtime.

`TENSORRT` needs the GPU installation above.

- With `TENSORRT`, the first start compiles an engine for each model, which takes about a minute. It is cached in
  `~/.local/share/mlgiddetect/trt_cache` (about 0.1 to 1.7 GB per model and setting) and rebuilt when the model file,
  `SKIP_BLOCKS`, TensorRT, the GPU or the code that builds it changes. Old folders are not deleted automatically.
- If TensorRT cannot be used, a warning is logged and the model runs through ONNX Runtime.
