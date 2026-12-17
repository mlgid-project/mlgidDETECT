import os
from pathlib import Path
import logging
import urllib.error
import urllib.request
import pickle
import ssl
import time
import sys
import appdirs

_HUB = 'https://huggingface.co/mlgid-project/'

#model keyword -> download URL of the .onnx file. The keyword is also the name of the cached file (<keyword>.onnx)
MODEL_URLS = {
    'dino': _HUB + 'DINO_classAwareBaseline/resolve/main/model.onnx?download=true',       # base, old box ratio
    'base_newbox': _HUB + 'DINO_newbox/resolve/main/model.onnx?download=true',            # base, new box ratio
    'flagship_oldbox': _HUB + 'DINO_flagship_oldbox/resolve/main/flagship_oldbox.onnx?download=true',
    'flagship_newbox': _HUB + 'DINO_flagship_newbox/resolve/main/flagship_newbox.onnx?download=true',
    'frcnn': _HUB + 'mlgidDETECTfrcnn/resolve/main/model.onnx?download=true',
}

#models over 2 GB keep their weights in a second file, which the .onnx names internally: <keyword>.onnx.data
MODEL_DATA_URLS = {
    'flagship_oldbox': _HUB + 'DINO_flagship_oldbox/resolve/main/flagship_oldbox.onnx.data?download=true',
    'flagship_newbox': _HUB + 'DINO_flagship_newbox/resolve/main/flagship_newbox.onnx.data?download=true',
}

logger = logging.getLogger()


def check_filepath(config, filepath: Path):
    """
    Checks if a given file path is valid, if the file exists, and if the file extension is .onnx.

    Args:
        filepath (str): The file path to check.

    Returns:
        bool: True if the filepath is valid and the file extension is .onnx, False otherwise.
    """

    try:
        # Check if the file exists
        if not os.path.exists(filepath):
            logger.info("Model file does not exist.")
            return False

        # Check if the path is a file and not a directory
        if not os.path.isfile(filepath):
            logger.error("Model path is not a file.")
            return False

        # Check if the file extension is .onnx
        _, ext = os.path.splitext(filepath)
        if ext.lower() != '.onnx':
            logger.error("Provided model file is not ONNX.")
            return False
        return True

    except Exception as e:
        logger.error(f"An error occurred: {e}")
        return False
    
def check_onnx_filepath(config, onnx_path: Path):
    if check_filepath(config, onnx_path):
        return True
    else:
        return False
    
def get_data_dir(appname: str = 'mlgiddetect'):
    return Path(appdirs.user_data_dir(appname))

def _open_url(url: str):
    """Open a model URL. HF_TOKEN, if set, gives access to private Hugging Face repositories."""
    request = urllib.request.Request(url, headers={'User-Agent': 'mlgiddetect'})
    token = os.environ.get('HF_TOKEN')
    if token and url.startswith('https://huggingface.co/'):
        #not forwarded on redirects, so the token never reaches the file servers behind the hub
        request.add_unredirected_header('Authorization', f'Bearer {token}')
    try:
        return urllib.request.urlopen(request, timeout=60)
    except urllib.error.URLError as e:
        if token or not isinstance(getattr(e, 'reason', None), ssl.SSLCertVerificationError):
            raise
        logging.warning('TLS certificate verification failed for %s, retrying without it (proxy?).', url)
        return urllib.request.urlopen(request, timeout=60, context=ssl._create_unverified_context())


def _fetch(url: str, destination: Path):
    """Download one file. It only appears under its name once it is complete."""
    logging.info(f"Starting download of model file to {destination}")
    partial = Path(f'{destination}.part')
    start = last = time.time()
    done = 0
    with _open_url(url) as response, open(partial, 'wb') as file:
        total = int(response.headers.get('Content-Length') or 0)
        while chunk := response.read(1 << 20):
            file.write(chunk)
            done += len(chunk)
            if total and sys.stdout is not None and (time.time() - last >= 0.5 or done == total):
                last = time.time()
                bar = '#' * (50 * done // total)
                sys.stdout.write(f"\r  [{bar:-<50}] {100 * done / total:5.1f}%  {done / 1e6:.1f}/{total / 1e6:.1f} MB  "
                                 f"{done / 1e6 / max(last - start, 1e-3):.1f} MB/s   ")
                sys.stdout.flush()
    if total and done != total:
        raise IOError(f'incomplete download: {done} of {total} bytes')
    if total and sys.stdout is not None:
        sys.stdout.write('\n')
    os.replace(partial, destination)


def download(config, model_name: str = None,  source: str = None, destination: str = None) -> Path:
    """
    Downloads a model (and its weight file, if it has one).

    Args:
        model_name (str): A MODEL_URLS keyword.
        destination (str): The path where the .onnx file should be saved.

    Returns:
        The path of the .onnx file, or None if the download failed.
    """
    model_name = model_name or 'frcnn'
    source = MODEL_URLS.get(model_name)
    try:
        get_data_dir().mkdir(parents=True, exist_ok=True)
        destination = destination or get_data_dir() / (model_name + '.onnx')
        #the weights first: an existing .onnx then means the model is complete
        if model_name in MODEL_DATA_URLS:
            _fetch(MODEL_DATA_URLS[model_name], Path(f'{destination}.data'))
        _fetch(source, destination)
        logging.info(f"Model file downloaded successfully from {source} to {destination}")
        return destination
    except Exception as e:
        logging.error(f"Failed to download file. Source: {source}, Destination: {destination}, Error: {str(e)}")
        return None


def get_model_path(config, model_name: str = 'faster_rcnn.onnx') -> Path:
    """The default model of MODEL_TYPE."""
    if config.MODEL_TYPE == 'dino':
        model_name = 'dino'
    if config.MODEL_TYPE == 'faster_rcnn':
        model_name = 'frcnn'
    return get_named_model_path(config, model_name)


def get_named_model_path(config, key: str) -> Path:
    """Resolve a named downloadable model (a MODEL_URLS key, e.g. 'base_newbox') to a cached
    .onnx path, downloading it from MODEL_URLS[key] if missing. Cached as <key>.onnx."""
    onnx_dir = get_data_dir() / (key + '.onnx')
    missing_weights = key in MODEL_DATA_URLS and not os.path.isfile(f'{onnx_dir}.data')
    if not check_onnx_filepath(config, onnx_dir) or missing_weights or config.MODEL_REDOWNLOAD:
        return download(config, key, destination=onnx_dir)
    return str(onnx_dir)


def open_pkl_file(file_path: str):
    with open(file_path, 'rb') as handle:
        dataset = pickle.load(handle)
    return dataset
