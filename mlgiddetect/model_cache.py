"""Keep models loaded in a background process, so that later runs do not have to load them again.

    mlgiddetect-cache start --config dino.yaml       load the models of a config file
    mlgiddetect-cache start base faster_rcnn         or name them (--tensorrt, --skip-blocks, --cpu)
    mlgiddetect-cache status
    mlgiddetect-cache stop

(or ``python -m mlgiddetect.model_cache ...``). While it runs, ``Inference`` finds it on its own and only sends the
model input there and takes the raw output back; pre- and postprocessing stay in the calling process. A model is
taken from the cache only if the file and the settings TENSORRT, SKIP_BLOCKS and FORCE_CPU are the same, otherwise
it is loaded as usual. Without a running cache nothing changes.

The cache belongs to one user on one machine: its folder is closed to others, every connection has to prove that it
knows the key stored there, and only JSON and raw arrays are exchanged (no pickle).
"""
import argparse
import json
import logging
import os
import queue
import secrets
import signal
import stat
import subprocess
import sys
import threading
import time
from multiprocessing import AuthenticationError
from multiprocessing.connection import Client, Listener

import appdirs
import numpy as np

PROTOCOL = 1
#the settings that change which session is built, besides the model file
SETTINGS = ('TENSORRT', 'SKIP_BLOCKS', 'FORCE_CPU')


class CacheGone(Exception):
    """The cache process went away while it was being used."""


# --------------------------------------------------------------------- where the running cache is found
def _directory() -> str:
    path = os.environ.get('MLGIDDETECT_CACHE_DIR')
    if path:
        return path
    if hasattr(os, 'getuid'):
        #a fixed place on this machine, the same for every environment, terminal and notebook
        return f'/tmp/mlgiddetect-cache-{os.getuid()}'
    return os.path.join(appdirs.user_data_dir('mlgiddetect'), 'model_cache')


def _is_private(path) -> bool:
    """True if ``path`` is a folder of this user that others cannot access."""
    if not hasattr(os, 'getuid'):
        return os.path.isdir(path)
    try:
        info = os.lstat(path)
    except OSError:
        return False
    return stat.S_ISDIR(info.st_mode) and info.st_uid == os.getuid() and not info.st_mode & 0o077


def _state_file() -> str:
    return os.path.join(_directory(), 'server.json')


def _connect():
    """A connection to the running cache, or None."""
    if not _is_private(_directory()):
        return None
    try:
        with open(_state_file(), encoding='utf-8') as file:
            state = json.load(file)
        if state['protocol'] != PROTOCOL:
            logging.warning('The running model cache is from another version of mlgidDETECT and is not used. '
                            'Stop it and start it again.')
            return None
        address = state['address']
        return Client(address if isinstance(address, str) else tuple(address), authkey=bytes.fromhex(state['authkey']))
    except (OSError, EOFError, ValueError, KeyError, AuthenticationError):
        return None     #not running, or left over from a process that was killed


# --------------------------------------------------------------------- messages
def _send(connection, header, arrays=()):
    arrays = [np.ascontiguousarray(a) for a in arrays]
    header = dict(header, arrays=[[a.dtype.str, a.shape] for a in arrays])
    connection.send_bytes(json.dumps(header).encode())
    for a in arrays:
        connection.send_bytes(memoryview(a) if a.size else b'')


def _receive(connection):
    header = json.loads(connection.recv_bytes())
    arrays = [np.frombuffer(bytearray(connection.recv_bytes()), dtype=dtype).reshape(shape)
              for dtype, shape in header.pop('arrays')]
    return header, arrays


def _request(connection, header, arrays=()):
    try:
        _send(connection, header, arrays)
        reply, outputs = _receive(connection)
    except (OSError, EOFError) as e:
        raise CacheGone() from e
    if 'error' in reply:
        raise (MemoryError if reply.get('out_of_memory') else RuntimeError)(f'Model cache: {reply["error"]}')
    return reply, outputs


def _same(a, b, ignore=()):
    """Do two keys stand for the same session?"""
    return all(a[n] == b[n] for n in a if n != 'load_path' and n not in ignore)


# --------------------------------------------------------------------- client
def model_key(config, model_path) -> dict:
    """What a cached session has to match: the model file (also its state on disk) and the settings.

    'load_path' is not compared. It is the path the cache loads the file from: the caller's, so that both use the same
    TensorRT engine (engines are named after the path, and two builds of a model do not give the very same numbers)."""
    path = os.path.realpath(model_path)
    files = [f for f in (path, f'{path}.data') if os.path.exists(f)]
    key = {'load_path': os.path.abspath(model_path), 'path': path, 'files': [[os.path.getsize(f), os.stat(f).st_mtime_ns] for f in files]}
    key.update({name.lower(): bool(getattr(config, f'MODEL_{name}', False)) for name in SETTINGS})
    return key


class CachedSession:
    """A model held by the cache, with the parts of the onnxruntime.InferenceSession interface that are used here."""

    def __init__(self, connection, info):
        self._connection = connection
        self._lock = threading.Lock()
        self._info = info

    def get_inputs(self):
        from types import SimpleNamespace
        return [SimpleNamespace(name=name, shape=shape) for name, shape in self._info['inputs']]

    def get_outputs(self):
        from types import SimpleNamespace
        return [SimpleNamespace(name=name) for name in self._info['outputs']]

    def get_providers(self):
        return list(self._info['providers'])

    def run(self, output_names, input_feed):
        assert output_names is None
        with self._lock:
            _, outputs = _request(self._connection, {'op': 'run', 'id': self._info['id'], 'names': list(input_feed)},
                                  input_feed.values())
        return outputs


def cached_session(config, model_path):
    """The session of the running cache for this model and these settings, or None (then load it as usual)."""
    connection = _connect()
    if connection is None:
        return None
    try:
        reply, _ = _request(connection, {'op': 'open', 'key': model_key(config, model_path)})
    except (CacheGone, RuntimeError, OSError):
        reply = {'info': None, 'reason': 'it did not answer'}
    if reply['info'] is None:
        logging.warning('A model cache is running but is not used for %s: %s. Loading the model here.',
                        model_path, reply['reason'])
        connection.close()
        return None
    logging.info('Using the model %s from the model cache', model_path)
    return CachedSession(connection, reply['info'])


# --------------------------------------------------------------------- server
class _Server:
    def __init__(self):
        self.models = {}            #id -> {'key', 'info', 'session'}
        self.work = queue.Queue()   #loading and running happen one at a time, on the main thread
        self._next_id = 0

    def find(self, key):
        """(entry, None) for a cached model that matches, else (None, why not)."""
        same_file = [m for m in self.models.values() if m['key']['path'] == key['path']]
        for model in same_file:
            if _same(model['key'], key):
                return model, None
        if not same_file:
            return None, 'it does not hold this model'
        if all(m['key']['files'] != key['files'] for m in same_file):
            return None, 'the model file has changed since it was cached'
        held = ' or '.join(', '.join(f'{n}={m["key"][n.lower()]}' for n in SETTINGS) for m in same_file)
        asked = ', '.join(f'{n}={key[n.lower()]}' for n in SETTINGS)
        return None, f'it holds the model with {held}, this run asks for {asked}'

    def load(self, key):
        from mlgiddetect.configuration import Config
        from mlgiddetect.inference.inference import Inference
        found, _ = self.find(key)
        if found:
            return found['info']
        config = Config()
        for name in SETTINGS:
            setattr(config, f'MODEL_{name}', key[name.lower()])
        start = time.perf_counter()
        session = Inference(config, model_path=key['load_path'], use_cache=False).sess
        #an older state of the same file with the same settings is replaced
        for old, model in list(self.models.items()):
            if _same(model['key'], key, ignore=('files',)):
                del self.models[old]
        self._next_id += 1
        info = {'id': self._next_id, 'key': key, 'seconds': time.perf_counter() - start,
                'inputs': [[i.name, list(i.shape)] for i in session.get_inputs()],
                'outputs': [o.name for o in session.get_outputs()],
                'providers': list(session.get_providers())}
        self.models[info['id']] = {'key': key, 'info': info, 'session': session}
        return info

    def handle(self, header, arrays):
        """A request that uses the models (main thread)."""
        if header['op'] == 'load':
            return {'info': self.load(header['key'])}, []
        session = self.models[header['id']]['session']
        return {}, session.run(None, dict(zip(header['names'], arrays)))

    def serve_client(self, connection):
        answer = queue.Queue()
        try:
            while True:
                header, arrays = _receive(connection)
                op = header['op']
                if op == 'open':
                    model, reason = self.find(header['key'])
                    _send(connection, {'info': model and model['info'], 'reason': reason})
                elif op == 'status':
                    _send(connection, {'pid': os.getpid(), 'models': [m['info'] for m in list(self.models.values())]})
                elif op == 'stop':
                    _send(connection, {})
                    self.work.put(None)
                else:
                    self.work.put((header, arrays, answer))
                    reply, outputs = answer.get()
                    _send(connection, reply, outputs)
        except (OSError, EOFError):
            pass        #the client is gone
        finally:
            connection.close()


def serve():
    """Run the cache in this process until it is told to stop."""
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s')
    directory = _directory()
    os.makedirs(directory, mode=0o700, exist_ok=True)
    if not _is_private(directory):
        sys.exit(f'{directory} must be a folder that only you can access.')
    running = _connect()
    if running is not None:
        running.close()
        sys.exit('A model cache is already running.')

    authkey = secrets.token_bytes(32)
    if hasattr(os, 'getuid'):
        address = os.path.join(directory, 'server.sock')
        if os.path.exists(address):
            os.remove(address)      #left over from a process that was killed
    else:
        address = ('127.0.0.1', 0)
    server = _Server()
    with Listener(address, authkey=authkey) as listener:
        state = {'protocol': PROTOCOL, 'address': listener.address, 'authkey': authkey.hex(), 'pid': os.getpid()}
        temporary = f'{_state_file()}.{os.getpid()}'
        with os.fdopen(os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), 'w') as file:
            json.dump(state, file)
        os.replace(temporary, _state_file())

        def accept():
            while True:
                try:
                    connection = listener.accept()
                except (AuthenticationError, EOFError, ConnectionError):
                    continue
                except OSError:
                    return      #the listener was closed
                threading.Thread(target=server.serve_client, args=(connection,), daemon=True).start()

        threading.Thread(target=accept, daemon=True).start()
        signal.signal(signal.SIGTERM, lambda *_: server.work.put(None))
        logging.info('Model cache ready (process %d)', os.getpid())
        while True:
            task = server.work.get()
            if task is None:
                break
            header, arrays, answer = task
            try:
                answer.put(server.handle(header, arrays))
            except BaseException as e:      #also the SystemExit of a model that cannot be loaded
                logging.exception('Request failed')
                out_of_memory = isinstance(e, MemoryError) or 'Failed to allocate memory' in str(e)
                answer.put(({'error': f'{type(e).__name__}: {e}', 'out_of_memory': out_of_memory}, []))
        os.remove(_state_file())
    logging.info('Model cache stopped')


# --------------------------------------------------------------------- command line
def _start_process():
    """Start ``serve`` detached from this terminal and wait until it answers."""
    directory = _directory()
    os.makedirs(directory, mode=0o700, exist_ok=True)
    if not _is_private(directory):
        sys.exit(f'{directory} must be a folder that only you can access.')
    log_path = os.path.join(directory, 'server.log')
    package_parent = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))    #run the same code as this process
    code = (f'import sys; p = {package_parent!r}; sys.path[:0] = [] if p in sys.path else [p]; '
            'from mlgiddetect.model_cache import serve; serve()')
    with open(log_path, 'w', encoding='utf-8') as log:
        process = subprocess.Popen([sys.executable, '-c', code], stdin=subprocess.DEVNULL, stdout=log, stderr=log,
                                   start_new_session=True,
                                   creationflags=getattr(subprocess, 'CREATE_NEW_PROCESS_GROUP', 0))
    deadline = time.monotonic() + 120
    while time.monotonic() < deadline and process.poll() is None:
        connection = _connect()
        if connection is not None:
            return connection
        time.sleep(0.2)
    with open(log_path, encoding='utf-8', errors='replace') as log:
        sys.exit(f'The model cache did not start:\n{log.read()[-3000:]}')


def _models_to_cache(args):
    """(config, [model paths]) for ``start``."""
    from mlgiddetect.configuration import Config
    from mlgiddetect.inference import inference
    config = Config(args.config) if args.config else Config()
    for name, asked in (('TENSORRT', args.tensorrt), ('SKIP_BLOCKS', args.skip_blocks), ('FORCE_CPU', args.cpu)):
        if asked:
            setattr(config, f'MODEL_{name}', True)
    if args.models:
        paths = [inference._resolve_onnx(config, value) for value in args.models]
    else:
        paths = [inference._base_model_path(config)]
        if inference._ensemble_requested(config):
            paths.append(inference._resolve_onnx(config, config.MODEL_ONNX_ENSEMBLE))
    missing = [str(p) for p in paths if p is None or not os.path.isfile(p)]
    if missing:
        sys.exit(f'Model file not found: {", ".join(missing)}')
    return config, paths


def _describe(info):
    key = info['key']
    backend = {'TensorrtExecutionProvider': 'TensorRT', 'CUDAExecutionProvider': 'GPU',
               'CPUExecutionProvider': 'CPU'}.get(info['providers'][0], info['providers'][0])
    settings = ', '.join(name for name in SETTINGS if key[name.lower()])
    return f'{key["load_path"]}: {backend}' + (f' ({settings})' if settings else '') + f', loaded in {info["seconds"]:.1f} s'


def _memory(pid) -> str:
    """RAM and GPU memory of a process as text, as far as they can be read (RAM on Linux, GPU with nvidia-smi)."""
    used = []
    try:
        with open(f'/proc/{pid}/statm', encoding='ascii') as file:
            used.append(f'{int(file.read().split()[1]) * os.sysconf("SC_PAGE_SIZE") / 1024 ** 3:.1f} GB RAM')
    except (OSError, ValueError, IndexError, AttributeError):
        pass
    try:
        output = subprocess.run(['nvidia-smi', '--query-compute-apps=pid,used_memory', '--format=csv,noheader,nounits'],
                                capture_output=True, text=True, timeout=20).stdout
        mib = [int(value) for process, value in (line.split(',') for line in output.splitlines()) if int(process) == pid]
        if mib:
            used.append(f'{sum(mib) / 1024:.1f} GB GPU memory')     #one entry per GPU
    except (OSError, ValueError, subprocess.SubprocessError):
        pass
    return ', '.join(used) or 'unknown'


def main(argv=None):
    parser = argparse.ArgumentParser(prog='mlgiddetect-cache',
                                     description='Keep models loaded in the background for all runs of mlgidDETECT.')
    commands = parser.add_subparsers(dest='command', required=True)
    start = commands.add_parser('start', help='start the cache and load models (or add models to a running one)')
    start.add_argument('models', nargs='*', help='keywords or .onnx paths; default: the models of the config file')
    start.add_argument('--config', help='config file whose models and TENSORRT / SKIP_BLOCKS / FORCE_CPU are used')
    start.add_argument('--tensorrt', action='store_true')
    start.add_argument('--skip-blocks', action='store_true')
    start.add_argument('--cpu', action='store_true')
    commands.add_parser('status', help='list the cached models')
    commands.add_parser('stop', help='stop the cache and free the memory')
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format='%(message)s')

    if args.command == 'start':
        config, paths = _models_to_cache(args)
        connection = _connect() or _start_process()
        for path in paths:
            print(f'Loading {path} ... (the first TensorRT start of a model takes about a minute)', flush=True)
            reply, _ = _request(connection, {'op': 'load', 'key': model_key(config, path)})
            info = reply['info']
            print('Cached  ' + _describe(info))
            if info['key']['tensorrt'] and info['providers'][0] != 'TensorrtExecutionProvider':
                print(f'        TensorRT could not be used, see {os.path.join(_directory(), "server.log")}')
        print('The models stay loaded (also in GPU memory) until: mlgiddetect-cache stop')
        return

    connection = _connect()
    if connection is None:
        print('No model cache is running.')
        return
    if args.command == 'status':
        reply, _ = _request(connection, {'op': 'status'})
        print(f'Model cache running (process {reply["pid"]}), {len(reply["models"])} model(s):')
        for info in reply['models']:
            print('  ' + _describe(info))
        print(f'Memory used: {_memory(reply["pid"])}')
    else:
        _request(connection, {'op': 'stop'})
        deadline = time.monotonic() + 30
        while os.path.exists(_state_file()) and time.monotonic() < deadline:
            time.sleep(0.1)
        print('Model cache stopped.')


if __name__ == '__main__':
    main()
