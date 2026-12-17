"""``python main.py``: the ``mlgiddetect`` command run from a checkout.

Without --config_file the dino.yaml next to this file is used.
"""
from pathlib import Path

from mlgiddetect.main import main

if __name__ == '__main__':
    main(default_config=str(Path(__file__).resolve().parent / 'dino.yaml'))
