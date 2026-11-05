"""Resolve frozen-input manifests locally or from a relocated research package."""
from pathlib import Path,PureWindowsPath
import numpy as np

ROOT=Path(__file__).resolve().parents[1]

def data_path(meta,split):
    original=Path(meta['paths'][split])
    if original.is_file(): return original
    local=ROOT/'data'/PureWindowsPath(meta['paths'][split]).name
    if not local.is_file(): raise FileNotFoundError(f'Missing frozen input: {local}')
    return local

def load_split(meta,split):
    with np.load(data_path(meta,split)) as data:
        return {key:data[key] for key in data.files}
