"""Isolate and serialize gsplat JIT initialization for asset experiments."""
import fcntl,os
from pathlib import Path

def initialize_asset_cuda():
    directory=Path(os.environ.get('SPLATAD_ASSET_EXTENSION_DIR',str(Path(__file__).resolve().parents[1]/'.cache/asset_render_extensions')))
    directory.mkdir(parents=True,exist_ok=True)
    os.environ['TORCH_EXTENSIONS_DIR']=str(directory)
    os.environ.setdefault('CC','/usr/bin/gcc-9');os.environ.setdefault('CXX','/usr/bin/g++-9')
    with (directory/'.backend_load.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        from gsplat.cuda import _backend
        if _backend._C is None:raise RuntimeError('Asset CUDA rasterizer unavailable')
