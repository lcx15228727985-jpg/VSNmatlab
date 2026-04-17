# Patched __init__.py - 简化版，修复循环导入
import os
import sys
import importlib
import importlib.util
import atexit
import weakref
import threading
import ctypes

# Python 版本支持
_ver = sys.version_info
_version = '{0}_{1}'.format(_ver[0], _ver[1])
_supported_versions = ['2_7', '3_7', '3_8']

if _version in _supported_versions:
    _PYTHONVERSION = _version
else:
    print(f"Warning: Using 3_8 binary with Python {_version}")
    _PYTHONVERSION = '3_8'

_module_folder = os.path.dirname(os.path.realpath(__file__))
_win64_folder = os.path.join(_module_folder, 'win64')

# MATLAB 路径
matlab_bin = r"D:\Program Files\MATLAB\R2021a\bin\win64"
extern_bin = r"D:\Program Files\MATLAB\R2021a\extern\bin\win64"

# 设置 PATH
_envs = {'win32': 'PATH', 'win64': 'PATH'}
_arch = 'win64'

if _arch in _envs:
    if _envs[_arch] in os.environ:
        os.environ[_envs[_arch]] = matlab_bin + os.pathsep + os.environ[_envs[_arch]]
    else:
        os.environ[_envs[_arch]] = matlab_bin
    if sys.version_info.major >= 3 and sys.version_info.minor >= 8:
        try:
            os.add_dll_directory(matlab_bin)
        except (AttributeError, OSError):
            pass

# 加载 .pyd
pyd_file = os.path.join(_win64_folder, f'matlabengineforpython{_PYTHONVERSION}.pyd')
if not os.path.exists(pyd_file):
    pyd_file = os.path.join(_win64_folder, 'matlabengineforpython3_8.pyd')

print(f"Loading MATLAB Engine from: {pyd_file}")

spec = importlib.util.spec_from_file_location(f"matlabengineforpython{_PYTHONVERSION}", pyd_file)
if spec and spec.loader:
    pythonengine = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = pythonengine
    spec.loader.exec_module(pythonengine)
else:
    raise EnvironmentError(f"Cannot load MATLAB Engine binary: {pyd_file}")

# 导入必要的类（在 pythonengine 加载之后）
from matlab.engine.engineerror import RejectedExecutionError
from matlab.engine.basefuture import BaseFuture
from matlab.engine.matlabfuture import MatlabFuture
from matlab.engine.fevalfuture import FevalFuture
from matlab.engine.futureresult import FutureResult
from matlab.engine.enginesession import EngineSession
from matlab.engine.matlabengine import MatlabEngine
from matlab.engine.matlabengine import enginehelper

# 引擎管理
_engine_lock = threading.RLock()
_engines = []
_session = EngineSession()

def start_matlab(option="-nodesktop", **kwargs):
    if not isinstance(option, str):
        raise TypeError(pythonengine.getMessage('StartupOptionShouldBeStr'))

    background = enginehelper._get_async_or_background_argument(kwargs)
    future = FutureResult(option=option)
    if not background:
        eng = future.result()
        return eng
    else:
        return future

def find_matlab():
    return pythonengine.findMATLAB()

def connect_matlab(name=None, **kwargs):
    background = enginehelper._get_async_or_background_argument(kwargs)
    if name is None:
        with _engine_lock:
            engines = find_matlab()
            if len(engines) == 0:
                future = FutureResult(option="-r matlab.engine.shareEngine")
            else:
                future = FutureResult(name=engines[0], attach=True)
            if not background:
                return future.result()
            return future
    else:
        future = FutureResult(name=name, attach=True)
        if not background:
            return future.result()
        return future

@atexit.register
def __exit_engines():
    for eng in _engines:
        if eng() is not None:
            eng().exit()
    _session.release()