"""Windows file locking shim for the optional FA4 and QuACK kernel caches."""

import builtins
import msvcrt
import sys
from importlib.machinery import PathFinder, SourceFileLoader

_CACHE_MODULES = {
    "flash_attn.cute.cache_utils",
    "quack.cache.jit",
    "quack.cache.async_compile",
}

LOCK_SH, LOCK_EX, LOCK_NB, LOCK_UN = 1, 2, 4, 8


def flock(fd, operation):
    # Both caches poll a dedicated lock file opened at offset zero. The CRT
    # serializes readers too, so a writer can never race a cache read.
    if operation == LOCK_UN:
        msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
    elif operation in (LOCK_SH | LOCK_NB, LOCK_EX | LOCK_NB):
        msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
    else:
        raise ValueError(f"Unsupported cache lock operation {operation}")


def _cache_import(name, globals=None, locals=None, fromlist=(), level=0):
    if name == "fcntl" and level == 0:
        return sys.modules[__name__]
    return builtins.__import__(name, globals, locals, fromlist, level)


class _CacheLoader(SourceFileLoader):
    def exec_module(self, module):
        # Keep fcntl private to the cache modules. Other packages use its
        # absence to detect Windows, including during concurrent imports.
        module.__builtins__ = dict(vars(builtins), __import__=_cache_import)
        super().exec_module(module)


class _CacheFinder:
    def find_spec(self, fullname, path, target=None):
        if fullname not in _CACHE_MODULES:
            return None
        spec = PathFinder.find_spec(fullname, path, target)
        if spec and isinstance(spec.loader, SourceFileLoader):
            spec.loader = _CacheLoader(fullname, spec.origin)
            return spec
        return None


def load_varlen():
    finder = _CacheFinder()
    sys.meta_path.insert(0, finder)
    try:
        from flash_attn.cute import flash_attn_varlen_func

        return flash_attn_varlen_func
    finally:
        sys.meta_path.remove(finder)
