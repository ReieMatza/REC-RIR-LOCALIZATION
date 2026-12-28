#!/usr/bin/env python3
"""ctypes binding of RLR-Audio-Propagation (the SoundSpaces 2.0 engine), C API of headers/RLRAudioPropagation.h.

No Habitat-Sim: the C API renders a shoebox directly (RLRA_SetObjectBox). Run with /storage/reie/.venv_soundspaces/bin/python.
"""
from __future__ import annotations

import ctypes as C
import json
import os
import tempfile
from pathlib import Path

import numpy as np

PKG = Path("/storage/reie/.venv_soundspaces/src/rlr-audio-propagation/RLRAudioPropagationPkg")
lib = C.CDLL(str(PKG / "libs/linux/x64/libRLRAudioPropagation.so"))
F3, B = C.c_float * 3, C.c_uint8


class Config(C.Structure):
    _pack_ = 1
    _fields_ = [(k, C.c_size_t) for k in ("thisSize", "frequencyBands", "directSHOrder", "indirectSHOrder", "directRayCount", "indirectRayCount",
                                          "indirectRayDepth", "sourceRayCount", "sourceRayDepth", "maxDiffractionOrder", "threadCount")] + \
               [(k, C.c_float) for k in ("sampleRate", "maxIRLength", "unitScale", "globalVolume")] + \
               [(k, F3) for k in ("hrtfRight", "hrtfUp", "hrtfBack")] + \
               [(k, B) for k in ("direct", "indirect", "diffraction", "transmission", "meshSimplification", "temporalCoherence")]


class Layout(C.Structure):
    _pack_ = 1
    _fields_ = [("channelCount", C.c_size_t), ("type", C.c_int)]


class BoxMat(C.Structure):
    _pack_ = 1
    _fields_ = [(k, C.c_char_p) for k in ("xMin", "xMax", "yMin", "yMax", "zMin", "zMax")]


ctx_t, sz = C.c_void_p, C.c_size_t
_sig = {"ContextConfigurationDefault": [C.POINTER(Config)], "CreateContext": [C.POINTER(ctx_t), C.POINTER(Config)], "DestroyContext": [ctx_t],
        "AddSource": [ctx_t], "SetSourcePosition": [ctx_t, sz, F3], "SetSourceRadius": [ctx_t, sz, C.c_float], "AddListener": [ctx_t, C.POINTER(Layout)],
        "SetListenerPosition": [ctx_t, sz, F3], "SetListenerRadius": [ctx_t, sz, C.c_float], "AddObject": [ctx_t],
        "SetObjectBox": [ctx_t, sz, F3, F3, C.POINTER(BoxMat)], "SetMaterialDatabaseJSON": [ctx_t, C.c_char_p], "Simulate": [ctx_t]}
for _n, _a in _sig.items():
    getattr(lib, "RLRA_" + _n).argtypes, getattr(lib, "RLRA_" + _n).restype = _a, C.c_int
lib.RLRA_GetIRSampleCount.argtypes, lib.RLRA_GetIRSampleCount.restype = [ctx_t, sz, sz], sz
lib.RLRA_GetIRChannelCount.argtypes, lib.RLRA_GetIRChannelCount.restype = [ctx_t, sz, sz], sz
lib.RLRA_GetIRChannel.argtypes, lib.RLRA_GetIRChannel.restype = [ctx_t, sz, sz, sz], C.POINTER(C.c_float)
lib.RLRA_GetIndirectRayEfficiency.argtypes, lib.RLRA_GetIndirectRayEfficiency.restype = [ctx_t], C.c_float


def call(name, *a):
    e = getattr(lib, "RLRA_" + name)(*a)
    if e:
        raise RuntimeError(f"RLRA_{name}: error {e}")


def defaults():
    c = Config(); c.thisSize = C.sizeof(Config)
    call("ContextConfigurationDefault", C.byref(c))
    return {k: (list(v) if hasattr(v, "__len__") else v) for k, _ in Config._fields_ for v in [getattr(c, k)]}


def render(L, src, mic, absorption, scattering, listener_radius=None, **cfg):
    """Mono omnidirectional IR. L: room size, absorption: 6 values (x0, x1, y0, y1, z0, z1), flat over frequency, scattering: scalar."""
    c = Config(); c.thisSize = C.sizeof(Config)
    call("ContextConfigurationDefault", C.byref(c))
    c.transmission = 0
    for k, v in cfg.items():
        assert hasattr(c, k), k
        setattr(c, k, v)
    names = [f"surf{q}" for q in "abcdef"]
    flat = lambda v: [f for hz in (20., 1000., 20000.) for f in (hz, float(v))]  # noqa: E731
    db = {"materials": [{"name": n, "labels": [n], "absorption": flat(a), "scattering": flat(scattering), "transmission": flat(0.),
                         "damping": flat(0.), "speed": 343.0, "density": 2000.0}
                        for n, a in zip(names, absorption)]}
    ctx = ctx_t()
    call("CreateContext", C.byref(ctx), C.byref(c))
    try:
        fd, p = tempfile.mkstemp(suffix=".json")
        with os.fdopen(fd, "w") as f:
            json.dump(db, f)
        try:
            call("SetMaterialDatabaseJSON", ctx, p.encode())
        finally:
            os.unlink(p)
        call("AddObject", ctx)
        call("SetObjectBox", ctx, 0, F3(0, 0, 0), F3(*map(float, L)), C.byref(BoxMat(*[n.encode() for n in names])))
        call("AddSource", ctx); call("SetSourcePosition", ctx, 0, F3(*map(float, src)))
        call("AddListener", ctx, C.byref(Layout(1, 1))); call("SetListenerPosition", ctx, 0, F3(*map(float, mic)))
        if listener_radius is not None:
            call("SetListenerRadius", ctx, 0, float(listener_radius))
        call("Simulate", ctx)
        n = lib.RLRA_GetIRSampleCount(ctx, 0, 0)
        return np.ctypeslib.as_array(lib.RLRA_GetIRChannel(ctx, 0, 0, 0), (n,)).astype(np.float64).copy()
    finally:
        call("DestroyContext", ctx)
