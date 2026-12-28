"""Compiles src/shaders/*.comp to the .spv files next to them:

    python tools/build_shaders.py [libshaderc_shared.so.1]

Needs the shaderc library: from the Vulkan SDK, a package such as libshaderc1, or
an installed Flatpak runtime (found by itself).
"""
import ctypes as C
import ctypes.util
import glob
import os
import sys

HERE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src", "shaders")
FLATPAK = "/var/lib/flatpak/runtime/org.gnome.Platform/x86_64/*/*/files/lib/x86_64-linux-gnu/libshaderc_shared.so.1"
P, S = C.c_void_p, C.c_size_t
CALLS = {
    "compiler_initialize": (P, []),
    "compile_options_initialize": (P, []),
    "compile_options_set_optimization_level": (None, [P, C.c_int]),
    "compile_options_set_target_env": (None, [P, C.c_int, C.c_uint32]),
    "compile_options_add_macro_definition": (None, [P, C.c_char_p, S, C.c_char_p, S]),
    "compile_into_spv": (P, [P, C.c_char_p, S, C.c_int, C.c_char_p, C.c_char_p, P]),
    "result_get_compilation_status": (C.c_int, [P]),
    "result_get_error_message": (C.c_char_p, [P]),
    "result_get_length": (S, [P]),
    "result_get_bytes": (P, [P]),
}


def library():
    found = sys.argv[1:] or [ctypes.util.find_library("shaderc_shared")] + sorted(glob.glob(FLATPAK))
    path = next((p for p in found if p), None) or sys.exit("no shaderc library found; name it as an argument")
    for part in ("libSPIRV-Tools.so*", "libSPIRV-Tools-opt.so*", "libSPIRV.so*", "libglslang.so.*"):
        for f in sorted(glob.glob(os.path.join(os.path.dirname(path) or "/none", part)))[:1]:
            C.CDLL(f, mode=C.RTLD_GLOBAL)
    lib = C.CDLL(path)
    for name, (result, args) in CALLS.items():
        f = getattr(lib, "shaderc_" + name)
        f.restype, f.argtypes = result, args
    return lib


def main():
    lib = library()
    read = lambda f: open(os.path.join(HERE, f), "rb").read()

    def make(source, target, **macros):
        text = read("common.glsl") + (read("total.glsl") if source in ("norm", "shares") else b"") + read(source + ".comp")
        o = lib.shaderc_compile_options_initialize()
        lib.shaderc_compile_options_set_optimization_level(o, 2)
        lib.shaderc_compile_options_set_target_env(o, 0, 1 << 22 | 3 << 12)
        for k, v in macros.items():
            k, v = k.encode(), str(v).encode()
            lib.shaderc_compile_options_add_macro_definition(o, k, len(k), v, len(v))
        r = lib.shaderc_compile_into_spv(lib.shaderc_compiler_initialize(), text, len(text), 2, source.encode(), b"main", o)
        if lib.shaderc_result_get_compilation_status(r):
            sys.exit(lib.shaderc_result_get_error_message(r).decode())
        code = C.string_at(lib.shaderc_result_get_bytes(r), lib.shaderc_result_get_length(r))
        with open(os.path.join(HERE, target + ".spv"), "wb") as f:
            f.write(code)
        print(target, len(code))

    make("matmul", "matmul")
    make("matmul", "matmul16", MATRIX=1, ACC="float16_t")
    make("matmul", "matmul32", MATRIX=1, ACC="float")
    make("bend", "bias")
    for kind in ("add", "gelu", "tanh"):
        make("bend", kind, **{kind.upper(): 1})
    for name in ("norm", "heads", "shares", "gather", "glu"):
        make(name, name)


if __name__ == "__main__":
    main()
