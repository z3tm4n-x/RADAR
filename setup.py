"""Build the GL4 C implementation into the wheel; no compiler is used at runtime."""

import os
from pathlib import Path

from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext


_SUFFIX = ".dll" if os.name == "nt" else ".so"
_C_FLAGS = ["-std=c11", "-O3", "-fno-fast-math", "-ffp-contract=off", "-fvisibility=default"]


class BuildGL4(build_ext):
    """The sole native extension exports a C ABI for ctypes, not a Python module."""

    def get_ext_filename(self, fullname: str) -> str:
        # setuptools passes both the basename and the dotted package name.
        return os.path.join(*fullname.split(".")) + _SUFFIX

    def get_export_symbols(self, ext: Extension) -> list[str]:
        # responses is already marked __declspec(dllexport) on Windows.
        return []

    def build_extension(self, ext: Extension) -> None:
        if self.compiler.compiler_type == "msvc":
            ext.extra_compile_args = ["/std:c11", "/O2", "/fp:strict"]
        else:
            ext.extra_compile_args = _C_FLAGS
            ext.libraries = ["m"]
        super().build_extension(ext)

    def run(self) -> None:
        zig = os.environ.get("RADAR_ZIG_CC")
        if zig is None:
            super().run()
            return

        # Explicit offline build toolchain. Do not initialize MSVC or put the
        # linker's companion .lib and .pdb files into the wheel/source tree.
        if not Path(zig).is_absolute() or not Path(zig).is_file():
            raise ValueError("RADAR_ZIG_CC must be the absolute path to the Zig executable.")
        (ext,) = self.extensions
        target = Path(self.get_ext_fullpath(ext.name))
        intermediate = Path(self.build_temp) / target.name
        self.mkpath(str(intermediate.parent))
        self.mkpath(str(target.parent))
        self.spawn([zig, "cc", *_C_FLAGS, "-shared", *ext.sources, "-o", str(intermediate)])
        self.copy_file(str(intermediate), str(target))


setup(
    ext_modules=[Extension("radar.shielding._gl4_native", ["scripts/stage45_response.c"])],
    cmdclass={"build_ext": BuildGL4},
)
