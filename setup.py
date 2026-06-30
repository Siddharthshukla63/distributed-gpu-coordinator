"""Build script for the distributed-gpu-coordinator package.

The native Ring-AllReduce engine is compiled as a pybind11 extension named
`gpucoord_core`. Everything else is pure Python under src/coordinator.

    pip install -e .            # builds the C++ extension and installs the pkg
"""

from setuptools import setup, find_packages
from pybind11.setup_helpers import Pybind11Extension, build_ext

ext_modules = [
    Pybind11Extension(
        "gpucoord_core",
        sources=[
            "src/cpp_core/src/ring_allreduce.cpp",
            "src/cpp_core/src/socket_util.cpp",
            "src/cpp_core/src/bindings.cpp",
        ],
        include_dirs=["src/cpp_core/include"],
        cxx_std=17,
        # -O3 for the reduce loops; pthread for the connection handshake thread.
        extra_compile_args=["-O3"],
        extra_link_args=["-pthread"],
    ),
]

setup(
    name="distributed-gpu-coordinator",
    version="0.1.0",
    description="Mock multi-node GPU cluster coordinator: ring-allreduce, 1F1B pipeline, async checkpointing",
    packages=find_packages(where="src"),
    package_dir={"": "src"},
    ext_modules=ext_modules,
    cmdclass={"build_ext": build_ext},
    python_requires=">=3.9",
    install_requires=[
        "numpy>=1.21",
        "pyyaml>=6.0",
    ],
)
