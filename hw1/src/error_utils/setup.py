from setuptools import setup, Extension
import numpy

module = Extension('error_utils', sources=['error_utils.c'], libraries=['curl'], include_dirs=[numpy.get_include()])

setup(
    name='error_utils',
    version='1.0',
    description='C version of error calculation',
    ext_modules=[module],
)
