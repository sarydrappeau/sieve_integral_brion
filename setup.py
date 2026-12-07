r"""
Build the Cython modules ``_brion_sum`` and ``_cones`` of
``sieve_integral_brion`` in place::

    sage -python setup.py build_ext --inplace

Importing the package builds each of them when its compiled form is missing or
older than its source (see ``sieve_integral_brion/_loader.py``).
"""
from setuptools import Extension, setup
from Cython.Build import cythonize
from sage.env import sage_include_directories

extensions = [Extension(f"sieve_integral_brion.{name}",
                        [f"sieve_integral_brion/{name}.pyx"],
                        include_dirs=sage_include_directories())
              for name in ("_brion_sum", "_cones")]

setup(name="sieve_integral_brion",
      packages=["sieve_integral_brion"],
      ext_modules=cythonize(extensions,
                            include_path=sage_include_directories(),
                            # the same as in the automatic build (_loader.py)
                            compiler_directives={"language_level": 3,
                                                 "cdivision": True}))
