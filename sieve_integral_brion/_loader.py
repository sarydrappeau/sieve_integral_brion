r"""
Import the compiled modules ``_brion_sum`` and ``_cones``, building them
first if needed.

The modules are built by ``sage -python setup.py build_ext --inplace``. When
the compiled form of a module is missing, or older than its source (the
``.pyx`` file of the same name), :func:`load_compiled` builds it in the
package directory with :func:`sage.misc.cython.cython`, under a file lock,
unless the environment variable ``SIEVE_BRION_AUTOBUILD`` is ``0``.

AUTHORS:

- Sary Drappeau

AI DISCLOSURE:

Claude Opus 5.5 wrote this module.
"""
import fcntl
import glob
import importlib
import importlib.machinery
import os
import shutil

HERE = os.path.dirname(os.path.abspath(__file__))


def source(name):
    r"""
    Return the path of the source of the module ``name``.
    """
    return os.path.join(HERE, name + ".pyx")


def compiled_module(name):
    r"""
    Return the path of the compiled form of the module ``name`` in the
    package directory, or ``None``.
    """
    for suffix in importlib.machinery.EXTENSION_SUFFIXES:
        path = os.path.join(HERE, name + suffix)
        if os.path.exists(path):
            return path
    return None


def is_stale(name):
    r"""
    Whether the compiled form of the module ``name`` is missing or older than
    its source.
    """
    path = compiled_module(name)
    return path is None or os.path.getmtime(path) < os.path.getmtime(source(name))


def build(name):
    r"""
    Compile the module ``name`` into the package directory with Sage's Cython
    tools, as ``name`` followed by the extension suffix of this Python.
    """
    from sage.misc.cython import cython
    with open(os.path.join(HERE, ".build.lock"), "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            if not is_stale(name):
                return
            # cython() compiles the file in a temporary directory, and gives the
            # resulting module the same name as the .pyx file. It copies the compiled
            # module (.so file) in the local directory.
            work = os.path.join(HERE, "build", "autobuild")
            os.makedirs(work, exist_ok=True)
            here = os.getcwd()
            os.chdir(work)
            try:
                cython(source(name), create_local_so_file=True, compile_message=True,
                       sage_namespace=False)
            finally:
                os.chdir(here)
            built = [p for p in glob.glob(os.path.join(work, name + "*"))
                     if p.endswith(tuple(importlib.machinery.EXTENSION_SUFFIXES))]
            if not built:
                raise ImportError(f"building {source(name)} produced no module")
            suffix = importlib.machinery.EXTENSION_SUFFIXES[0]
            shutil.move(built[0], os.path.join(HERE, name + suffix))
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)


def load_compiled(name):
    r"""
    Return the module ``name``, building it first if it is stale and
    ``SIEVE_BRION_AUTOBUILD`` is not ``0``.
    """
    if is_stale(name):
        if os.environ.get("SIEVE_BRION_AUTOBUILD", "1") == "0":
            if compiled_module(name) is None:
                raise ImportError(
                    f"the module {name} of sieve_integral_brion is not built: run "
                    "'sage -python setup.py build_ext --inplace'")
        else:
            build(name)
    return importlib.import_module("sieve_integral_brion." + name)
