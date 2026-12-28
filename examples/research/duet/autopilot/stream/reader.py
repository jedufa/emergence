"""One Python reference and one native observer with the same science output."""
import ctypes as C
from pathlib import Path
import subprocess
from .wire import VECTOR, NATIVE, reference

HERE = Path(__file__).resolve().parent
FLAGS = ["-O3","-std=c++17","-fPIC","-shared","-Wall","-Wextra","-pedantic"]


def python_reader(blob):
    return reference(blob)[1]


class Native:
    def __init__(self, directory):
        if len(NATIVE) != 109 or NATIVE[74:76] != ["ticks", "decisions"] or NATIVE[92] != "active":
            raise ValueError("Wire schema changed")
        library = Path(directory).resolve()/"scan.so"
        subprocess.run(["g++", *FLAGS, str(HERE/"scan.cpp"), "-o", str(library)], check=True)
        self.scan = C.CDLL(str(library)).scan
        self.scan.restype = C.c_int
        self.scan.argtypes = [C.c_char_p, C.c_size_t, C.POINTER(C.c_int64)]
        self.output = (C.c_int64 * 27)()
        if C.sizeof(self.output) != VECTOR.size:
            raise RuntimeError("Bad output schema")

    def __call__(self, blob):
        error = self.scan(blob, len(blob), self.output)
        if error:
            raise ValueError(f"Native summary error {error}")
        return tuple(self.output)
