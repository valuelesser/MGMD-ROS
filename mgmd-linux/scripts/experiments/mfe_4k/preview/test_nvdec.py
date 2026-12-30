"""Exercise the compiled viewer on synthetic H.264, without ROS or a Qt display."""
import ctypes as C
from pathlib import Path
import subprocess
import sys

import numpy as np


def check_decoder(library):
    lib = C.CDLL(str(library))
    ptr, num = C.c_void_p, C.c_int
    lib.viewer_open_nvdec.restype = ptr
    lib.viewer_send.argtypes = [ptr, C.c_char_p, num, C.c_int64]
    lib.viewer_receive.argtypes = [ptr, ptr, num, num, C.POINTER(C.c_int64)]
    lib.viewer_close.argtypes = [ptr]
    lib.viewer_close.restype = None
    w, h = 640, 360
    ffmpeg = ["ffmpeg", "-loglevel", "error"]
    data = subprocess.check_output(ffmpeg + [
        "-f", "lavfi", "-i", f"smptebars=size={w}x{h}", "-frames:v", "1",
        "-c:v", "libx264", "-tune", "zerolatency", "-pix_fmt", "yuv420p", "-f", "h264", "-"])
    ref = subprocess.check_output(ffmpeg + [
        "-f", "h264", "-i", "-", "-pix_fmt", "rgb24", "-f", "rawvideo", "-"], input=data)
    reference = np.frombuffer(ref, dtype=np.uint8).reshape(h, w, 3)
    result = np.empty_like(reference)
    decoder = lib.viewer_open_nvdec()
    assert decoder, "NVDEC initialization failed"
    seen = []

    def drain():
        while True:
            stamp = C.c_int64()
            rc = lib.viewer_receive(decoder, result.ctypes.data, w, h, C.byref(stamp))
            assert rc >= 0, rc
            if not rc:
                return
            seen.append(stamp.value)
            delta = np.abs(reference.astype(np.int16)-result)
            assert delta.mean() < 2 and np.percentile(delta, 99) <= 4, (delta.mean(), delta.max())

    try:
        for seq in (5, 8, 12):
            assert lib.viewer_send(decoder, data, len(data), seq) == 0
            drain()
        assert lib.viewer_send(decoder, None, 0, 0) == 0
        drain()
        assert seen == [5, 8, 12], seen
        print("NVDEC RGB and timestamps passed", seen)
    finally:
        lib.viewer_close(decoder)


if __name__ == "__main__":
    library = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).with_name("viewer.so")
    check_decoder(library.resolve())
