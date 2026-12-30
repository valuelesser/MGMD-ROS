import ctypes as C
import json
from pathlib import Path
import signal
import struct
import sys
from threading import Lock, Thread
from time import perf_counter_ns

from PyQt5.QtCore import QRect, Qt, QTimer
from PyQt5.QtGui import QCursor, QImage, QPainter
from PyQt5.QtWidgets import QApplication, QWidget

width, height = map(int, sys.argv[4:6]) if len(sys.argv) == 6 else (3840, 2160)
header = struct.Struct("<QQQ")
native = C.CDLL(str(Path(__file__).resolve().with_name("viewer.so")))
native.viewer_open_nvdec.restype = C.c_void_p
native.viewer_send.argtypes = [C.c_void_p, C.c_char_p, C.c_int, C.c_int64]
native.viewer_receive.argtypes = [C.c_void_p, C.c_void_p, C.c_int, C.c_int,
                                 C.POINTER(C.c_int64)]
native.viewer_close.argtypes = [C.c_void_p]
native.viewer_close.restype = None


class Viewer(QWidget):
    def __init__(self, fifo, output, close_at_end):
        super().__init__()
        self.output = output
        self.close_at_end = close_at_end
        self.setWindowTitle(f"MGMD Live Async Preview | NVENC + NVDEC | {width}x{height}")
        self.painted_size = None
        self.started = False
        self.setAttribute(Qt.WA_OpaquePaintEvent)
        self.guard = Lock()
        self.mailbox = self.current = None
        self.dirty = False
        self.finished = False
        self.error = None
        self.received = self.decoded = 0
        self.paint_times = []
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.take_frame)
        self.timer.start(4)
        Thread(target=self.read, args=(fifo,), daemon=True).start()

    def read(self, fifo):
        decoder = native.viewer_open_nvdec()
        if not decoder:
            self.error = "Failed to initialize CUDA for NVDEC H.264 preview"
            print(self.error, file=sys.stderr, flush=True)
            self.finished = True
            return
        stamps = {}
        last_seq = -1
        # One image can be on screen and one in the mailbox. Decode into the third.
        images = [QImage(width, height, QImage.Format_RGB888) for _ in range(3)]

        def drain():
            while True:
                seq = C.c_int64()
                with self.guard:
                    current = self.current[-1] if self.current else None
                    waiting = self.mailbox[-1] if self.mailbox else None
                    image = next(buf for buf in images if buf is not current and buf is not waiting)
                status = native.viewer_receive(decoder, int(image.bits()), width, height, C.byref(seq))
                if status < 0:
                    raise RuntimeError(f"H.264 decode failed: {status}")
                if status == 0:
                    return
                due, received = stamps.pop(seq.value)
                with self.guard:
                    self.decoded += 1
                    self.mailbox = (seq.value, due, received, perf_counter_ns(), image)

        try:
            Path(fifo + ".ready").touch()
            with open(fifo, "rb", buffering=1024 * 1024) as source:
                while True:
                    prefix = source.read(header.size)
                    if not prefix:
                        break
                    seq, due, size = header.unpack(prefix)
                    assert seq > last_seq and 0 < size < 16 * 1024 * 1024
                    last_seq = seq
                    packet = source.read(size)
                    assert len(packet) == size
                    received = perf_counter_ns()
                    self.received += 1
                    stamps[seq] = (due, received)
                    status = native.viewer_send(decoder, packet, size, seq)
                    if status < 0:
                        raise RuntimeError(f"Packet rejected: {status}")
                    drain()
                if native.viewer_send(decoder, None, 0, 0) < 0:
                    raise RuntimeError("Decoder flush failed")
                drain()
                assert not stamps, stamps
        except BaseException as exc:
            self.error = str(exc)
            print(self.error, file=sys.stderr, flush=True)
        finally:
            native.viewer_close(decoder)
            self.finished = True

    def show_preview(self):
        screen = QApplication.screenAt(QCursor.pos()) or QApplication.primaryScreen()
        area = screen.availableGeometry()
        scale = min(1.0, 1920 / width, area.width() * 2 / (3 * width),
                    area.height() * 2 / (3 * height))
        self.resize(round(width * scale), round(height * scale))
        self.move(area.center() - self.rect().center())
        self.showNormal()
        # WSLg creates the Windows-side surface asynchronously after mapping.
        QTimer.singleShot(400, self.activate_preview)

    def activate_preview(self):
        if self.isMinimized():
            self.showNormal()
        self.raise_()
        self.activateWindow()

    def take_frame(self):
        with self.guard:
            message, self.mailbox = self.mailbox, None
            if message:
                self.current = message
            finished = self.finished
        if message:
            if not self.started:
                self.started = True
                self.show_preview()
            self.dirty = True
            self.update()
        if finished and not message and (not self.dirty or self.isMinimized()):
            self.timer.stop()
            self.save()
            if self.close_at_end or self.error:
                QApplication.instance().quit()

    def keyPressEvent(self, event):
        if event.key() == Qt.Key_F11:
            if self.isFullScreen():
                self.showNormal()
            else:
                self.showFullScreen()
        elif event.key() == Qt.Key_Escape and self.isFullScreen():
            self.showNormal()
        else:
            super().keyPressEvent(event)

    def paintEvent(self, event):
        painter = QPainter(self)
        if not self.current:
            painter.fillRect(self.rect(), Qt.black)
        else:
            seq, due, received, decoded, image = self.current
            size = image.size().scaled(self.size(), Qt.KeepAspectRatio)
            rect = QRect((self.width() - size.width()) // 2, (self.height() - size.height()) // 2,
                         size.width(), size.height())
            if rect != self.rect():
                painter.fillRect(self.rect(), Qt.black)
            painter.drawImage(rect, image)
            self.painted_size = [rect.width(), rect.height()]
        painter.end()
        if self.dirty:
            self.paint_times.append([seq, due, received, decoded, perf_counter_ns()])
            self.dirty = False

    def save(self):
        Path(self.output).write_text(json.dumps(
            dict(received=self.received, decoded=self.decoded, error=self.error,
                 decoder="NVDEC", cuda_frames=self.decoded, rgb_conversion="CUDA",
                 paint=self.paint_times, drained=self.finished, decoded_size=[width, height],
                 displayed_size=self.painted_size)))


app = QApplication(sys.argv)
viewer = Viewer(sys.argv[1], sys.argv[2], len(sys.argv) > 3)
signal.signal(signal.SIGINT, lambda *_: app.quit())
signal.signal(signal.SIGTERM, lambda *_: app.quit())
app.exec_()
viewer.save()
sys.exit(bool(viewer.error))
