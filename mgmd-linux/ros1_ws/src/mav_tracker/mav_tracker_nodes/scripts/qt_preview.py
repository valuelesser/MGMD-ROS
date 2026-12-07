#!/usr/bin/env python3
"""Display the ROS preview in a resizable Qt window."""

from math import ceil
from statistics import median
import signal
import sys
from threading import Lock
from time import monotonic

import rospy
from PyQt5.QtCore import QRect, Qt, QTimer
from PyQt5.QtGui import QImage, QPainter
from PyQt5.QtWidgets import QApplication, QWidget
from sensor_msgs.msg import Image


class Preview(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("MGMD ROS Preview")
        self.resize(1280, 720)
        self._lock = Lock()
        self._latest = None
        self._current = QImage()
        self._dirty = False
        self.received = 0
        self.painted = 0
        self._paint_start = None
        self._last_paint = None
        self._paint_intervals = []
        self._timer = QTimer(self)
        self._timer.timeout.connect(self._take_frame)
        self._timer.start(5)

    def receive(self, message):
        if message.encoding != "bgr8":
            rospy.logwarn_throttle(5, "Qt preview expects bgr8, got %s", message.encoding)
            return
        with self._lock:
            self._latest = message
            self.received += 1

    def _take_frame(self):
        with self._lock:
            message, self._latest = self._latest, None
        if message is not None:
            image = QImage(message.data, message.width, message.height, message.step, QImage.Format_RGB888)
            self._current = image.rgbSwapped()
            self._dirty = True
            self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.fillRect(self.rect(), Qt.black)
        if not self._current.isNull():
            size = self._current.size().scaled(self.size(), Qt.KeepAspectRatio)
            rect = QRect((self.width() - size.width()) // 2, (self.height() - size.height()) // 2,
                         size.width(), size.height())
            painter.drawImage(rect, self._current)
        painter.end()
        if self._dirty:
            now = monotonic()
            if self._last_paint is None:
                self._paint_start = now
            else:
                self._paint_intervals.append(1000 * (now - self._last_paint))
            self._last_paint = now
            self._dirty = False
            self.painted += 1

    def print_summary(self):
        intervals = sorted(self._paint_intervals)
        if intervals:
            fps = (self.painted - 1) / (self._last_paint - self._paint_start)
            p95 = intervals[ceil(len(intervals) * .95) - 1]
        else:
            fps, p95 = 0, 0
        p50 = median(intervals) if intervals else 0
        print(f"Qt preview summary: received={self.received} painted={self.painted} fps={fps:.2f} "
              f"interval_p50_ms={p50:.2f} interval_p95_ms={p95:.2f}", flush=True)


def main():
    rospy.init_node("qt_preview", disable_signals=True)
    app = QApplication(rospy.myargv(argv=sys.argv))
    view = Preview()
    subscriber = rospy.Subscriber("/mav/debug_image", Image, view.receive, queue_size=1, buff_size=2**24)
    signal.signal(signal.SIGINT, lambda *_: app.quit())
    signal.signal(signal.SIGTERM, lambda *_: app.quit())
    view.show()
    try:
        return app.exec_()
    finally:
        subscriber.unregister()
        view.print_summary()


if __name__ == "__main__":
    sys.exit(main())
