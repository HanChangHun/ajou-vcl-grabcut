import os
import sys

import cv2
import numpy as np
from PyQt5 import uic
from PyQt5.QtCore import Qt
from PyQt5.QtGui import QColor, QPainter, QPen, QPixmap
from PyQt5.QtWidgets import QApplication, QDialog, QFileDialog, QMessageBox

import grabcut

DIR = os.path.dirname(os.path.abspath(__file__))
UIDIR = os.path.join(DIR, "grabcut_qt.ui")


def _has_both_classes(mask):
    return mask.any() and not mask.all()


class MainDialog(QDialog):
    def __init__(self):
        super().__init__(None)
        uic.loadUi(UIDIR, self)
        self.rect_btn_pushed = self.scribble_btn_pushed = False
        self.FG_btn_pushed = self.BG_btn_pushed = False
        self.image = self.masking_image = self.segmented_image = None
        self.pixmap_image = self.pixmap_image_c = None
        self.bbox_pos1 = self.bbox_pos2 = self.scribble_pos = None
        self._pixmap_dirty = False
        self.run_btn.setEnabled(False)
        self.E_btn.setEnabled(False)

        for button in (self.open_btn, self.run_btn, self.E_btn, self.rect_btn,
                       self.scribble_btn, self.FG_btn, self.BG_btn):
            button.clicked.connect(lambda state, btn=button: self.btn_clicked(state, btn))

        self.scribble_size_spin.setMinimum(1)
        self.scribble_size_spin.setValue(5)
        self.iteration_number_spin.setMinimum(1)
        self.iteration_number_spin.setValue(1)
        self.spinBoxChanged()
        self.scribble_size_spin.valueChanged.connect(self.spinBoxChanged)
        self.iteration_number_spin.valueChanged.connect(self.spinBoxChanged)

    def btn_clicked(self, state, btn):
        action = btn.text()
        if action == 'open':
            self._open_image()
        elif action == 'run':
            if self.image is not None:
                self._run()
        elif action == 'erase':
            if self.image is not None:
                self._reset_selection()
        elif action in ('rectangle', 'scribble'):
            self.rect_btn_pushed = action == 'rectangle'
            self.scribble_btn_pushed = action == 'scribble'
        elif action in ('Foreground', 'Background'):
            self.FG_btn_pushed = action == 'Foreground'
            self.BG_btn_pushed = action == 'Background'

    def spinBoxChanged(self):
        self.scribble_size = self.scribble_size_spin.value()
        self.iteration_number = self.iteration_number_spin.value()

    def _open_image(self):
        filename, _ = QFileDialog.getOpenFileName(self)
        if not filename:
            return

        image = cv2.imread(filename)
        pixmap = QPixmap(filename)
        if image is None or not image.size or pixmap.isNull():
            QMessageBox.warning(self, 'GrabCut', 'Could not open the selected image.')
            return

        self.image = image
        self.pixmap_image_c = pixmap
        self._reset_selection()
        self.run_btn.setEnabled(True)
        self.E_btn.setEnabled(True)

    def _reset_selection(self):
        self.masking_image = np.zeros_like(self.image, dtype=np.uint8)
        self.segmented_image = None
        self.bbox_pos1 = self.bbox_pos2 = self.scribble_pos = None
        self.pixmap_image = self.pixmap_image_c.copy()
        self._pixmap_dirty = False
        self.palette_map.setPixmap(self.pixmap_image)
        self.progressBar.setValue(0)

    def _run(self):
        self.progressBar.setValue(0)
        mask = self.masking_image
        if not _has_both_classes(mask):
            QMessageBox.warning(self, 'GrabCut', 'Select both foreground and background.')
            return

        iterations = max(1, self.iteration_number)
        for step in range(1, iterations + 1):
            try:
                result, mask = grabcut.grabcut(self.image, mask=mask)
            except ValueError as error:
                QMessageBox.warning(self, 'GrabCut', str(error))
                return
            if not _has_both_classes(mask):
                QMessageBox.warning(self, 'GrabCut', 'Only one class remains. Adjust the selection.')
                return
            self.progressBar.setValue(100 * step // iterations)

        self.segmented_image, self.masking_image = result, mask
        cv2.imshow('title', result)
        cv2.imwrite('temp_mask.jpg', mask * 255)
        cv2.imwrite('temp_result.jpg', result)
        cv2.waitKey(0)
        cv2.destroyAllWindows()

    def paintEvent(self, event):
        super().paintEvent(event)
        # Several brush events can arrive before a repaint. Display their marks once.
        if self._pixmap_dirty:
            self._pixmap_dirty = False
            self.palette_map.setPixmap(self.pixmap_image)

    def _point(self, event):
        pos = self.palette_map.mapFrom(self, event.pos())
        area = self.palette_map.contentsRect()
        return pos.x() - area.x(), pos.y() - area.y()

    def _mark(self, p1, p2, value, color=None):
        # Convert inclusive image coordinates to clipped, half-open array bounds.
        height, width = self.image.shape[:2]
        left, right = sorted((p1[0], p2[0]))
        top, bottom = sorted((p1[1], p2[1]))
        left, right = max(left, 0), min(right + 1, width)
        top, bottom = max(top, 0), min(bottom + 1, height)
        if left >= right or top >= bottom:
            return

        self.masking_image[top:bottom, left:right] = value
        painter = QPainter(self.pixmap_image)
        if color is None:
            painter.setPen(QPen(Qt.black, 3))
            painter.drawRect(left, top, right - left - 1, bottom - top - 1)
        else:
            painter.fillRect(left, top, right - left, bottom - top, color)
        painter.end()
        self._pixmap_dirty = True
        self.update()
        self.progressBar.setValue(0)

    def _scribble(self, event):
        if self.image is None or not self.scribble_btn_pushed:
            return
        if self.FG_btn_pushed:
            value, color = 1, QColor(200, 0, 0)
        elif self.BG_btn_pushed:
            value, color = 0, QColor(200, 100, 0)
        else:
            return

        x, y = self._point(event)
        size = self.scribble_size
        left, top = x - size // 2, y - size // 2
        self.scribble_pos = (left, top)
        self._mark(self.scribble_pos, (left + size - 1, top + size - 1), value, color)

    def mousePressEvent(self, event):
        if self.image is not None and self.rect_btn_pushed:
            self.bbox_pos1 = self._point(event)
            self.bbox_pos2 = None
        else:
            self._scribble(event)

    def mouseMoveEvent(self, event):
        self._scribble(event)

    def mouseReleaseEvent(self, event):
        if self.rect_btn_pushed:
            if self.bbox_pos1 is None or self.bbox_pos2 is not None:
                return
            self.bbox_pos2 = self._point(event)
            if self.bbox_pos1 != self.bbox_pos2:
                self._mark(self.bbox_pos1, self.bbox_pos2, 1)
        else:
            self._scribble(event)


def main():
    app = QApplication(sys.argv)
    main_dialog = MainDialog()
    main_dialog.show()
    return app.exec_()


if __name__ == '__main__':
    sys.exit(main())
