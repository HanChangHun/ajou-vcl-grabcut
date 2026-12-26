import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, call
from xml.etree import ElementTree

import numpy as np
import pytest


ROOT = Path(__file__).resolve().parents[1]


class FakeDialog:
    def __init__(self, parent):
        self.show = Mock()
        self.update = Mock()

    def paintEvent(self, event):
        pass


def load_ui(path, dialog):
    # Use the actual widget names and button text without creating any Qt objects.
    assert Path(path).parent == ROOT
    assert Path(path).name == 'grabcut_qt.ui'
    for node in ElementTree.parse(path).iter('widget'):
        if node.get('class') == 'QDialog':
            continue
        widget = Mock()
        widget.text.return_value = node.findtext("property[@name='text']/string")
        if node.get('class') == 'QSpinBox':
            widget.value.side_effect = lambda spin=widget: spin.setValue.call_args.args[0]
        setattr(dialog, node.get('name'), widget)

    dialog.palette_map.mapFrom.side_effect = lambda parent, pos: pos
    area = dialog.palette_map.contentsRect.return_value
    area.x.return_value, area.y.return_value = 2, 1


@pytest.fixture
def qt(monkeypatch):
    monkeypatch.chdir(ROOT / 'tests')
    widgets = SimpleNamespace(QApplication=Mock(), QDialog=FakeDialog,
                              QFileDialog=Mock(), QMessageBox=Mock())
    gui = SimpleNamespace(QPixmap=Mock(), QPainter=Mock(), QPen=Mock(),
                          QColor=lambda *rgb: rgb)
    gui.QPixmap.return_value.isNull.return_value = False
    modules = {
        'PyQt5': SimpleNamespace(uic=Mock(loadUi=Mock(side_effect=load_ui))),
        'PyQt5.QtCore': SimpleNamespace(Qt=SimpleNamespace(black='black')),
        'PyQt5.QtGui': gui,
        'PyQt5.QtWidgets': widgets,
        'cv2': Mock(),
        'grabcut': Mock(),
    }
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)

    spec = importlib.util.spec_from_file_location('grabcut_qt', ROOT / 'grabcut_qt.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def click(button):
    button.clicked.connect.call_args.args[0](False)


def event(x, y):
    # Mouse events are relative to the dialog, including the label frame.
    return SimpleNamespace(pos=lambda: SimpleNamespace(x=lambda: x + 2, y=lambda: y + 1))


def rectangle(dialog, start, end):
    click(dialog.rect_btn)
    dialog.mousePressEvent(event(*start))
    dialog.mouseReleaseEvent(event(*end))


@pytest.fixture
def dialog(qt):
    dlg = qt.MainDialog()
    qt.QFileDialog.getOpenFileName.return_value = ('mock-input', '')
    qt.cv2.imread.return_value = np.zeros((8, 12, 3), dtype=np.uint8)
    click(dlg.open_btn)
    return dlg


def test_import_and_script_entry_point(qt):
    qt.QApplication.assert_not_called()
    qt.uic.loadUi.assert_not_called()
    qt.QApplication.return_value.exec_.return_value = 7
    assert qt.main() == 7
    qt.QApplication.assert_called_once_with(sys.argv)
    dlg = qt.uic.loadUi.call_args.args[1]
    dlg.show.assert_called_once_with()
    assert (dlg.scribble_size, dlg.iteration_number) == (5, 1)
    dlg.scribble_size_spin.setMinimum.assert_called_once_with(1)
    dlg.iteration_number_spin.setMinimum.assert_called_once_with(1)


def test_controls_without_an_image_are_safe(qt):
    dlg = qt.MainDialog()
    dlg.run_btn.setEnabled.assert_called_with(False)
    dlg.E_btn.setEnabled.assert_called_with(False)
    qt.QFileDialog.getOpenFileName.return_value = ('', '')
    click(dlg.open_btn)
    rectangle(dlg, (1, 1), (3, 4))
    click(dlg.scribble_btn)
    click(dlg.FG_btn)
    for handler in (dlg.mousePressEvent, dlg.mouseMoveEvent, dlg.mouseReleaseEvent):
        handler(event(0, 0))
    click(dlg.run_btn)
    click(dlg.E_btn)
    assert dlg.image is dlg.masking_image is None
    qt.cv2.imread.assert_not_called()
    qt.QPainter.assert_not_called()
    qt.grabcut.grabcut.assert_not_called()


def test_cancel_and_unreadable_files_keep_the_current_selection(qt, dialog):
    rectangle(dialog, (2, 2), (6, 6))
    original = dialog.image
    selection = dialog.masking_image.copy()
    qt.QFileDialog.getOpenFileName.return_value = ('', '')
    click(dialog.open_btn)
    qt.cv2.imread.assert_called_once_with('mock-input')
    qt.QFileDialog.getOpenFileName.return_value = ('bad-input', '')
    qt.cv2.imread.return_value = None
    click(dialog.open_btn)
    qt.cv2.imread.return_value = np.zeros((5, 7, 3), dtype=np.uint8)
    qt.QPixmap.return_value.isNull.return_value = True
    click(dialog.open_btn)
    assert qt.QMessageBox.warning.call_count == 2
    assert dialog.image is original
    np.testing.assert_array_equal(dialog.masking_image, selection)
    dialog.label.setText.assert_not_called()

    qt.QPixmap.return_value.isNull.return_value = False
    click(dialog.open_btn)
    assert dialog.masking_image.shape == (5, 7, 3)
    assert not dialog.masking_image.any()
    assert dialog.bbox_pos1 is dialog.bbox_pos2 is None


def test_scribbles_match_painted_bounds_on_press_move_and_release(qt, dialog):
    click(dialog.scribble_btn)
    dialog.mousePressEvent(event(5, 4))
    qt.QPainter.assert_not_called()
    click(dialog.FG_btn)
    dialog.mousePressEvent(event(0, 0))
    dialog.mouseMoveEvent(event(5, 4))
    dialog.mouseReleaseEvent(event(11, 7))
    expected = np.zeros_like(dialog.image)
    expected[:3, :3] = expected[2:7, 3:8] = expected[5:, 9:] = 1
    np.testing.assert_array_equal(dialog.masking_image, expected)
    assert qt.QPainter.return_value.fillRect.call_args_list == [
        call(0, 0, 3, 3, (200, 0, 0)),
        call(3, 2, 5, 5, (200, 0, 0)),
        call(9, 5, 3, 3, (200, 0, 0)),
    ]
    click(dialog.BG_btn)
    dialog.mousePressEvent(event(0, 0))
    dialog.mouseMoveEvent(event(5, 4))
    dialog.mouseReleaseEvent(event(11, 7))
    assert not dialog.masking_image.any()


def test_repaint_shows_accumulated_marks_once_and_never_replays_erased_strokes(qt, dialog):
    dialog.palette_map.setPixmap.reset_mock()
    click(dialog.scribble_btn)
    click(dialog.FG_btn)
    dialog.mousePressEvent(event(4, 4))
    dialog.mouseMoveEvent(event(5, 4))
    dialog.paintEvent(None)
    dialog.paintEvent(None)
    dialog.palette_map.setPixmap.assert_called_once_with(dialog.pixmap_image)
    dialog.mouseReleaseEvent(event(6, 4))
    click(dialog.E_btn)
    dialog.paintEvent(None)
    assert dialog.palette_map.setPixmap.call_count == 2
    assert qt.QPainter.call_count == 3
    assert not dialog.masking_image.any()


def test_run_uses_edited_rectangle_then_previous_results_and_erase_resets(qt, dialog):
    dialog.run_btn.setEnabled.assert_called_with(True)
    dialog.E_btn.setEnabled.assert_called_with(True)
    rectangle(dialog, (6, 5), (-3, 1))
    qt.QPainter.return_value.drawRect.assert_called_once_with(0, 1, 6, 4)
    click(dialog.scribble_btn)
    dialog.scribble_size_spin.setValue(1)
    dialog.iteration_number_spin.setValue(3)
    dialog.spinBoxChanged()
    click(dialog.BG_btn)
    dialog.mousePressEvent(event(2, 2))
    click(dialog.FG_btn)
    dialog.mouseReleaseEvent(event(10, 7))

    expected = np.zeros_like(dialog.image)
    expected[1:6, :7] = 1
    expected[2, 2] = 0
    expected[7, 10] = 1
    masks = [np.roll(expected, n, axis=1) for n in (1, 2, 3)]
    qt.grabcut.grabcut.side_effect = [(dialog.image, mask) for mask in masks]
    dialog.progressBar.setValue.reset_mock()
    click(dialog.run_btn)
    calls = qt.grabcut.grabcut.call_args_list
    assert len(calls) == 3
    for invocation, mask in zip(calls, [expected, *masks[:-1]]):
        assert invocation.args[0] is dialog.image
        np.testing.assert_array_equal(invocation.kwargs['mask'], mask)
    assert dialog.progressBar.setValue.call_args_list == [call(0), call(33), call(66), call(100)]
    assert dialog.masking_image is masks[-1]
    qt.cv2.imshow.assert_called_once_with('title', dialog.image)
    writes = qt.cv2.imwrite.call_args_list
    assert [entry.args[0] for entry in writes] == ['temp_mask.jpg', 'temp_result.jpg']
    np.testing.assert_array_equal(writes[0].args[1], masks[-1] * 255)

    click(dialog.E_btn)
    assert not dialog.masking_image.any()
    assert dialog.bbox_pos1 is dialog.bbox_pos2 is dialog.scribble_pos is None
    assert dialog.segmented_image is None
    dialog.palette_map.setPixmap.assert_called_with(dialog.pixmap_image_c.copy.return_value)
    dialog.progressBar.setValue.assert_called_with(0)
    click(dialog.run_btn)
    assert qt.grabcut.grabcut.call_count == 3


def test_invalid_and_uniform_selections_never_reach_grabcut(qt, dialog):
    rectangle(dialog, (3, 3), (3, 3))
    rectangle(dialog, (-5, 0), (-2, 4))
    click(dialog.run_btn)
    rectangle(dialog, (0, 0), (11, 7))
    click(dialog.run_btn)
    assert qt.QMessageBox.warning.call_count == 2
    qt.grabcut.grabcut.assert_not_called()
    qt.cv2.imshow.assert_not_called()
    qt.cv2.imwrite.assert_not_called()


@pytest.mark.parametrize('value', [0, 1])
def test_uniform_result_stops_iteration_and_preserves_editable_mask(qt, dialog, value):
    rectangle(dialog, (1, 1), (4, 6))
    original = dialog.masking_image.copy()
    dialog.iteration_number = 3
    qt.grabcut.grabcut.return_value = (dialog.image, np.full_like(dialog.image, value))
    click(dialog.run_btn)
    qt.grabcut.grabcut.assert_called_once()
    qt.QMessageBox.warning.assert_called_once()
    qt.cv2.imshow.assert_not_called()
    qt.cv2.imwrite.assert_not_called()
    np.testing.assert_array_equal(dialog.masking_image, original)


def test_backend_rejection_leaves_selection_editable(qt, dialog):
    rectangle(dialog, (1, 1), (2, 2))
    qt.grabcut.grabcut.side_effect = ValueError('too few samples')
    click(dialog.run_btn)
    qt.QMessageBox.warning.assert_called_once_with(dialog, 'GrabCut', 'too few samples')
    qt.cv2.imwrite.assert_not_called()
    assert dialog.masking_image.any()
