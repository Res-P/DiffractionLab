import sys
import multiprocessing
from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout,
    QHBoxLayout, QPushButton, QLabel, QLineEdit,
    QStatusBar, QFrame, QScrollArea, QComboBox, QStackedWidget,
    QStyle
)
from PyQt6.QtCore import Qt, QThread, pyqtSignal, QRect
from PyQt6.QtGui import QColor, QPainter, QPixmap, QPen, QBrush

# Импортируем движок из соседнего файла
from compute import ImageGeneratorEngine


# --- ВСПОМОГАТЕЛЬНЫЕ КОМПОНЕНТЫ ---

class ToggleSwitchButton(QPushButton):
    stateChanged = pyqtSignal(bool)

    def __init__(self, text, parent=None):
        super().__init__(text, parent)
        self.setCheckable(True)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.clicked.connect(self._on_clicked)
        self._update_style()

    def _on_clicked(self):
        self._update_style()
        self.stateChanged.emit(self.isChecked())

    def _update_style(self):
        self.setProperty("active", self.isChecked())
        self.style().unpolish(self)
        self.style().polish(self)

    def paintEvent(self, event):
        super().paintEvent(event)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        circle_size = 7
        ui_grey = QColor("#A0A0A0")
        cy = self.rect().height() / 2
        cx = self.rect().width() - 25
        painter.setPen(QPen(ui_grey, 1.2))
        rect = QRect(int(cx - circle_size / 2), int(cy - circle_size / 2), circle_size, circle_size)
        if self.isChecked():
            painter.setBrush(QBrush(ui_grey))
        else:
            painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawEllipse(rect)
        painter.end()


class CustomComboBox(QComboBox):
    def paintEvent(self, event):
        super().paintEvent(event)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        icon_size = 10
        cx = self.rect().width() - 25
        cy = self.rect().height() / 2
        icon_pixmap = self.style().standardIcon(QStyle.StandardPixmap.SP_TitleBarUnshadeButton).pixmap(icon_size,
                                                                                                       icon_size)
        image = icon_pixmap.toImage()
        image.invertPixels()
        painter.drawPixmap(int(cx - icon_size / 2), int(cy - icon_size / 2), QPixmap.fromImage(image))
        painter.end()


class WorkerThread(QThread):
    def __init__(self, engine, params):
        super().__init__()
        self.engine = engine
        self.params = params

    def run(self):
        self.engine.generate(self.params)


# --- СТИЛИ ---

MODERN_STYLE = """
QMainWindow { background-color: #121212; }
QWidget { 
    background-color: #121212; 
    color: #E0E0E0; 
    font-family: 'Segoe UI', sans-serif; 
}
QFrame#SideBar { background-color: #1C1C1C; border-right: 1px solid #3B3B3B; }
QLabel#Header { 
    color: #FFFFFF; font-weight: bold; font-size: 14px; 
    border-bottom: 1px solid #3B3B3B; padding: 15px;
    background-color: #262626;
    qproperty-alignment: 'AlignCenter';
}
QFrame#TabContainer { background-color: #1C1C1C; border-bottom: 1px solid #3B3B3B; }
QPushButton.TabBtn { 
    background-color: transparent; border: none; color: #888888; 
    font-size: 10px; font-weight: bold; padding: 10px; 
}
QPushButton.TabBtn:hover { color: #FFFFFF; }
QPushButton.TabBtn[active="true"] { color: #FFFFFF; border-bottom: 2px solid #505050; }
QLabel#ParamLabel { color: #888888; font-size: 10px; text-transform: uppercase; margin-top: 15px; margin-left: 10px; }
QLineEdit, QComboBox, QPushButton[checkable="true"] { 
    background-color: #262626; border: 1px solid #3B3B3B; 
    padding: 8px 10px; color: #FFFFFF; border-radius: 4px; margin: 5px 10px;
    text-align: left; min-height: 20px; 
}
QLineEdit:focus, QComboBox:focus, QPushButton[active="true"] { 
    border: 1px solid #505050; background-color: #2D2D2D;
}
QComboBox::drop-down { border: none; background: transparent; width: 30px; }
QPushButton#ExecuteBtn { 
    background-color: #3B3B3B; border: 1px solid #505050; color: #FFFFFF; 
    padding: 12px; font-weight: bold; margin: 15px 10px; border-radius: 4px;
}
QPushButton#ExecuteBtn:hover { background-color: #4A4A4A; }
QStatusBar { background-color: #1C1C1C; color: #777777; border-top: 1px solid #3B3B3B; font-size: 10px; }
"""


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("ResP's Diffraction Lab V0.7")
        self.resize(1200, 800)
        self.setStyleSheet(MODERN_STYLE)

        self.current_images = []
        self.engine = ImageGeneratorEngine()
        self._init_ui()

        self.setStatusBar(QStatusBar(self))
        self.statusBar().showMessage("LOADING COMPLETED")

    def _init_ui(self):
        container = QWidget()
        self.setCentralWidget(container)
        main_layout = QHBoxLayout(container)
        main_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.setSpacing(0)

        sidebar = QFrame()
        sidebar.setObjectName("SideBar")
        sidebar.setFixedWidth(260)
        sidebar_v = QVBoxLayout(sidebar)
        sidebar_v.setContentsMargins(0, 0, 0, 0)
        sidebar_v.setSpacing(0)

        sidebar_v.addWidget(QLabel("CONTROL PANEL", objectName="Header"))

        self.btn_run = QPushButton("RUN SIMULATION")
        self.btn_run.setObjectName("ExecuteBtn")
        self.btn_run.clicked.connect(self._start_sim)
        sidebar_v.addWidget(self.btn_run)

        tab_bar = QFrame()
        tab_bar.setObjectName("TabContainer")
        tab_layout = QHBoxLayout(tab_bar)
        tab_layout.setContentsMargins(5, 0, 5, 0)
        tab_layout.setSpacing(0)

        self.tabs = []
        for name in ["GENERAL", "SOURCE", "LENS"]:
            btn = QPushButton(name)
            btn.setProperty("class", "TabBtn")
            btn.clicked.connect(self._switch_tab)
            tab_layout.addWidget(btn)
            self.tabs.append(btn)

        sidebar_v.addWidget(tab_bar)
        self.stack = QStackedWidget()

        # --- PAGE: GENERAL ---
        self.page_general = QWidget()
        gen_layout = QVBoxLayout(self.page_general)
        gen_layout.setAlignment(Qt.AlignmentFlag.AlignTop)

        gen_layout.addWidget(QLabel("Wavelength (nm)", objectName="ParamLabel"))
        self.input_wave = QLineEdit("632.8")
        gen_layout.addWidget(self.input_wave)

        gen_layout.addWidget(QLabel("Resolution (px)", objectName="ParamLabel"))
        self.input_res = QLineEdit("1024")
        gen_layout.addWidget(self.input_res)

        gen_layout.addWidget(QLabel("Simulation Width (mm)", objectName="ParamLabel"))
        self.input_sim_width = QLineEdit("1.0")
        gen_layout.addWidget(self.input_sim_width)

        gen_layout.addWidget(QLabel("Propagation Method", objectName="ParamLabel"))
        self.combo_prop = CustomComboBox()
        self.combo_prop.addItems(["Rayleigh-Sommerfeld", "Fast Fourier Transform"])
        gen_layout.addWidget(self.combo_prop)

        gen_layout.addWidget(QLabel("OBSERVATION PLANES", objectName="ParamLabel"))
        # Добавлены плоскости источника и линзы
        self.toggle_src_plane = ToggleSwitchButton("Source Plane")
        self.toggle_lens_plane = ToggleSwitchButton("Lens Plane")
        self.toggle_05f = ToggleSwitchButton("0.5 Focal Distance")
        self.toggle_10f = ToggleSwitchButton("Focal Distance (f)")
        self.toggle_20f = ToggleSwitchButton("2.0 Focal Distance")

        self.toggle_custom = ToggleSwitchButton("Custom Distance")
        self.label_custom_dist = QLabel("Custom Distance (mm)", objectName="ParamLabel")
        self.input_custom_dist = QLineEdit("15.0")
        self.label_custom_dist.setVisible(False)
        self.input_custom_dist.setVisible(False)
        self.toggle_custom.stateChanged.connect(self._toggle_custom_plane)

        self.toggle_10f.setChecked(True)

        gen_layout.addWidget(self.toggle_src_plane)
        gen_layout.addWidget(self.toggle_lens_plane)
        gen_layout.addWidget(self.toggle_05f)
        gen_layout.addWidget(self.toggle_10f)
        gen_layout.addWidget(self.toggle_20f)
        gen_layout.addWidget(self.toggle_custom)
        gen_layout.addWidget(self.label_custom_dist)
        gen_layout.addWidget(self.input_custom_dist)

        self.stack.addWidget(self.page_general)

        # --- PAGE: SOURCE ---
        self.page_source = QWidget()
        src_layout = QVBoxLayout(self.page_source)
        src_layout.setAlignment(Qt.AlignmentFlag.AlignTop)

        src_layout.addWidget(QLabel("Source Type", objectName="ParamLabel"))
        self.combo_source_type = CustomComboBox()
        self.combo_source_type.addItems(["Plane wave", "Spherical wave", "Gauss beam"])
        src_layout.addWidget(self.combo_source_type)

        src_layout.addWidget(QLabel("Distance (mm)", objectName="ParamLabel"))
        self.input_src_dist = QLineEdit("0.0")
        src_layout.addWidget(self.input_src_dist)

        src_layout.addWidget(QLabel("SOURCE MASKING", objectName="ParamLabel"))
        self.btn_use_mask = ToggleSwitchButton("Use Aperture Mask")
        self.btn_use_mask.stateChanged.connect(self._toggle_source_mask_params)
        src_layout.addWidget(self.btn_use_mask)

        self.label_src_mask_type = QLabel("Mask Shape", objectName="ParamLabel")
        self.combo_src_mask_type = CustomComboBox()
        self.combo_src_mask_type.addItems(["Circle", "Square"])
        self.label_src_mask_size = QLabel("Mask Size (mm)", objectName="ParamLabel")
        self.input_src_mask_size = QLineEdit("0.5")

        src_layout.addWidget(self.label_src_mask_type)
        src_layout.addWidget(self.combo_src_mask_type)
        src_layout.addWidget(self.label_src_mask_size)
        src_layout.addWidget(self.input_src_mask_size)
        self.stack.addWidget(self.page_source)

        # --- PAGE: LENS ---
        self.page_lens = QWidget()
        lens_layout = QVBoxLayout(self.page_lens)
        lens_layout.setAlignment(Qt.AlignmentFlag.AlignTop)
        lens_layout.addWidget(QLabel("Lens Type", objectName="ParamLabel"))
        self.combo_mode = CustomComboBox()
        self.combo_mode.addItems(["Fresnel Zone Plate", "Photon Sieve", "Circle", "Square", "Lens"])
        self.combo_mode.currentTextChanged.connect(self._toggle_lens_params)
        lens_layout.addWidget(self.combo_mode)

        lens_layout.addWidget(QLabel("Size (mm)", objectName="ParamLabel"))
        self.input_mask_size = QLineEdit("0.75")
        lens_layout.addWidget(self.input_mask_size)

        self.label_lens_focal = QLabel("Focal Length (mm)", objectName="ParamLabel")
        self.input_lens_focal = QLineEdit("10.0")
        lens_layout.addWidget(self.label_lens_focal)
        lens_layout.addWidget(self.input_lens_focal)
        self.stack.addWidget(self.page_lens)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(self.stack)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        sidebar_v.addWidget(scroll)

        main_layout.addWidget(sidebar)

        self.res_area = QFrame()
        self.res_layout = QHBoxLayout(self.res_area)
        self.res_layout.setContentsMargins(20, 20, 20, 20)
        self.res_layout.setSpacing(15)

        self.img_display_placeholder = QLabel("NO DATA")
        self.img_display_placeholder.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.img_display_placeholder.setStyleSheet("border: 1px dashed #333; background: #0A0A0A; color: #444;")
        self.res_layout.addWidget(self.img_display_placeholder)

        main_layout.addWidget(self.res_area, stretch=1)

        self._set_active_tab(0)
        self._toggle_lens_params(self.combo_mode.currentText())
        self._toggle_source_mask_params(False)

    def _toggle_source_mask_params(self, is_checked):
        self.label_src_mask_type.setVisible(is_checked)
        self.combo_src_mask_type.setVisible(is_checked)
        self.label_src_mask_size.setVisible(is_checked)
        self.input_src_mask_size.setVisible(is_checked)

    def _toggle_lens_params(self, text):
        has_focal = text in ["Fresnel Zone Plate", "Photon Sieve", "Lens"]
        self.label_lens_focal.setVisible(has_focal)
        self.input_lens_focal.setVisible(has_focal)

    def _toggle_custom_plane(self, is_checked):
        self.label_custom_dist.setVisible(is_checked)
        self.input_custom_dist.setVisible(is_checked)

    def _switch_tab(self):
        btn = self.sender()
        self._set_active_tab(self.tabs.index(btn))

    def _set_active_tab(self, index):
        self.stack.setCurrentIndex(index)
        for i, btn in enumerate(self.tabs):
            btn.setProperty("active", i == index)
            btn.style().unpolish(btn)
            btn.style().polish(btn)

    def _start_sim(self):
        self.btn_run.setEnabled(False)
        self.statusBar().showMessage("COMPUTING...")

        try:
            wave = float(self.input_wave.text().replace(',', '.'))
            focal = float(self.input_lens_focal.text().replace(',', '.')) if self.input_lens_focal.isVisible() else 10.0
            res = int(self.input_res.text())
            sim_w = float(self.input_sim_width.text().replace(',', '.'))
            src_dist = float(self.input_src_dist.text().replace(',', '.'))
            custom_d = float(self.input_custom_dist.text().replace(',', '.'))
        except:
            wave, focal, res, sim_w, src_dist = 632.8, 10.0, 1024, 1.0, 0.0

        planes = []
        if self.toggle_src_plane.isChecked(): planes.append("source")  # Плоскость источника
        if self.toggle_lens_plane.isChecked(): planes.append("lens")  # Плоскость линзы
        if self.toggle_05f.isChecked(): planes.append(0.5)
        if self.toggle_10f.isChecked(): planes.append(1.0)
        if self.toggle_20f.isChecked(): planes.append(2.0)
        if self.toggle_custom.isChecked():
            planes.append(custom_d)

        params = {
            "wavelength": wave,  # float: Длина волны в нм (632.8)
            "resolution": res,  # int: Разрешение сетки в пикселях (1024)
            "sim_width": sim_w,  # float: Ширина области симуляции в мм (1.0)
            "mode": self.combo_mode.currentText(),  # str: Тип элемента (Fresnel Zone Plate, Lens и т.д.)
            "focal": focal,  # float: Фокусное расстояние в мм (10.0)
            "planes": planes,  # list[float/str]: Плоскости наблюдения (source, lens, 0.5f, 1.0f, 2.0f)
            "prop_method": self.combo_prop.currentText(),  # str: Алгоритм (Rayleigh-Sommerfeld / FFT)
            "source_type": self.combo_source_type.currentText(),  # str: Тип волны источника
            "source_distance": src_dist,  # float: Расстояние от источника до линзы в мм (0.0)
            "use_source_mask": self.btn_use_mask.isChecked(),  # bool: Использовать ли апертурную маску источника
            "source_mask_type": self.combo_src_mask_type.currentText(),  # str: Форма маски источника (Circle/Square)
            "source_mask_size": self.input_src_mask_size.text(),  # float: Размер маски источника в мм (0.5)
            "lens_size": self.input_mask_size.text()  # float: Размер линзы/элемента в мм (0.75)
        }

        self.thread = WorkerThread(self.engine, params)
        self.engine.finished.connect(self._handle_generation_finished)
        self.thread.start()

    def _handle_generation_finished(self, qimages):
        self.current_images = qimages
        self._update_image_render()
        self.btn_run.setEnabled(True)
        self.statusBar().showMessage("COMPLETED")

    def _update_image_render(self):
        while self.res_layout.count():
            child = self.res_layout.takeAt(0)
            if child.widget(): child.widget().deleteLater()

        if not self.current_images:
            placeholder = QLabel("NO DATA")
            placeholder.setAlignment(Qt.AlignmentFlag.AlignCenter)
            placeholder.setStyleSheet("border: 1px dashed #333; background: #0A0A0A; color: #444;")
            self.res_layout.addWidget(placeholder)
            return

        count = len(self.current_images)
        spacing = self.res_layout.spacing() * (count - 1)
        margins = self.res_layout.contentsMargins().left() + self.res_layout.contentsMargins().right()

        available_w = max((self.res_area.width() - margins - spacing) // count, 50)
        available_h = max(self.res_area.height() - 100, 50)

        for qimg in self.current_images:
            lbl = QLabel()
            lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
            lbl.setMinimumSize(1, 1)
            pix = QPixmap.fromImage(qimg)
            scaled = pix.scaled(available_w, available_h, Qt.AspectRatioMode.KeepAspectRatio,
                                Qt.TransformationMode.SmoothTransformation)
            lbl.setPixmap(scaled)
            lbl.setStyleSheet("border: 1px solid #3B3B3B; background: #000; border-radius: 4px;")
            self.res_layout.addWidget(lbl)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if self.current_images:
            self._update_image_render()


if __name__ == "__main__":
    multiprocessing.freeze_support()

    app = QApplication(sys.argv)
    win = MainWindow()
    win.show()
    sys.exit(app.exec())