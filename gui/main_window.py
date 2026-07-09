import sys

import re

import threading

import ctypes

import cv2

import numpy as np

from pathlib import Path

from datetime import datetime



from core.controller import DetectionController

from core.preprocessor import ImagePreprocessor

from PyQt6.QtWidgets import (

    QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QPushButton,

    QLabel, QTabWidget, QTableWidget, QTableWidgetItem, QFileDialog,

    QSpinBox, QDoubleSpinBox, QGroupBox, QGridLayout, QLineEdit, QDateEdit,

    QCheckBox, QProgressBar, QDialog, QDialogButtonBox, QScrollArea,

    QHeaderView, QSizePolicy, QBoxLayout, QFrame, QStyle

)

from PyQt6.QtGui import QImage, QPixmap

from PyQt6.QtCore import Qt, QTimer, QThread, pyqtSignal, QSize, QLocale, QDate, QSettings




LOCAL_CAMERA_COUNT = 4
IP_CAMERA_COUNT = 2
IP_CAMERA_SOURCE_OFFSET = LOCAL_CAMERA_COUNT
MAX_CAMERA_SOURCE_ID = LOCAL_CAMERA_COUNT + IP_CAMERA_COUNT - 1


class CameraPreviewLabel(QLabel):

    """Aspect-ratio-aware label for live camera preview."""

    def __init__(self, aspect_ratio: float = 16 / 9, preferred_width: int = 640, parent=None):

        super().__init__(parent)

        self._aspect_ratio = aspect_ratio
        self._preferred_width = preferred_width

        self._source_pixmap = QPixmap()

        self.setAlignment(Qt.AlignmentFlag.AlignCenter)

        policy = QSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)

        policy.setHeightForWidth(True)

        self.setSizePolicy(policy)

        self.setScaledContents(False)
        self.setFixedHeight(self.heightForWidth(self._preferred_width))


    def hasHeightForWidth(self) -> bool:

        return True


    def heightForWidth(self, width: int) -> int:

        return max(1, int(width / self._aspect_ratio))


    def sizeHint(self) -> QSize:

        width = max(self._preferred_width, self.minimumWidth())

        return QSize(width, self.heightForWidth(width))


    def set_frame_pixmap(self, pixmap: QPixmap):

        self._source_pixmap = QPixmap(pixmap)

        self._refresh_pixmap()


    def set_placeholder(self, text: str):

        self._source_pixmap = QPixmap()

        super().clear()

        super().setText(text)


    def resizeEvent(self, event):

        super().resizeEvent(event)

        self._sync_height_to_width()

        self._refresh_pixmap()


    def _refresh_pixmap(self):

        if self._source_pixmap.isNull():

            return

        scaled = self._source_pixmap.scaled(

            self.size(),

            Qt.AspectRatioMode.KeepAspectRatio,

            Qt.TransformationMode.SmoothTransformation,

        )

        super().setPixmap(scaled)


    def _sync_height_to_width(self):

        desired_height = self.heightForWidth(self.width())

        if self.minimumHeight() != desired_height or self.maximumHeight() != desired_height:

            self.setFixedHeight(desired_height)





class CameraThread(QThread):

    """Thread for camera capture only (high-FPS preview path)."""

    frame_ready = pyqtSignal(int, int, np.ndarray)

    error_occurred = pyqtSignal(int, int, str)

    def __init__(self, source_id: int = 0, capture_source=0, display_name: str = "", session_id: int = 0):

        super().__init__()

        self.is_running = False

        self.cap = None

        self.source_id = source_id
        self.capture_source = capture_source
        self.display_name = display_name or f"دوربین {source_id}"
        self.session_id = session_id



    def run(self):

        """Run camera capture loop."""

        try:

            self.cap = cv2.VideoCapture(self.capture_source)

            self._configure_capture()



            if not self.cap.isOpened():

                self.error_occurred.emit(self.session_id, self.source_id, f"{self.display_name} باز نشد")

                return



            self.is_running = True



            while self.is_running:

                ret, frame = self.cap.read()



                if not ret:

                    break



                self.frame_ready.emit(self.session_id, self.source_id, frame)



        except Exception as e:

            self.error_occurred.emit(self.session_id, self.source_id, f"Camera error: {str(e)}")

        finally:

            if self.cap:

                self.cap.release()



    def stop(self, wait: bool = True):

        """Stop camera thread."""

        self.is_running = False

        if wait and QThread.currentThread() != self:
            self.wait()

    def _configure_capture(self):

        if self.cap is None:

            return

        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 960)

        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 540)

        self.cap.set(cv2.CAP_PROP_FPS, 30)

        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)





class DetectionThread(QThread):

    """Background detection thread that processes only the latest frame."""

    detections_ready = pyqtSignal(list)

    error_occurred = pyqtSignal(str)



    def __init__(self, controller: DetectionController):

        super().__init__()

        self.controller = controller

        self.is_running = False

        self.process_every_n_frames = 3

        self._frame_counter = 0

        self._latest_frame = None

        self._lock = threading.Lock()



    def submit_frame(self, frame: np.ndarray):

        """Keep only latest frame to avoid backlog."""

        self._frame_counter += 1

        if self._frame_counter % self.process_every_n_frames != 0:

            return

        with self._lock:

            self._latest_frame = frame.copy()



    def run(self):

        """Process latest frames in the background."""

        self.is_running = True

        while self.is_running:

            frame = None

            with self._lock:

                if self._latest_frame is not None:

                    frame = self._latest_frame

                    self._latest_frame = None



            if frame is None:

                self.msleep(5)

                continue



            try:

                detections = self.controller.process_frame(frame)

                if detections:

                    self.detections_ready.emit(detections)

            except Exception as e:

                self.error_occurred.emit(f"Detection error: {str(e)}")

                self.msleep(20)



    def stop(self):

        """Stop detection thread."""

        self.is_running = False

        self.wait()





class BatchProcessingThread(QThread):

    """Thread for batch image processing."""

    progress_updated = pyqtSignal(int, int)

    processing_complete = pyqtSignal(list)

    error_occurred = pyqtSignal(str)



    def __init__(self, controller: DetectionController, image_paths: list):

        super().__init__()

        self.controller = controller

        self.image_paths = image_paths



    def run(self):

        """Process images in batch."""

        try:

            all_results = []

            for idx, _ in enumerate(self.image_paths):

                self.progress_updated.emit(idx + 1, len(self.image_paths))

                detections = self.controller.process_batch([self.image_paths[idx]])

                all_results.extend(detections)

            self.processing_complete.emit(all_results)



        except Exception as e:

            self.error_occurred.emit(f"Batch processing error: {str(e)}")





class PersianPlateDetectorGUI(QMainWindow):

    """Main GUI window for Iranian license plate detection."""



    def __init__(self):

        super().__init__()

        self.controller = None

        self.preprocessor = ImagePreprocessor()

        self.camera_thread = None
        self.camera_threads = {}
        self.camera_session_id = 0

        self.detection_thread = None

        self.batch_thread = None

        self.batch_image_paths = []

        self.current_frame = None
        self.camera_frames = {}
        self.camera_labels = {}

        self.is_dark_mode = False

        self.camera_active = False

        self.live_detection_count = 0

        self.current_fps = 0.0

        self._last_frame_ts = datetime.now()

        self.last_plate_text = '-'

        self._startup_chrome_enforced = False

        self.status_label = None
        self._latin_locale = QLocale(QLocale.Language.English, QLocale.Country.UnitedStates)
        self.settings = QSettings("IranPlateSystem", "PlateDetector")
        self.camera_source = max(0, min(MAX_CAMERA_SOURCE_ID, int(self.settings.value("camera/source", 0))))
        self.ip_camera_urls = [str(self.settings.value(f"camera/ip{i + 1}", "")) for i in range(IP_CAMERA_COUNT)]
        self.selected_camera_sources = self._load_selected_camera_sources()
        self.camera_device_names = self._detect_camera_device_names()



        self.init_ui()

        self.load_controller()



    def init_ui(self):

        """Initialize user interface."""

        self._apply_native_window_chrome()

        self.setLayoutDirection(Qt.LayoutDirection.RightToLeft)

        self.setWindowTitle("\u0633\u0627\u0645\u0627\u0646\u0647 \u062a\u0634\u062e\u06cc\u0635 \u067e\u0644\u0627\u06a9 \u062e\u0648\u062f\u0631\u0648 \u0627\u06cc\u0631\u0627\u0646\u06cc")

        self.resize(1480, 800)



        # Create central widget

        central_widget = QWidget()

        self.setCentralWidget(central_widget)
        self._build_status_bar()



        root_layout = QVBoxLayout()



        # Main content layout

        main_layout = QHBoxLayout()
        main_layout.setDirection(QBoxLayout.Direction.LeftToRight)
        main_layout.setSpacing(8)
        main_layout.addWidget(self._create_left_panel(), 1)
        main_layout.addWidget(self._create_right_panel(), 1)

        root_layout.addLayout(main_layout)

        root_layout.setContentsMargins(8, 8, 8, 8)

        root_layout.setSpacing(8)

        central_widget.setLayout(root_layout)



        self.apply_dark_theme()

        self.set_camera_inactive_placeholder()
        self._normalize_date_controls()
        self._apply_table_column_widths()
        QTimer.singleShot(0, self._apply_table_column_widths)
        self._set_status("آماده")



    def _apply_native_window_chrome(self):

        """Force native title bar with minimize/maximize/close buttons."""

        self.setWindowFlags(

            Qt.WindowType.Window

            | Qt.WindowType.WindowTitleHint

            | Qt.WindowType.WindowSystemMenuHint

            | Qt.WindowType.WindowMinimizeButtonHint

            | Qt.WindowType.WindowMaximizeButtonHint

            | Qt.WindowType.WindowCloseButtonHint

        )

        self.setWindowState(Qt.WindowState.WindowNoState)



    def enforce_native_window_chrome(self):

        """

        Re-apply native chrome after show().

        Some systems/drivers ignore first pass until a visible window exists.

        """

        self._apply_native_window_chrome()

        self.force_normal_startup_window()
        self._apply_title_bar_theme()



    def force_normal_startup_window(self):

        """Force a visible, non-maximized window that fits inside the current screen."""

        self.setWindowState(Qt.WindowState.WindowNoState)

        self.showNormal()



        screen = self.screen()

        if screen is None:

            return



        available = screen.availableGeometry()

        target_width = min(1580, max(1320, int(available.width() * 0.90)))

        target_height = min(820, max(620, int(available.height() * 0.84)))

        target_width = min(target_width, max(640, available.width() - 80))

        target_height = min(target_height, max(480, available.height() - 80))



        self.resize(target_width, target_height)

        x = available.x() + max(0, (available.width() - target_width) // 2)

        y = available.y() + max(0, (available.height() - target_height) // 2)

        self.move(x, y)



    def showEvent(self, event):

        """Reinforce normal window state after the first show on problematic systems."""

        super().showEvent(event)

        if not self._startup_chrome_enforced:

            self._startup_chrome_enforced = True

            QTimer.singleShot(0, self.enforce_native_window_chrome)

            QTimer.singleShot(120, self.enforce_native_window_chrome)

            QTimer.singleShot(350, self.enforce_native_window_chrome)

            QTimer.singleShot(800, self.force_normal_startup_window)
            QTimer.singleShot(900, self._apply_title_bar_theme)



    def _create_left_panel(self) -> QWidget:

        """Create left panel with image display."""

        panel = QFrame()
        panel.setObjectName("leftPanel")
        panel.setMinimumWidth(420)
        panel.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)



        # Image display label

        self.image_label = CameraPreviewLabel()

        self.image_label.setObjectName("cameraViewport")

        self.image_label.setMinimumSize(420, 236)

        self.image_label.setWordWrap(True)

        self.camera_grid = QGridLayout()
        self.camera_grid.setContentsMargins(0, 0, 0, 0)
        self.camera_grid.setSpacing(8)
        self.camera_grid.addWidget(self.image_label, 0, 0)
        layout.addLayout(self.camera_grid)



        return panel



    def _create_right_panel(self) -> QWidget:

        """Create right panel with controls and results."""

        panel = QFrame()
        panel.setObjectName("rightPanel")
        panel.setMinimumWidth(420)
        panel.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)



        # Tabs

        tabs = QTabWidget()
        tabs.setDocumentMode(True)
        tabs.tabBar().setExpanding(True)
        tabs.tabBar().setUsesScrollButtons(False)

        tabs.addTab(self._create_live_feed_tab(), "پخش زنده")

        tabs.addTab(self._create_batch_processing_tab(), "پردازش دسته‌ای")

        tabs.addTab(self._create_results_tab(), "نتایج")

        tabs.addTab(self._create_settings_tab(), "تنظیمات")



        layout.addWidget(tabs)



        return panel



    def _create_live_feed_tab(self) -> QWidget:

        """Create live feed tab."""

        widget = QWidget()

        layout = QVBoxLayout()



        # Control buttons

        button_layout = QHBoxLayout()
        button_layout.setDirection(QBoxLayout.Direction.RightToLeft)
        button_layout.setSpacing(8)

        self.start_camera_btn = QPushButton("شروع دوربین")
        self.start_camera_btn.setIcon(self.style().standardIcon(QStyle.StandardPixmap.SP_MediaPlay))
        self.start_camera_btn.setLayoutDirection(Qt.LayoutDirection.RightToLeft)
        self.start_camera_btn.setFixedHeight(38)
        self.start_camera_btn.setIconSize(QSize(16, 16))
        self.start_camera_btn.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)

        self.start_camera_btn.clicked.connect(self.start_camera)

        self.stop_camera_btn = QPushButton("توقف دوربین")
        self.stop_camera_btn.setIcon(self.style().standardIcon(QStyle.StandardPixmap.SP_MediaStop))
        self.stop_camera_btn.setLayoutDirection(Qt.LayoutDirection.RightToLeft)
        self.stop_camera_btn.setFixedHeight(38)
        self.stop_camera_btn.setIconSize(QSize(16, 16))
        self.stop_camera_btn.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)

        self.stop_camera_btn.clicked.connect(self.stop_camera)

        self.stop_camera_btn.setEnabled(False)



        button_layout.addWidget(self.start_camera_btn, 1)

        button_layout.addWidget(self.stop_camera_btn, 1)

        layout.addLayout(button_layout)



        # Statistics

        self.stats_label = QLabel("تعداد تشخیص: 0 | تکراری: 0")

        layout.addWidget(self.stats_label)



        # Live detections

        self.live_detections = QTableWidget()

        self.live_detections.setColumnCount(4)

        self.live_detections.setHorizontalHeaderLabels(

            ["پلاک", "زمان", "وضعیت", "مشاهده تصاویر"]

        )

        self.live_detections.setMinimumHeight(260)

        self.live_detections.setAlternatingRowColors(True)

        self.live_detections.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)

        self.live_detections.setSelectionMode(QTableWidget.SelectionMode.SingleSelection)

        self.live_detections.verticalHeader().setVisible(False)

        self.live_detections.setShowGrid(True)
        self._polish_table(self.live_detections)

        self.live_detections.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)

        self.live_detections.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)

        self.live_detections.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)

        self.live_detections.horizontalHeader().setSectionResizeMode(3, QHeaderView.ResizeMode.Fixed)

        self.live_detections.setColumnWidth(1, 92)

        self.live_detections.setColumnWidth(2, 84)

        self.live_detections.setColumnWidth(3, 124)

        layout.addWidget(self.live_detections)

        layout.setStretch(0, 0)

        layout.setStretch(1, 0)

        layout.setStretch(2, 1)



        widget.setLayout(layout)

        return widget



    def _create_batch_processing_tab(self) -> QWidget:

        """Create batch processing tab."""

        widget = QWidget()

        layout = QVBoxLayout()



        # File selection

        file_button_layout = QHBoxLayout()
        file_button_layout.setDirection(QBoxLayout.Direction.RightToLeft)
        file_button_layout.setSpacing(8)

        self.select_files_btn = QPushButton("انتخاب تصاویر")
        self.select_files_btn.setIcon(self.style().standardIcon(QStyle.StandardPixmap.SP_DialogOpenButton))
        self.select_files_btn.setFixedHeight(38)
        self.select_files_btn.setIconSize(QSize(16, 16))
        self.select_files_btn.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)

        self.select_files_btn.clicked.connect(self.select_batch_images)

        self.process_batch_btn = QPushButton("پردازش دسته‌ای")
        self.process_batch_btn.setIcon(self.style().standardIcon(QStyle.StandardPixmap.SP_MediaPlay))
        self.process_batch_btn.setFixedHeight(38)
        self.process_batch_btn.setIconSize(QSize(16, 16))
        self.process_batch_btn.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)

        self.process_batch_btn.clicked.connect(self.process_batch)

        self.process_batch_btn.setEnabled(False)



        file_button_layout.addWidget(self.select_files_btn)

        file_button_layout.addWidget(self.process_batch_btn)

        layout.addLayout(file_button_layout)



        # Selected files info

        self.batch_files_label = QLabel("هیچ فایلی انتخاب نشده است")

        layout.addWidget(self.batch_files_label)



        # Progress bar

        self.batch_progress = QProgressBar()

        self.batch_progress.setVisible(False)

        layout.addWidget(self.batch_progress)



        # Batch results

        self.batch_results_table = QTableWidget()

        self.batch_results_table.setColumnCount(3)

        self.batch_results_table.setHorizontalHeaderLabels(

            ["پلاک", "زمان تشخیص", "مشاهده تصاویر"]

        )

        self.batch_results_table.setAlternatingRowColors(True)

        self.batch_results_table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)

        self.batch_results_table.setSelectionMode(QTableWidget.SelectionMode.SingleSelection)

        self.batch_results_table.verticalHeader().setVisible(False)

        self.batch_results_table.setShowGrid(True)
        self._polish_table(self.batch_results_table)

        self.batch_results_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)

        self.batch_results_table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)

        self.batch_results_table.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeMode.Fixed)

        self.batch_results_table.setColumnWidth(1, 170)

        self.batch_results_table.setColumnWidth(2, 124)

        self.batch_results_table.setMinimumHeight(360)

        layout.addWidget(self.batch_results_table)

        layout.setStretch(0, 0)

        layout.setStretch(1, 0)

        layout.setStretch(2, 0)

        layout.setStretch(3, 1)



        widget.setLayout(layout)

        return widget



    def _create_results_tab(self) -> QWidget:

        """Create results tab."""

        widget = QWidget()

        layout = QVBoxLayout()



        # Search and filter

        search_layout = QGridLayout()
        search_layout.setHorizontalSpacing(8)
        search_layout.setVerticalSpacing(8)

        search_layout.addWidget(QLabel("پلاک:"), 0, 0)

        self.result_plate_search = QLineEdit()
        self.result_plate_search.setPlaceholderText("شماره یا بخشی از پلاک")
        self.result_plate_search.setLayoutDirection(Qt.LayoutDirection.LeftToRight)
        self.result_plate_search.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        self.result_plate_search.returnPressed.connect(self.search_results)
        search_layout.addWidget(self.result_plate_search, 0, 1)

        self.result_date_check = QCheckBox("تاریخ")
        search_layout.addWidget(self.result_date_check, 0, 2)

        self.result_date_edit = QDateEdit()
        self.result_date_edit.setCalendarPopup(True)
        self.result_date_edit.setLocale(self._latin_locale)
        self.result_date_edit.setDisplayFormat("yyyy-MM-dd")
        self.result_date_edit.setDate(QDate.currentDate())
        self.result_date_edit.setLayoutDirection(Qt.LayoutDirection.LeftToRight)
        self.result_date_edit.lineEdit().setLayoutDirection(Qt.LayoutDirection.LeftToRight)
        self.result_date_edit.lineEdit().setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        search_layout.addWidget(self.result_date_edit, 0, 3)

        self.search_results_btn = QPushButton("جستجو")
        self.search_results_btn.setIcon(self.style().standardIcon(QStyle.StandardPixmap.SP_FileDialogContentsView))
        self.search_results_btn.setMinimumHeight(34)
        self.search_results_btn.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        self.search_results_btn.clicked.connect(self.search_results)
        search_layout.addWidget(self.search_results_btn, 0, 4)

        self.search_box = QPushButton("بارگذاری همه")
        self.search_box.setIcon(self.style().standardIcon(QStyle.StandardPixmap.SP_BrowserReload))
        self.search_box.setMinimumHeight(34)
        self.search_box.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)

        self.search_box.clicked.connect(self.load_all_results)

        search_layout.addWidget(self.search_box, 0, 5)
        search_layout.setColumnStretch(1, 1)

        layout.addLayout(search_layout)



        # Results table

        self.results_table = QTableWidget()

        self.results_table.setColumnCount(5)

        self.results_table.setHorizontalHeaderLabels(

            ["شناسه", "پلاک", "زمان تشخیص", "تکراری", "عملیات"]

        )

        self.results_table.setAlternatingRowColors(True)

        self.results_table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)

        self.results_table.setSelectionMode(QTableWidget.SelectionMode.SingleSelection)

        self.results_table.verticalHeader().setVisible(False)

        self.results_table.setShowGrid(True)
        self._polish_table(self.results_table)

        self.results_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)

        self.results_table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)

        self.results_table.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)

        self.results_table.horizontalHeader().setSectionResizeMode(3, QHeaderView.ResizeMode.ResizeToContents)

        self.results_table.horizontalHeader().setSectionResizeMode(4, QHeaderView.ResizeMode.Fixed)

        self.results_table.setColumnWidth(4, 110)

        layout.addWidget(self.results_table)



        # Export buttons

        export_layout = QHBoxLayout()
        export_layout.setDirection(QBoxLayout.Direction.RightToLeft)

        self.export_csv_btn = QPushButton("خروجی CSV")
        self.export_csv_btn.setIcon(self.style().standardIcon(QStyle.StandardPixmap.SP_DialogSaveButton))
        self.export_csv_btn.setMinimumHeight(34)
        self.export_csv_btn.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)

        self.export_csv_btn.clicked.connect(self.export_csv)

        self.export_excel_btn = QPushButton("خروجی Excel")
        self.export_excel_btn.setIcon(self.style().standardIcon(QStyle.StandardPixmap.SP_DialogSaveButton))
        self.export_excel_btn.setMinimumHeight(34)
        self.export_excel_btn.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)

        self.export_excel_btn.clicked.connect(self.export_excel)



        export_layout.addWidget(self.export_csv_btn)

        export_layout.addWidget(self.export_excel_btn)

        export_layout.addStretch()

        layout.addLayout(export_layout)



        widget.setLayout(layout)

        return widget



    def _create_settings_tab(self) -> QWidget:

        """Create settings tab."""

        widget = QWidget()

        layout = QVBoxLayout()



        # Detection settings

        detection_group = QGroupBox("تنظیمات تشخیص")

        detection_layout = QGridLayout()



        detection_layout.addWidget(QLabel("آستانه اطمینان:"), 0, 0)

        self.confidence_spinbox = QDoubleSpinBox()
        self._use_latin_numbers(self.confidence_spinbox)

        self.confidence_spinbox.setRange(0.0, 1.0)

        self.confidence_spinbox.setSingleStep(0.1)

        self.confidence_spinbox.setValue(0.5)

        self.confidence_spinbox.valueChanged.connect(

            lambda v: self.controller.set_confidence_threshold(v) if self.controller else None

        )

        detection_layout.addWidget(self.confidence_spinbox, 0, 1)



        detection_layout.addWidget(QLabel("بازه تکرار (ثانیه):"), 1, 0)

        self.cooldown_spinbox = QSpinBox()
        self._use_latin_numbers(self.cooldown_spinbox)

        self.cooldown_spinbox.setRange(0, 3600)

        self.cooldown_spinbox.setValue(30)

        self.cooldown_spinbox.valueChanged.connect(

            lambda v: self.controller.set_cooldown(v) if self.controller else None

        )

        detection_layout.addWidget(self.cooldown_spinbox, 1, 1)



        detection_layout.addWidget(QLabel("تعداد رای تایید پلاک:"), 2, 0)

        self.track_votes_spinbox = QSpinBox()
        self._use_latin_numbers(self.track_votes_spinbox)

        self.track_votes_spinbox.setRange(1, 6)

        self.track_votes_spinbox.setValue(1)

        self.track_votes_spinbox.valueChanged.connect(

            lambda v: self.controller.set_track_confirm_votes(v) if self.controller else None

        )

        detection_layout.addWidget(self.track_votes_spinbox, 2, 1)



        detection_group.setLayout(detection_layout)

        layout.addWidget(detection_group)



        camera_group = QGroupBox("منبع دوربین")

        camera_layout = QGridLayout()

        camera_layout.addWidget(QLabel("دوربین‌های محلی:"), 0, 0, 1, 2)

        self.camera_source_checks = []
        for source_index in range(LOCAL_CAMERA_COUNT):
            source_check = QCheckBox(self._camera_source_label(source_index))
            source_check.setToolTip(self._camera_source_label(source_index, shorten=False))
            source_check.setChecked(source_index in self.selected_camera_sources)
            self.camera_source_checks.append(source_check)
            camera_layout.addWidget(source_check, 1 + (source_index // 2), source_index % 2)

        camera_layout.addWidget(QLabel("دوربین‌های IP:"), 3, 0, 1, 2)

        self.ip_camera_checks = []
        self.ip_camera_inputs = []
        for ip_index in range(IP_CAMERA_COUNT):
            source_index = IP_CAMERA_SOURCE_OFFSET + ip_index
            source_check = QCheckBox(f"دوربین IP {ip_index + 1}")
            source_check.setChecked(source_index in self.selected_camera_sources)
            self.ip_camera_checks.append(source_check)
            camera_layout.addWidget(source_check, 4 + ip_index, 0)

            source_input = QLineEdit()
            source_input.setPlaceholderText("rtsp://user:pass@192.168.1.10:554/stream")
            source_input.setText(self.ip_camera_urls[ip_index])
            source_input.setLayoutDirection(Qt.LayoutDirection.LeftToRight)
            self.ip_camera_inputs.append(source_input)
            camera_layout.addWidget(source_input, 4 + ip_index, 1)

        self.apply_camera_source_btn = QPushButton("اعمال")
        self.apply_camera_source_btn.clicked.connect(self.apply_camera_source)
        camera_layout.addWidget(self.apply_camera_source_btn, 6, 0, 1, 2)

        camera_group.setLayout(camera_layout)

        layout.addWidget(camera_group)



        # Theme settings

        theme_group = QGroupBox("تنظیمات ظاهری")

        theme_layout = QVBoxLayout()



        self.dark_mode_check = QCheckBox("حالت تیره")

        self.dark_mode_check.setChecked(True)

        self.dark_mode_check.stateChanged.connect(self.toggle_theme)

        theme_layout.addWidget(self.dark_mode_check)

        theme_group.setLayout(theme_layout)

        layout.addWidget(theme_group)



        designers_group = QGroupBox("توسعه دهنده")

        designers_layout = QVBoxLayout()

        designers_label = QLabel("امیرعلی حیدری")

        designers_label.setWordWrap(True)

        designers_layout.addWidget(designers_label)

        designers_group.setLayout(designers_layout)

        layout.addWidget(designers_group)



        layout.addStretch()



        widget.setLayout(layout)

        return widget



    def load_controller(self):

        """Load detection controller."""

        try:

            self.controller = DetectionController()

            self.showMessage("Controller loaded successfully", "success")

        except Exception as e:

            self.showMessage(f"Error loading controller: {str(e)}", "error")


    def _load_selected_camera_sources(self) -> list:

        """Load checked camera sources from settings."""

        raw_sources = self.settings.value("camera/sources", "")
        selected_sources = []

        if raw_sources:
            for raw_source in str(raw_sources).split(","):
                try:
                    source_index = int(raw_source.strip())
                except ValueError:
                    continue
                if not (0 <= source_index <= MAX_CAMERA_SOURCE_ID):
                    continue
                if self._is_ip_camera_source(source_index) and not self._ip_camera_url(source_index):
                    continue
                if source_index not in selected_sources:
                    selected_sources.append(source_index)

        if not selected_sources:
            if self._is_ip_camera_source(self.camera_source) or not (0 <= self.camera_source < LOCAL_CAMERA_COUNT):
                self.camera_source = 0
            selected_sources = [self.camera_source]

        if self.camera_source not in selected_sources:
            self.camera_source = selected_sources[0]

        return selected_sources


    def _detect_camera_device_names(self) -> list:

        """Best-effort camera display names for settings labels."""

        try:
            from PyQt6.QtMultimedia import QMediaDevices

            names = []
            for camera_device in QMediaDevices.videoInputs():
                description = camera_device.description().strip()
                if description and description not in names:
                    names.append(description)
            return names
        except Exception:
            return []


    def _camera_source_label(self, source_index: int, shorten: bool = True) -> str:

        """Build a visual label for a camera source without changing its OpenCV index."""

        if self._is_ip_camera_source(source_index):
            ip_index = source_index - IP_CAMERA_SOURCE_OFFSET
            return f"دوربین IP {ip_index + 1}"

        base_label = f"دوربین {source_index}"
        if source_index >= len(self.camera_device_names):
            return base_label

        device_name = self.camera_device_names[source_index]
        if shorten and len(device_name) > 34:
            device_name = f"{device_name[:31]}..."
        return f"{base_label} - {device_name}"


    def _is_ip_camera_source(self, source_index: int) -> bool:

        return IP_CAMERA_SOURCE_OFFSET <= source_index <= MAX_CAMERA_SOURCE_ID


    def _ip_camera_url(self, source_index: int) -> str:

        ip_index = source_index - IP_CAMERA_SOURCE_OFFSET
        if 0 <= ip_index < len(self.ip_camera_urls):
            return self.ip_camera_urls[ip_index].strip()
        return ""


    def _capture_source_for(self, source_index: int):

        if self._is_ip_camera_source(source_index):
            return self._ip_camera_url(source_index)
        return source_index


    def _polish_table(self, table: QTableWidget):

        """Apply shared table ergonomics."""

        table.setWordWrap(False)
        table.setSortingEnabled(False)
        table.horizontalHeader().setHighlightSections(False)
        table.horizontalHeader().setDefaultAlignment(Qt.AlignmentFlag.AlignCenter)
        table.verticalHeader().setDefaultSectionSize(44)


    def _use_latin_numbers(self, widget):

        """Keep numeric controls readable with Latin digits in RTL UI."""

        widget.setLocale(self._latin_locale)
        widget.setLayoutDirection(Qt.LayoutDirection.LeftToRight)
        if hasattr(widget, "setAlignment"):
            widget.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        if hasattr(widget, "lineEdit"):
            widget.lineEdit().setLayoutDirection(Qt.LayoutDirection.LeftToRight)
            widget.lineEdit().setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)


    def apply_camera_source(self):

        """Apply selected camera sources and restart cameras if needed."""

        self.ip_camera_urls = [source_input.text().strip() for source_input in self.ip_camera_inputs]

        selected_sources = [
            source_index
            for source_index, source_check in enumerate(self.camera_source_checks)
            if source_check.isChecked()
        ]

        missing_ip_sources = []
        for ip_index, source_check in enumerate(self.ip_camera_checks):
            source_index = IP_CAMERA_SOURCE_OFFSET + ip_index
            if source_check.isChecked():
                if self.ip_camera_urls[ip_index]:
                    selected_sources.append(source_index)
                else:
                    missing_ip_sources.append(ip_index + 1)

        if missing_ip_sources:
            missing_text = "، ".join(str(index) for index in missing_ip_sources)
            self.showMessage(f"آدرس دوربین IP {missing_text} وارد نشده است", "error")
            return

        if not selected_sources:
            self.camera_source_checks[0].setChecked(True)
            self.showMessage("حداقل یک دوربین باید انتخاب شود", "error")
            return

        for ip_index, ip_url in enumerate(self.ip_camera_urls):
            self.settings.setValue(f"camera/ip{ip_index + 1}", ip_url)

        self.settings.setValue("camera/source", selected_sources[0])
        self.settings.setValue("camera/sources", ",".join(str(source) for source in selected_sources))

        was_active = self.camera_active
        if selected_sources == self.selected_camera_sources and not was_active:
            self.camera_source = selected_sources[0]
            self.showMessage("منبع دوربین ذخیره شد", "success")
            return

        if was_active:
            self.stop_camera(show_status=False)

        self.selected_camera_sources = selected_sources
        self.camera_source = selected_sources[0]

        if was_active:
            self.start_camera()
        else:
            self.set_camera_inactive_placeholder()
            sources_text = "، ".join(self._camera_source_label(source, shorten=False) for source in selected_sources)
            self.showMessage(f"منبع دوربین به {sources_text} تغییر کرد", "success")



    def _normalize_date_controls(self):

        """Re-apply date formatting after the full RTL widget tree is built."""

        if hasattr(self, "result_date_edit"):

            self.result_date_edit.setLocale(self._latin_locale)
            self.result_date_edit.setDisplayFormat("yyyy-MM-dd")
            self.result_date_edit.setLayoutDirection(Qt.LayoutDirection.LeftToRight)
            self.result_date_edit.lineEdit().setLayoutDirection(Qt.LayoutDirection.LeftToRight)
            self.result_date_edit.lineEdit().setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)


    def _apply_table_column_widths(self):

        """Keep action columns wide enough for their buttons."""

        if hasattr(self, "live_detections"):
            self.live_detections.setColumnWidth(3, 124)
            self.live_detections.horizontalHeader().resizeSection(3, 124)

        if hasattr(self, "batch_results_table"):
            self.batch_results_table.setColumnWidth(2, 124)
            self.batch_results_table.horizontalHeader().resizeSection(2, 124)

        if hasattr(self, "results_table"):
            self.results_table.setColumnWidth(4, 110)
            self.results_table.horizontalHeader().resizeSection(4, 110)


    def _style_action_button(self, button: QPushButton, width: int = 104):

        """Make action buttons compact and predictable inside layouts."""

        button.setFixedWidth(width)
        button.setFixedHeight(32)
        button.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        button.setLayoutDirection(Qt.LayoutDirection.RightToLeft)
        button.setIconSize(QSize(16, 16))


    def _centered_cell_button(self, button: QPushButton) -> QWidget:

        """Wrap a table button so it stays inside the cell."""

        self._style_action_button(button, max(88, button.sizeHint().width()))

        wrapper = QWidget()
        wrapper.setObjectName("tableButtonWrapper")
        layout = QHBoxLayout(wrapper)
        layout.setContentsMargins(2, 3, 2, 3)
        layout.setSpacing(0)
        layout.addWidget(button)
        return wrapper



    def start_camera(self):

        """Start camera feed."""

        if not self.controller:

            self.showMessage("Controller not loaded", "error")

            return


        self.camera_session_id += 1
        session_id = self.camera_session_id


        self._setup_camera_viewports()

        self.detection_thread = DetectionThread(self.controller)

        self.detection_thread.detections_ready.connect(self.update_detections)

        self.detection_thread.error_occurred.connect(self.handle_detection_error)

        self.camera_active = True

        self.live_detection_count = 0

        self.current_fps = 0.0

        self.last_plate_text = "-"

        self._last_frame_ts = datetime.now()

        self._refresh_live_stats()

        self.detection_thread.start()

        self.camera_threads = {}
        for source_index in self.selected_camera_sources:
            camera_thread = CameraThread(
                source_index,
                self._capture_source_for(source_index),
                self._camera_source_label(source_index, shorten=False),
                session_id,
            )
            camera_thread.frame_ready.connect(self.update_frame)
            camera_thread.error_occurred.connect(self.handle_camera_error)
            camera_thread.finished.connect(camera_thread.deleteLater)
            self.camera_threads[source_index] = camera_thread
            camera_thread.start()



        self.start_camera_btn.setEnabled(False)

        self.stop_camera_btn.setEnabled(True)

        sources_text = "، ".join(self._camera_source_label(source, shorten=False) for source in self.selected_camera_sources)
        if len(self.selected_camera_sources) == 1:
            self.showMessage(f"{sources_text} شروع شد", "info")
        else:
            self.showMessage(f"{sources_text} شروع شدند", "info")



    def stop_camera(self, show_status: bool = True):

        """Stop camera feed."""

        self.camera_active = False
        self.camera_session_id += 1

        for camera_thread in list(self.camera_threads.values()):

            camera_thread.stop(wait=False)

        self.camera_threads = {}
        self.camera_thread = None

        if self.detection_thread:

            self.detection_thread.stop()

            self.detection_thread = None



        self.start_camera_btn.setEnabled(True)

        self.stop_camera_btn.setEnabled(False)

        self.current_frame = None
        self.camera_frames = {}

        self.set_camera_inactive_placeholder()

        self._refresh_live_stats()

        if show_status:
            self.showMessage("Camera stopped", "info")



    def update_frame(self, session_id: int, source_index: int, frame: np.ndarray):

        """Update frame display."""

        if not self.camera_active or session_id != self.camera_session_id:

            return

        self.camera_frames[source_index] = frame

        if source_index == self.camera_source:
            now = datetime.now()

            dt = (now - self._last_frame_ts).total_seconds()

            if dt > 0:

                instant_fps = 1.0 / dt

                self.current_fps = (self.current_fps * 0.85) + (instant_fps * 0.15) if self.current_fps else instant_fps

            self._last_frame_ts = now

            self.current_frame = frame

        if source_index == self.camera_source and self.detection_thread:

            self.detection_thread.submit_frame(frame)

        self._refresh_live_stats()

        self.display_frame(frame, source_index)



    def update_detections(self, detections: list):

        """Update detections on frame and table."""

        if not self.camera_active:

            return

        if self.current_frame is None:

            return



        frame_display = self.current_frame.copy()

        for detection in detections:

            bbox = detection["bbox"]

            plate_text = detection["plate_text"]

            confidence = detection["confidence"]

            frame_display = self.preprocessor.draw_bbox(

                frame_display, bbox, text=plate_text, confidence=confidence

            )

            # Add to live table

            self.add_live_detection(detection)

        self.display_frame(frame_display, self.camera_source)



    def add_live_detection(self, detection: dict):

        """Add detection to live table."""

        v_bar = self.live_detections.verticalScrollBar()
        is_at_bottom = v_bar.value() == v_bar.maximum()
        row_position = self.live_detections.rowCount()

        self.live_detections.insertRow(row_position)



        self.live_detections.setCellWidget(row_position, 0, self._create_plate_boxes_widget(detection["plate_text"]))

        self.live_detections.setItem(row_position, 1,

                                    QTableWidgetItem(datetime.now().strftime("%H:%M:%S")))



        status = "تکراری" if detection["is_duplicate"] else "جدید"

        self.live_detections.setItem(row_position, 2, QTableWidgetItem(status))

        self.live_detections.setCellWidget(

            row_position,

            3,

            self._centered_cell_button(self._create_dual_image_view_button(

                detection.get("full_image_path"),

                detection.get("cropped_image_path"),

                detection.get("plate_variant_paths"),

            )),

        )

        self.live_detections.setRowHeight(row_position, 44)



        # Scroll to latest



        if is_at_bottom:
            self.live_detections.scrollToBottom()



        # Keep only last 10 detections

        if self.live_detections.rowCount() > 1000:

            self.live_detections.removeRow(0)

        if not detection["is_duplicate"]:

            self.live_detection_count += 1

        self.last_plate_text = detection.get("plate_text") or "-"

        self._refresh_live_stats()



    def display_frame(self, frame: np.ndarray, source_index: int | None = None):

        """Display frame in GUI."""

        if source_index is None:
            source_index = self.camera_source

        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        image_label = self.camera_labels.get(source_index, self.image_label)
        target_width = image_label.width()
        target_height = image_label.height()
        frame_resized = self.preprocessor.resize_image(frame_rgb, target_width, target_height)



        h, w, ch = frame_resized.shape

        q_img = QImage(frame_resized.data, w, h, 3 * w, QImage.Format.Format_RGB888)

        pixmap = QPixmap.fromImage(q_img)



        image_label.setText("")
        image_label.set_frame_pixmap(pixmap)


    def _setup_camera_viewports(self):

        """Create one preview viewport for each selected camera."""

        while self.camera_grid.count():
            item = self.camera_grid.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.setParent(None)

        self.camera_labels = {}
        camera_count = len(self.selected_camera_sources)
        columns = 1 if camera_count <= 1 else 2 if camera_count <= 4 else 3
        preferred_width = 640 if camera_count <= 1 else 320 if camera_count <= 4 else 240
        minimum_width = 260 if camera_count <= 4 else 200
        minimum_height = 146 if camera_count <= 4 else 112

        for position, source_index in enumerate(self.selected_camera_sources):
            image_label = CameraPreviewLabel(preferred_width=preferred_width)
            image_label.setObjectName("cameraViewport")
            image_label.setMinimumSize(minimum_width, minimum_height)
            image_label.setWordWrap(True)
            image_label.set_placeholder(self._camera_source_label(source_index, shorten=False))

            row = position // columns
            column = position % columns
            self.camera_grid.addWidget(image_label, row, column)
            self.camera_labels[source_index] = image_label

        self.image_label = self.camera_labels.get(self.camera_source, self.image_label)



    def set_camera_inactive_placeholder(self):

        """Show placeholder text when camera is inactive."""

        self._setup_camera_viewports()
        for source_index, image_label in self.camera_labels.items():
            image_label.clear()
            image_label.set_placeholder(f"{self._camera_source_label(source_index, shorten=False)} غیرفعال است")





    def _refresh_live_stats(self):

        self.stats_label.setText(

            f"FPS: {self.current_fps:.1f} | \u062a\u0634\u062e\u06cc\u0635 \u0645\u0639\u062a\u0628\u0631: {self.live_detection_count} | \u0622\u062e\u0631\u06cc\u0646 \u067e\u0644\u0627\u06a9: {self.last_plate_text}"

        )



    def select_batch_images(self):

        """Select images for batch processing."""

        file_dialog = QFileDialog()

        file_dialog.setFileMode(QFileDialog.FileMode.ExistingFiles)

        file_dialog.setNameFilter("Media Files (*.jpg *.jpeg *.png *.bmp *.mp4 *.avi *.mkv *.mov);;Image Files (*.jpg *.jpeg *.png *.bmp);;Video Files (*.mp4 *.avi *.mkv *.mov)")



        if file_dialog.exec():

            self.batch_image_paths = file_dialog.selectedFiles()

            self.batch_files_label.setText(f"انتخاب شده: {len(self.batch_image_paths)} فایل")

            self.process_batch_btn.setEnabled(True)



    def process_batch(self):

        """Process selected batch images."""

        if not self.batch_image_paths:

            self.showMessage("هیچ فایلی انتخاب نشده است", "warning")

            return



        self.batch_thread = BatchProcessingThread(self.controller, self.batch_image_paths)

        self.batch_thread.progress_updated.connect(self.update_batch_progress)

        self.batch_thread.processing_complete.connect(self.batch_processing_complete)

        self.batch_thread.error_occurred.connect(self.handle_batch_error)

        self.batch_thread.start()



        self.batch_progress.setVisible(True)

        self.process_batch_btn.setEnabled(False)



    def update_batch_progress(self, current: int, total: int):

        """Update batch processing progress."""

        self.batch_progress.setValue(int((current / total) * 100))



    def batch_processing_complete(self, results: list):

        """Handle batch processing completion."""

        self.populate_batch_results(results)

        self.batch_progress.setVisible(False)

        self.process_batch_btn.setEnabled(True)

        self.showMessage(f"پردازش کامل شد: {len(results)} پلاک تشخیص داده شد", "success")



    def populate_batch_results(self, results: list):

        """Populate batch results table."""

        self.batch_results_table.setRowCount(len(results))



        for row, result in enumerate(results):

            self.batch_results_table.setCellWidget(row, 0, self._create_plate_boxes_widget(result["plate_text"]))

            self.batch_results_table.setItem(row, 1,

                                            QTableWidgetItem(datetime.now().strftime("%Y-%m-%d %H:%M:%S")))



            self.batch_results_table.setCellWidget(

                row,

                2,

                self._centered_cell_button(self._create_dual_image_view_button(

                    result.get("full_image_path"),

                    result.get("cropped_image_path"),

                    result.get("plate_variant_paths"),

                )),

            )

            self.batch_results_table.setRowHeight(row, 44)



    def load_all_results(self):

        """Load all results from database."""

        if not self.controller:

            return



        results = self.controller.get_all_detections()

        self.populate_results_table(results)
        self.showMessage(f"{len(results)} رکورد نمایش داده شد", "info")


    def search_results(self):

        """Filter result records by plate text and optional exact date."""

        if not self.controller:

            return

        plate_query = self._normalize_search_text(self.result_plate_search.text())
        date_filter_enabled = self.result_date_check.isChecked()
        selected_date = self.result_date_edit.date().toString("yyyy-MM-dd")

        results = self.controller.get_all_detections()

        if plate_query:

            results = [
                item for item in results
                if plate_query in self._normalize_search_text(item.get("plate_text", ""))
            ]

        if date_filter_enabled:

            results = [
                item for item in results
                if str(item.get("detected_at", "")).startswith(selected_date)
            ]

        self.populate_results_table(results)
        self.showMessage(f"{len(results)} نتیجه یافت شد", "info")


    @staticmethod
    def _normalize_search_text(value: str) -> str:

        """Normalize plate text for forgiving search."""

        digit_map = str.maketrans("۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩", "01234567890123456789")
        normalized = str(value).translate(digit_map)
        return "".join(ch for ch in normalized if ch.isalnum()).casefold()



    def populate_results_table(self, results: list):

        """Populate results table."""

        self.results_table.setRowCount(len(results))



        for row, result in enumerate(results):

            self.results_table.setItem(row, 0, QTableWidgetItem(str(result["id"])))

            self.results_table.setCellWidget(row, 1, self._create_plate_boxes_widget(result["plate_text"]))

            self.results_table.setItem(row, 2, QTableWidgetItem(str(result["detected_at"])))

            dup_status = "بله" if result["is_duplicate"] else "خیر"

            self.results_table.setItem(row, 3, QTableWidgetItem(dup_status))



            delete_btn = QPushButton("حذف")
            delete_btn.setIcon(self.style().standardIcon(QStyle.StandardPixmap.SP_TrashIcon))

            delete_btn.clicked.connect(lambda checked, rid=result["id"]: self.delete_result(rid))

            self.results_table.setCellWidget(row, 4, self._centered_cell_button(delete_btn))

            self.results_table.setRowHeight(row, 44)



    def export_csv(self):

        """Export results to CSV."""

        if not self.controller:

            return



        try:

            import pandas as pd



            results = self.controller.get_all_detections()

            df = pd.DataFrame(results)



            export_path, _ = QFileDialog.getSaveFileName(self, "خروجی CSV", "", "CSV Files (*.csv)")



            if export_path:

                df.to_csv(export_path, index=False)

                self.showMessage(f"Exported to {export_path}", "success")



        except ImportError:

            self.showMessage("Pandas library not installed", "error")

        except Exception as e:

            self.showMessage(f"Export error: {str(e)}", "error")



    def export_excel(self):

        """Export results to Excel."""

        if not self.controller:

            return



        try:

            import pandas as pd



            results = self.controller.get_all_detections()

            df = pd.DataFrame(results)



            export_path, _ = QFileDialog.getSaveFileName(self, "خروجی Excel", "", "Excel Files (*.xlsx)")



            if export_path:

                df.to_excel(export_path, index=False)

                self.showMessage(f"Exported to {export_path}", "success")



        except ImportError:

            self.showMessage("Pandas/openpyxl library not installed", "error")

        except Exception as e:

            self.showMessage(f"Export error: {str(e)}", "error")



    def delete_result(self, plate_id: int):

        """Delete a result from database."""

        if self.controller:

            self.controller.delete_detection(plate_id)

            self.load_all_results()

            self.showMessage("رکورد حذف شد", "success")



    def _create_image_view_button(self, image_path: str, title: str) -> QPushButton:

        """Create a button for viewing an image preview."""

        btn = QPushButton("مشاهده")
        btn.setIcon(self.style().standardIcon(QStyle.StandardPixmap.SP_FileDialogInfoView))
        btn.setLayoutDirection(Qt.LayoutDirection.RightToLeft)
        btn.setIconSize(QSize(16, 16))
        btn.setFixedHeight(32)

        has_image = bool(image_path and Path(image_path).exists())

        btn.setEnabled(has_image)

        if has_image:

            btn.clicked.connect(lambda checked=False, p=image_path, t=title: self.show_image_preview(p, t))

        return btn



    def _create_dual_image_view_button(
        self,
        full_image_path: str,
        plate_image_path: str,
        plate_variant_paths: list | None = None,
    ) -> QPushButton:

        """Create one button that opens both full and plate images in one dialog."""

        btn = QPushButton("مشاهده")
        btn.setIcon(self.style().standardIcon(QStyle.StandardPixmap.SP_FileDialogInfoView))
        btn.setLayoutDirection(Qt.LayoutDirection.RightToLeft)
        btn.setIconSize(QSize(16, 16))
        btn.setFixedHeight(32)

        has_any = bool(

            (full_image_path and Path(full_image_path).exists())

            or (plate_image_path and Path(plate_image_path).exists())

        )

        btn.setEnabled(has_any)

        if has_any:

            btn.clicked.connect(

                lambda checked=False, f=full_image_path, p=plate_image_path, v=plate_variant_paths: self.show_dual_image_preview(f, p, v)

            )

        return btn



    def _create_plate_boxes_widget(self, plate_text: str) -> QWidget:

        """Render plate text into fixed 8 visual boxes to preserve order."""

        chars = self._plate_to_8_chars(plate_text)

        wrapper = QWidget()

        wrapper.setObjectName("plateBoxesWrapper")
        wrapper.setLayoutDirection(Qt.LayoutDirection.LeftToRight)

        layout = QHBoxLayout()

        layout.setContentsMargins(0, 0, 0, 0)

        layout.setSpacing(0)



        for idx, ch in enumerate(chars):

            box = QLabel(ch)

            box.setProperty("plateBox", True)
            box.setLayoutDirection(Qt.LayoutDirection.LeftToRight)

            box.setAlignment(Qt.AlignmentFlag.AlignCenter)

            box.setFixedSize(20, 24)

            layout.addWidget(box)

            # Separate Iran code: 47 م 598 | 99
            if idx == 5:
                separator = QLabel("|")
                separator.setProperty("plateSeparator", True)
                separator.setAlignment(Qt.AlignmentFlag.AlignCenter)
                separator.setFixedSize(12, 24)
                layout.addWidget(separator)



        wrapper.setLayout(layout)

        return wrapper



    @staticmethod

    def _plate_to_8_chars(plate_text: str) -> list[str]:

        """

        Normalize to Iranian visual order in 8 boxes.

        Desired visual order on screen (LTR): 47 | م | 598 | 99

        Which corresponds to right-to-left reading blocks: [ایران 99] [598] [م] [47]

        """

        cleaned = "".join(ch for ch in plate_text if ch.isalnum() or ("\u0622" <= ch <= "\u06cc"))

        cleaned = cleaned.upper()



        # Keep recognized order and render in fixed grouped boxes:

        # 47 م 598 | 99  (RTL reading: [ایران 99] [598] [م] [47])



        if len(cleaned) >= 8:

            return list(cleaned[:8])

        return list(cleaned.ljust(8))



    def show_image_preview(self, image_path: str, title: str):

        """Show selected image in a modal preview dialog."""

        if not image_path or not Path(image_path).exists():

            self.showMessage("Image not found", "warning")

            return



        pixmap = QPixmap(image_path)

        if pixmap.isNull():

            self.showMessage("Unable to load image", "error")

            return



        dialog = QDialog(self)

        dialog.setWindowTitle(title)

        dialog.resize(900, 600)



        layout = QVBoxLayout(dialog)

        label = QLabel()

        label.setAlignment(Qt.AlignmentFlag.AlignCenter)

        label.setPixmap(

            pixmap.scaled(

                860,

                520,

                Qt.AspectRatioMode.KeepAspectRatio,

                Qt.TransformationMode.SmoothTransformation,

            )

        )

        layout.addWidget(label)



        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)

        buttons.rejected.connect(dialog.reject)

        buttons.accepted.connect(dialog.accept)

        layout.addWidget(buttons)

        dialog.exec()



    def show_dual_image_preview(
        self,
        full_image_path: str,
        plate_image_path: str,
        plate_variant_paths: list | None = None,
    ):

        """Show full image and plate crop together in one preview dialog."""

        if (not full_image_path or not Path(full_image_path).exists()) and (

            not plate_image_path or not Path(plate_image_path).exists()

        ):

            self.showMessage("Image not found", "warning")

            return



        dialog = QDialog(self)

        dialog.setWindowTitle("مشاهده تصاویر")

        dialog.resize(1120, 760)



        main_layout = QVBoxLayout(dialog)

        images_layout = QHBoxLayout()



        full_label = QLabel("تصویر کامل موجود نیست")

        full_label.setAlignment(Qt.AlignmentFlag.AlignCenter)

        full_label.setMinimumSize(440, 220)

        if full_image_path and Path(full_image_path).exists():

            full_pixmap = QPixmap(full_image_path)

            if not full_pixmap.isNull():

                full_label.setText("")

                full_label.setPixmap(

                    full_pixmap.scaled(

                        440,

                        220,

                        Qt.AspectRatioMode.KeepAspectRatio,

                        Qt.TransformationMode.SmoothTransformation,

                    )

                )



        plate_label = QLabel("تصویر پلاک موجود نیست")

        plate_label.setAlignment(Qt.AlignmentFlag.AlignCenter)

        plate_label.setMinimumSize(440, 220)

        if plate_image_path and Path(plate_image_path).exists():

            plate_pixmap = QPixmap(plate_image_path)

            if not plate_pixmap.isNull():

                plate_label.setText("")

                plate_label.setPixmap(

                    plate_pixmap.scaled(

                        440,

                        220,

                        Qt.AspectRatioMode.KeepAspectRatio,

                        Qt.TransformationMode.SmoothTransformation,

                    )

                )



        images_layout.addWidget(full_label)

        images_layout.addWidget(plate_label)

        main_layout.addLayout(images_layout)



        variants = self._load_plate_preview_variants(plate_image_path, plate_variant_paths)

        if variants:

            variants_scroll = QScrollArea()

            variants_scroll.setWidgetResizable(True)

            variants_widget = QWidget()

            variants_layout = QGridLayout(variants_widget)

            variants_layout.setSpacing(8)

            for index, (label_text, pixmap) in enumerate(variants):

                item = QWidget()

                item_layout = QVBoxLayout(item)

                item_layout.setContentsMargins(0, 0, 0, 0)

                item_layout.setSpacing(4)

                title = QLabel(label_text)

                title.setAlignment(Qt.AlignmentFlag.AlignCenter)
                title.setStyleSheet("font-size: 10px;")

                image_label = QLabel()

                image_label.setAlignment(Qt.AlignmentFlag.AlignCenter)

                image_label.setMinimumSize(260, 120)

                image_label.setPixmap(

                    pixmap.scaled(

                        260,

                        120,

                        Qt.AspectRatioMode.KeepAspectRatio,

                        Qt.TransformationMode.SmoothTransformation,

                    )

                )

                item_layout.addWidget(title)

                item_layout.addWidget(image_label)

                row = index // 3

                col = index % 3

                variants_layout.addWidget(item, row, col)

            variants_scroll.setWidget(variants_widget)

            variants_scroll.setMaximumHeight(340)

            main_layout.addWidget(variants_scroll)



        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        close_button = buttons.button(QDialogButtonBox.StandardButton.Close)
        if close_button:
            close_button.setText("بستن")

        buttons.rejected.connect(dialog.reject)

        buttons.accepted.connect(dialog.accept)

        main_layout.addWidget(buttons)

        dialog.exec()



    def _load_plate_preview_variants(
        self,
        plate_image_path: str,
        plate_variant_paths: list | None = None,
    ) -> list[tuple[str, QPixmap]]:

        variants: list[tuple[str, QPixmap]] = []
        needs_upscaled_variant = False

        for item in plate_variant_paths or []:

            if isinstance(item, dict):

                label = str(item.get("label", "نسخه پردازش‌شده"))

                path = item.get("path")

            else:

                label = "نسخه پردازش‌شده"

                path = item

            normalized_label = label.strip().lower()
            if normalized_label in {"اصلی", "original"}:
                needs_upscaled_variant = True
                continue
            if normalized_label in {"clahe رنگی", "color clahe"}:
                continue

            if not path or not Path(path).exists():

                continue

            pixmap = QPixmap(str(path))

            if not pixmap.isNull():

                variants.append((label, pixmap))

        if needs_upscaled_variant and plate_image_path and Path(plate_image_path).exists():

            image = self.preprocessor.load_image(plate_image_path)

            if image is not None:

                upscaled = self.preprocessor.upscale_image(image, scale=3)

                pixmap = self._pixmap_from_bgr(upscaled)

                if not pixmap.isNull():

                    variants.insert(0, ("آپ‌اسکیل شده", pixmap))

        if variants or not plate_image_path or not Path(plate_image_path).exists():

            return variants

        image = self.preprocessor.load_image(plate_image_path)

        if image is None:

            return variants

        for label, variant_image in self.preprocessor.create_plate_preview_variants(image):

            pixmap = self._pixmap_from_bgr(variant_image)

            if not pixmap.isNull():

                variants.append((label, pixmap))

        return variants



    @staticmethod
    def _pixmap_from_bgr(image: np.ndarray) -> QPixmap:

        if image is None or image.size == 0:

            return QPixmap()

        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        h, w, ch = rgb.shape

        q_img = QImage(rgb.data, w, h, ch * w, QImage.Format.Format_RGB888).copy()

        return QPixmap.fromImage(q_img)



    def toggle_theme(self):

        """Toggle between dark and light theme."""

        self.is_dark_mode = not self.is_dark_mode

        if self.is_dark_mode:

            self.apply_dark_theme()

        else:

            self.apply_light_theme()



    def apply_dark_theme(self):

        """Apply dark theme."""

        self._apply_theme(

            window_bg="#1e1e1e",

            text_color="#ffffff",

            panel_bg="#2b2b2b",

            border_color="#3f3f3f",

            primary="#0d47a1",

            primary_hover="#1565c0",

        )

        self.is_dark_mode = True
        self._apply_title_bar_theme()



    def apply_light_theme(self):

        """Apply light theme."""

        self._apply_theme(

            window_bg="#f5f7fb",

            text_color="#1d1f23",

            panel_bg="#ffffff",

            border_color="#d8dee9",

            primary="#0d47a1",

            primary_hover="#1565c0",

        )

        self.is_dark_mode = False
        self._apply_title_bar_theme()



    def _apply_title_bar_theme(self):

        """Sync native Windows title bar with the current app theme."""

        if self.is_dark_mode:

            self._set_windows_title_bar(

                dark=True,

                caption_color="#1e1e1e",

                text_color="#ffffff",

                border_color="#1e1e1e",

            )

        else:

            self._set_windows_title_bar(

                dark=False,

                caption_color="#f5f7fb",

                text_color="#1d1f23",

                border_color="#d8dee9",

            )


    def _set_windows_title_bar(self, dark: bool, caption_color: str, text_color: str, border_color: str):

        """Set native DWM caption colors on Windows 10/11."""

        if sys.platform != "win32":

            return

        try:

            hwnd = int(self.winId())

            if not hwnd:

                return

            dwmapi = ctypes.windll.dwmapi

            dark_value = ctypes.c_int(1 if dark else 0)

            # Attribute 20 is current Windows 10/11; 19 covers some older builds.
            for attribute in (20, 19):

                dwmapi.DwmSetWindowAttribute(

                    ctypes.c_void_p(hwnd),

                    ctypes.c_int(attribute),

                    ctypes.byref(dark_value),

                    ctypes.sizeof(dark_value),

                )

            for attribute, color in (

                (34, self._hex_to_colorref(border_color)),

                (35, self._hex_to_colorref(caption_color)),

                (36, self._hex_to_colorref(text_color)),

            ):

                color_value = ctypes.c_int(color)

                dwmapi.DwmSetWindowAttribute(

                    ctypes.c_void_p(hwnd),

                    ctypes.c_int(attribute),

                    ctypes.byref(color_value),

                    ctypes.sizeof(color_value),

                )

        except Exception as exc:

            print(f"[WARNING] Unable to apply title bar theme: {exc}")


    @staticmethod
    def _hex_to_colorref(hex_color: str) -> int:

        """Convert #RRGGBB to Windows COLORREF (0x00bbggrr)."""

        color = hex_color.lstrip("#")

        red = int(color[0:2], 16)

        green = int(color[2:4], 16)

        blue = int(color[4:6], 16)

        return red | (green << 8) | (blue << 16)



    def _apply_theme(self, window_bg: str, text_color: str, panel_bg: str,

                     border_color: str, primary: str, primary_hover: str):

        """Apply unified UI theme structure with a color palette."""

        stylesheet = f"""

            QMainWindow, QWidget {{

                background-color: {window_bg};

                color: {text_color};

            }}

            QFrame#leftPanel, QFrame#rightPanel {{

                background-color: transparent;

            }}

            QLabel#cameraViewport {{

                background-color: #111827;

                border: 1px solid {border_color};

                border-radius: 6px;

                color: #cbd5e1;

                font-size: 16px;

                font-weight: 600;

            }}

            QLabel#statusLabel {{

                color: {text_color};

                padding: 6px 8px;

            }}

            QStatusBar {{

                background-color: {panel_bg};

                border-top: 1px solid {border_color};

            }}

            QPushButton {{

                background-color: {primary};

                color: #ffffff;

                border: none;

                border-radius: 5px;

                padding: 7px 12px;

                min-height: 24px;

            }}

            QPushButton:hover {{

                background-color: {primary_hover};

            }}

            QPushButton:disabled {{

                background-color: #7f8c8d;

                color: #dfe6e9;

            }}

            QDialog QLabel {{

                background-color: {panel_bg};

                color: {text_color};

            }}

            QTableWidget {{

                background-color: {panel_bg};

                gridline-color: {border_color};

                alternate-background-color: {window_bg};

                border: 1px solid {border_color};

                border-radius: 5px;

                selection-background-color: {primary};

                selection-color: #ffffff;

            }}

            QTableWidget::item {{

                background-color: {panel_bg};

                color: {text_color};

                padding: 5px;

            }}

            QHeaderView::section {{

                background-color: {primary};

                color: #ffffff;

                padding: 7px 5px;

                border: none;

            }}

            QLabel[plateBox="true"] {{
                background-color: {panel_bg};
                color: {text_color};
                border: 1px solid {border_color};
                border-radius: 2px;
                font-weight: 700;
                padding: 0px;
            }}

            QLabel[plateSeparator="true"] {{
                background-color: transparent;
                color: {text_color};
                border: none;
                font-weight: 800;
                font-size: 14px;
                padding: 0px;
            }}

            QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox {{

                background-color: {panel_bg};

                color: {text_color};

                border: 1px solid {border_color};

                border-radius: 4px;

                padding: 5px;

            }}

            QGroupBox {{

                color: {text_color};

                border: 1px solid {border_color};

                border-radius: 4px;

                margin-top: 10px;

                padding-top: 10px;

            }}

            QGroupBox::title {{

                subcontrol-origin: margin;

                left: 10px;

                padding: 0 3px 0 3px;

            }}

            QTabWidget::pane {{

                border: 1px solid {border_color};

                border-radius: 5px;

            }}

            QTabBar::tab {{

                background-color: {panel_bg};

                color: {text_color};

                padding: 10px 14px;

                border: 1px solid {border_color};

                min-width: 0px;

                min-height: 30px;

                margin: 0 2px 0 2px;

            }}

            QTabBar::tab:hover {{

                background-color: {primary_hover};

                color: #ffffff;

            }}

            QTabBar::tab:selected {{

                background-color: {primary};

                color: #ffffff;

            }}

            QProgressBar {{

                background-color: {panel_bg};

                border: 1px solid {border_color};

                border-radius: 4px;

                text-align: center;

                color: {text_color};

            }}

            QProgressBar::chunk {{

                background-color: {primary};

            }}

        """

        self.setStyleSheet(stylesheet)



    def handle_camera_error(self, session_id: int, source_index: int, error_msg: str):

        """Handle camera errors."""

        if session_id != self.camera_session_id:
            return

        self.showMessage(error_msg, "error")

        camera_thread = self.camera_threads.pop(source_index, None)
        if camera_thread:
            camera_thread.stop(wait=False)

        image_label = self.camera_labels.get(source_index)
        if image_label:
            image_label.clear()
            image_label.set_placeholder(f"{self._camera_source_label(source_index, shorten=False)} در دسترس نیست")

        if source_index == self.camera_source and self.camera_threads:
            self.camera_source = sorted(self.camera_threads.keys())[0]

        if not self.camera_threads and self.camera_active:
            self.stop_camera(show_status=False)


    def handle_detection_error(self, error_msg: str):

        """Handle detection errors."""

        self.showMessage(error_msg, "error")



    def handle_batch_error(self, error_msg: str):

        """Handle batch processing errors."""

        self.showMessage(error_msg, "error")

        self.batch_progress.setVisible(False)

        self.process_batch_btn.setEnabled(True)



    def showMessage(self, message: str, msg_type: str = "info"):

        """Show status message."""

        log_message = f"[{msg_type.upper()}] {message}"
        print(log_message.encode(sys.stdout.encoding or "utf-8", errors="replace").decode(sys.stdout.encoding or "utf-8"))
        self._set_status(message)


    def _set_status(self, message: str):

        """Set the bottom status strip text."""

        if self.status_label:
            self.status_label.setText(message)


    def _build_status_bar(self):

        """Create a compact status strip at the bottom of the window."""

        self.status_label = QLabel("آماده")
        self.status_label.setObjectName("statusLabel")
        self.status_label.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self.statusBar().addPermanentWidget(self.status_label, 1)



    def closeEvent(self, event):

        """Handle window close event."""

        for camera_thread in list(self.camera_threads.values()):

            camera_thread.stop(wait=False)

        if self.detection_thread:

            self.detection_thread.stop()



        if self.controller:

            self.controller.close()



        event.accept()



    def center_window(self):

        """Center window on screen."""

        frame = self.frameGeometry()

        center = self.screen().availableGeometry().center()

        frame.moveCenter(center)

        self.move(frame.topLeft())



