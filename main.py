#!/usr/bin/env python3
"""
Iranian License Plate Detection System
Main entry point for the application
"""

import sys
import os
from pathlib import Path


def configure_runtime_paths(app_root: Path):
    """Expose bundled ML DLL folders before importing PyQt/Torch-dependent modules."""
    candidate_dirs = [
        app_root,
        app_root / "torch" / "lib",
        app_root / "_internal",
        app_root / "_internal" / "torch" / "lib",
    ]
    for directory in candidate_dirs:
        if not directory.exists():
            continue
        path = str(directory)
        os.environ["PATH"] = path + os.pathsep + os.environ.get("PATH", "")
        if hasattr(os, "add_dll_directory"):
            try:
                os.add_dll_directory(path)
            except OSError:
                pass


# Add project root to path. In PyInstaller one-folder builds, keep relative
# paths such as models/ and database/ anchored beside the executable.
if getattr(sys, "frozen", False):
    project_root = Path(sys.executable).resolve().parent
else:
    project_root = Path(__file__).resolve().parent

configure_runtime_paths(project_root)
os.chdir(project_root)
sys.path.insert(0, str(project_root))

from gui.main_window import PersianPlateDetectorGUI
from PyQt6.QtWidgets import QApplication
from PyQt6.QtCore import Qt, QTimer, QLocale


def main():
    """Main application entry point."""
    app = QApplication(sys.argv)
    QLocale.setDefault(QLocale(QLocale.Language.Persian, QLocale.Country.Iran))
    app.setLayoutDirection(Qt.LayoutDirection.RightToLeft)

    # Create and show main window
    window = PersianPlateDetectorGUI()
    window.setWindowState(Qt.WindowState.WindowNoState)
    window.showNormal()
    window.force_normal_startup_window()
    QTimer.singleShot(0, window.enforce_native_window_chrome)
    QTimer.singleShot(250, window.force_normal_startup_window)
    QTimer.singleShot(900, window.force_normal_startup_window)

    sys.exit(app.exec())


if __name__ == "__main__":
    main()
