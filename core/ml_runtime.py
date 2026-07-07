import contextlib
import os
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
ULTRALYTICS_CONFIG_DIR = PROJECT_ROOT / "runs" / "ultralytics_config"


def configure_ml_runtime_environment():
    """Keep ML library runtime files inside the project and allow high-accuracy model setup."""
    os.environ.setdefault("YOLOv5_AUTOINSTALL", "True")

    if "YOLO_CONFIG_DIR" in os.environ:
        return

    try:
        ULTRALYTICS_CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    except OSError:
        return

    os.environ["YOLO_CONFIG_DIR"] = str(ULTRALYTICS_CONFIG_DIR)


@contextlib.contextmanager
def quiet_third_party_output(allow_autoinstall: bool = True):
    """Silence noisy startup logs from Torch Hub/YOLO while preserving exceptions."""
    previous_autoinstall = os.environ.get("YOLOv5_AUTOINSTALL")
    os.environ["YOLOv5_AUTOINSTALL"] = "True" if allow_autoinstall else "False"
    stdout_fd = None
    stderr_fd = None

    try:
        with open(os.devnull, "w", encoding="utf-8") as devnull:
            try:
                if sys.stdout is not None:
                    sys.stdout.flush()
                if sys.stderr is not None:
                    sys.stderr.flush()
                stdout_fd = os.dup(1)
                stderr_fd = os.dup(2)
                os.dup2(devnull.fileno(), 1)
                os.dup2(devnull.fileno(), 2)
            except OSError:
                if stdout_fd is not None:
                    os.close(stdout_fd)
                if stderr_fd is not None:
                    os.close(stderr_fd)
                stdout_fd = None
                stderr_fd = None

            try:
                with contextlib.redirect_stdout(devnull), contextlib.redirect_stderr(devnull):
                    yield
            finally:
                if sys.stdout is not None:
                    sys.stdout.flush()
                if sys.stderr is not None:
                    sys.stderr.flush()
                if stdout_fd is not None:
                    os.dup2(stdout_fd, 1)
                    os.close(stdout_fd)
                if stderr_fd is not None:
                    os.dup2(stderr_fd, 2)
                    os.close(stderr_fd)
    finally:
        if previous_autoinstall is None:
            os.environ.pop("YOLOv5_AUTOINSTALL", None)
        else:
            os.environ["YOLOv5_AUTOINSTALL"] = previous_autoinstall
