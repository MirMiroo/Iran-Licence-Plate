import os
import re
import sys
import types
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import logging

logger = logging.getLogger(__name__)

import cv2
import easyocr
import numpy as np
import torch

from core.ml_runtime import configure_ml_runtime_environment, quiet_third_party_output

configure_ml_runtime_environment()
with quiet_third_party_output():
    from ultralytics import YOLO


class PersianOCREngine:
    """
    OCR engine with two-stage strategy:
    1) Preferred: YOLO character detector (fast and stable for Persian plates)
    2) Fallback: EasyOCR (when char model is missing)
    """

    def __init__(
        self,
        languages: List[str] = None,
        gpu: bool = True,
        use_char_yolo: bool = True,
        char_model_path: str = "models/CharsYoloV8.pt",
        char_conf_threshold: float = 0.5,
    ):
        if languages is None:
            languages = ["fa", "en"]

        self.languages = languages
        self.gpu = gpu
        self.reader = None
        self.use_char_yolo = use_char_yolo
        self.char_model_path = char_model_path
        self.char_conf_threshold = char_conf_threshold
        self.char_model = None
        self.char_model_type = ""

        self._digit_map = str.maketrans(
            "\u06f0\u06f1\u06f2\u06f3\u06f4\u06f5\u06f6\u06f7\u06f8\u06f9"
            "\u0660\u0661\u0662\u0663\u0664\u0665\u0666\u0667\u0668\u0669",
            "01234567890123456789",
        )
        self._char_map = str.maketrans({
            "\u064a": "\u06cc",  # ي -> ی
            "\u0643": "\u06a9",  # ك -> ک
        })

        self._yolo_char_map: Dict[str, str] = {
            "0": "0", "1": "1", "2": "2", "3": "3", "4": "4",
            "5": "5", "6": "6", "7": "7", "8": "8", "9": "9",
            "ZERO": "0", "ONE": "1", "TWO": "2", "THREE": "3", "FOUR": "4",
            "FIVE": "5", "SIX": "6", "SEVEN": "7", "EIGHT": "8", "NINE": "9",
            "A": "آ", "B": "ب", "D": "د", "GH": "ق", "H": "ه", "J": "ج",
            "L": "ل", "M": "م", "N": "ن", "P": "پ", "PUV": "ع", "PWD": "ژ",
            "SAD": "ص", "SIN": "س", "T": "ط", "TAXI": "ت", "V": "و", "Y": "ی",
            "الف": "ا", "ا": "ا", "ت": "ت", "ث": "ث", "ز": "ز", "ش": "ش",
            "ه\\u200d": "ه", "ه‍": "ه", "ژ (معلولین و جانبازان)": "ژ",
        }

        if self.use_char_yolo:
            self._load_char_model()
        if self.char_model is None:
            self._load_easyocr_reader()

    def _load_char_model(self):
        candidate_paths = [
            Path(self.char_model_path),
            Path("models/CharsYoloV8.pt"),
            Path("models/CharsYolo.pt"),
            Path("model/CharsYolo.pt"),
        ]
        model_path = next((p for p in candidate_paths if p.exists()), None)
        if model_path is None:
            return

        # Legacy weight from old YOLOv5 pipeline should use torch.hub path first.
        is_legacy_chars = model_path.name.lower() == "charsyolo.pt"

        if not is_legacy_chars:
            try:
                self.char_model = YOLO(str(model_path))
                self.char_model_type = "ultralytics"
                self.char_model_path = str(model_path)
                logger.info(f"Character model {model_path} loaded successfully")
                return
            except Exception as e:
                logger.exception(f"Error loading ultralytics char model: {e}")
                self.char_model = None

        # Fallback for legacy YOLOv5 custom weights.
        try:
            self._clear_conflicting_models_modules()
            yolo5_repo = self._find_yolov5_repo()
            if yolo5_repo is not None:
                self._bind_yolov5_models_package(yolo5_repo)
                if str(yolo5_repo) not in sys.path:
                    sys.path.insert(0, str(yolo5_repo))
                with quiet_third_party_output(allow_autoinstall=True):
                    self.char_model = torch.hub.load(
                        str(yolo5_repo),
                        "custom",
                        str(model_path),
                        source="local",
                        force_reload=False,
                    )
                self.char_model_type = "yolov5"
                self.char_model_path = str(model_path)
                logger.info(f"Character YOLOv5 model {model_path} loaded successfully")
                return

            if not self._allow_yolov5_download():
                logger.warning("YOLOv5 character repo not found; using EasyOCR fallback.")
                return

            logger.info("YOLOv5 character repo not found; downloading with torch.hub...")
            with quiet_third_party_output(allow_autoinstall=True):
                self.char_model = torch.hub.load(
                    "ultralytics/yolov5",
                    "custom",
                    path=str(model_path),
                    trust_repo=True,
                    force_reload=False,
                )
            hub_repo = Path(torch.hub.get_dir()) / "ultralytics_yolov5_master"
            self._bind_yolov5_models_package(hub_repo)
            self.char_model_type = "yolov5"
            self.char_model_path = str(model_path)
            logger.info(f"Character YOLOv5 model {model_path} loaded successfully (torch.hub)")
        except Exception as e:
            logger.exception(f"Error loading character model: {e}")
            self.char_model = None
            self.char_model_type = ""

    @staticmethod
    def _allow_yolov5_download() -> bool:
        disabled = os.environ.get("IRAN_PLATE_DISABLE_YOLOV5_DOWNLOAD", "")
        if disabled.strip().lower() in {"1", "true", "yes", "on"}:
            return False

        value = os.environ.get("IRAN_PLATE_ALLOW_YOLOV5_DOWNLOAD")
        if value is None:
            return True
        return value.strip().lower() in {"1", "true", "yes", "on"}

    @staticmethod
    def _find_yolov5_repo() -> Optional[Path]:
        candidates = [
            Path("yolov5"),
            Path("model/yolov5"),
        ]
        try:
            hub_dir = Path(torch.hub.get_dir())
            candidates.append(hub_dir / "ultralytics_yolov5_master")
            candidates.extend(sorted(hub_dir.glob("ultralytics_yolov5*"), reverse=True))
        except Exception:
            pass

        seen = set()
        for candidate in candidates:
            try:
                repo = candidate.resolve()
            except Exception:
                repo = candidate
            key = str(repo).lower()
            if key in seen:
                continue
            seen.add(key)
            if (repo / "hubconf.py").exists() and (repo / "models").exists():
                return repo
        return None

    @staticmethod
    def _clear_conflicting_models_modules():
        """Remove previously imported local 'models*' modules that shadow YOLOv5 package."""
        to_remove = [k for k in sys.modules.keys() if k == "models" or k.startswith("models.")]
        for key in to_remove:
            sys.modules.pop(key, None)

    @staticmethod
    def _bind_yolov5_models_package(repo_root: Path):
        """
        Ensure imports like 'models.common' resolve to YOLOv5 repo modules,
        not this project's local 'models' directory.
        """
        models_dir = repo_root / "models"
        if not models_dir.exists():
            return
        pkg = types.ModuleType("models")
        pkg.__path__ = [str(models_dir)]
        sys.modules["models"] = pkg

    def _load_easyocr_reader(self):
        try:
            self.reader = easyocr.Reader(self.languages, gpu=self.gpu)
            logger.info("OCR reader loaded successfully")
        except Exception as e:
            logger.exception(f"Error loading OCR reader: {e}")
            if self.gpu:
                self.reader = easyocr.Reader(self.languages, gpu=False)
                self.gpu = False

    def extract_text(self, image: np.ndarray, confidence_threshold: float = 0.3) -> Tuple[str, float]:
        if image is None or image.size == 0:
            return "", 0.0

        if self.char_model is not None:
            text, conf = self._extract_with_char_model(image)
            if text:
                return text, conf

        if self.reader is None:
            return "", 0.0
        return self._extract_with_easyocr(image, confidence_threshold)

    def _extract_with_char_model(self, image: np.ndarray) -> Tuple[str, float]:
        if self.char_model_type == "yolov5":
            return self._extract_with_char_yolov5(image)
        return self._extract_with_char_ultralytics(image)

    def _extract_with_char_ultralytics(self, image: np.ndarray) -> Tuple[str, float]:
        try:
            results = self.char_model(image, conf=self.char_conf_threshold, verbose=False)
            if not results:
                return "", 0.0

            detections = []
            for result in results:
                if result.boxes is None:
                    continue
                names = result.names if isinstance(result.names, dict) else {}
                for box in result.boxes:
                    conf = float(box.conf[0].cpu().numpy())
                    if conf < self.char_conf_threshold:
                        continue
                    cls_id = int(box.cls[0].cpu().numpy())
                    x1, _, x2, _ = box.xyxy[0].cpu().numpy()
                    x_center = float((x1 + x2) / 2.0)
                    raw_name = str(names.get(cls_id, cls_id)).strip()
                    token = self._map_yolo_char(raw_name)
                    if not token:
                        continue
                    detections.append((x_center, token, conf))

            if not detections:
                return "", 0.0

            detections.sort(key=lambda x: x[0])  # left -> right on plate image
            text = "".join(token for _, token, _ in detections)
            avg_conf = sum(c for _, _, c in detections) / len(detections)

            text = self._normalize_plate_text(text)
            if not text:
                return "", 0.0

            # Keep plate-like substring and stable visual ordering.
            text = self._extract_best_plate_substring(text)
            if not text:
                return "", 0.0
            text = self._format_plate_for_display(text)
            if not self._is_valid_iran_plate(text):
                return "", 0.0
            return text, avg_conf
        except Exception as e:
            logger.exception(f"Character YOLO OCR error: {e}")
            return "", 0.0

    def _extract_with_char_yolov5(self, image: np.ndarray) -> Tuple[str, float]:
        """Inference path for legacy YOLOv5 char model loaded via torch.hub."""
        try:
            results = self.char_model(image)
            detections = []

            # YOLOv5 custom model output
            pred = getattr(results, "pred", None)
            if pred is None or len(pred) == 0:
                return "", 0.0

            dets = pred[0]
            names = getattr(self.char_model, "names", {})
            for det in dets:
                conf = float(det[4].item())
                if conf < self.char_conf_threshold:
                    continue
                cls_id = int(det[5].item())
                x1 = float(det[0].item())
                x2 = float(det[2].item())
                x_center = (x1 + x2) / 2.0
                raw_name = str(names.get(cls_id, cls_id)).strip()
                token = self._map_yolo_char(raw_name)
                if not token:
                    continue
                detections.append((x_center, token, conf))

            if not detections:
                return "", 0.0

            detections.sort(key=lambda x: x[0])
            text = "".join(token for _, token, _ in detections)
            avg_conf = sum(c for _, _, c in detections) / len(detections)

            text = self._normalize_plate_text(text)
            text = self._extract_best_plate_substring(text)
            if not text:
                return "", 0.0
            text = self._format_plate_for_display(text)
            if not self._is_valid_iran_plate(text):
                return "", 0.0
            return text, avg_conf
        except Exception as e:
            logger.exception(f"Character YOLOv5 OCR error: {e}")
            return "", 0.0

    def _extract_with_easyocr(self, image: np.ndarray, confidence_threshold: float) -> Tuple[str, float]:
        try:
            results = self.reader.readtext(image, detail=1, paragraph=False, decoder="beamsearch")
            if not results:
                return "", 0.0

            segments: List[Tuple[float, str]] = []
            confidences: List[float] = []
            for bbox, text, confidence in results:
                if confidence < confidence_threshold:
                    continue
                x_center = sum(point[0] for point in bbox) / len(bbox)
                segments.append((x_center, text))
                confidences.append(float(confidence))

            if not segments:
                return "", 0.0

            segments.sort(key=lambda x: x[0])
            text = self._normalize_plate_text("".join(item[1] for item in segments))
            text = self._extract_best_plate_substring(text)
            if not text:
                return "", 0.0
            text = self._format_plate_for_display(text)
            if not self._is_valid_iran_plate(text):
                return "", 0.0
            return text, (sum(confidences) / len(confidences))
        except Exception as e:
            logger.exception(f"EasyOCR error: {e}")
            return "", 0.0

    def _map_yolo_char(self, raw_name: str) -> str:
        key = raw_name.upper()
        if key in self._yolo_char_map:
            return self._yolo_char_map[key]
        if raw_name in self._yolo_char_map:
            return self._yolo_char_map[raw_name]
        # Sometimes class names are already Persian digits/chars
        normalized = self._normalize_plate_text(raw_name)
        return normalized if normalized else ""

    def _normalize_plate_text(self, text: str) -> str:
        text = text.translate(self._digit_map).translate(self._char_map).upper()
        text = re.sub(r"[^0-9A-Z\u0622-\u06cc]", "", text)
        text = re.sub(r"(.{3,8})\1{1,}", r"\1", text)
        return text

    @staticmethod
    def _extract_best_plate_substring(text: str) -> str:
        if not text:
            return ""
        patterns = [
            r"\d{2}[A-Z\u0622-\u06cc]\d{5}",
            r"\d{2}[\u0622-\u06cc]{1,2}\d{5}",
        ]
        for pattern in patterns:
            matches = re.findall(pattern, text)
            if matches:
                return matches[0]
        return ""

    @staticmethod
    def _format_plate_for_display(text: str) -> str:
        return text

    @staticmethod
    def _is_valid_iran_plate(text: str) -> bool:
        """
        Valid pattern: 2 digits + 1 letter + 3 digits + 2 digits (total 8 chars).
        Accept both Persian and Latin letter tokens from OCR maps.
        """
        if not text or len(text) != 8:
            return False
        if re.search(r"(.)\1{3,}", text):
            return False
        return bool(re.fullmatch(r"\d{2}[A-Z\u0622-\u06cc]\d{3}\d{2}", text))

    def extract_text_batch(self, images: List[np.ndarray], confidence_threshold: float = 0.3) -> List[Tuple[str, float]]:
        return [self.extract_text(image, confidence_threshold) for image in images]

    def set_languages(self, languages: List[str]):
        self.languages = languages

    def get_reader_info(self) -> dict:
        return {
            "languages": self.languages,
            "gpu_enabled": self.gpu,
            "model_name": "YOLO-Chars" if self.char_model is not None else "EasyOCR",
            "char_model_type": self.char_model_type,
            "char_model_path": self.char_model_path if self.char_model is not None else "",
        }
