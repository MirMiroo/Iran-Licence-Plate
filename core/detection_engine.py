import cv2
import numpy as np
import time
from pathlib import Path
from typing import List, Tuple, Dict
import logging

logger = logging.getLogger(__name__)

from core.ml_runtime import configure_ml_runtime_environment, quiet_third_party_output

configure_ml_runtime_environment()
with quiet_third_party_output():
    from ultralytics import YOLO


class HybridPlateDetector:
    """Hybrid plate detector using fast OpenCV candidates with YOLO fallback."""

    def __init__(self, yolo_engine=None):
        self.yolo_engine = yolo_engine
        self.yolo_fallback_interval_seconds = 1.0
        self._last_yolo_fallback_ts = 0.0
        self.max_processing_width = 960
        self.plate_config = {
            "min_aspect_ratio": 2.0,
            "max_aspect_ratio": 6.0,
            "min_width": 20,
            "min_height": 8,
            "min_area": 150,
            "color_ranges": [
                {"lower": (0, 0, 150), "upper": (180, 60, 255)},     # White/Silver
                {"lower": (15, 80, 150), "upper": (35, 255, 255)},   # Yellow (Taxis)
                {"lower": (35, 50, 50), "upper": (85, 255, 255)},    # Green (Police)
                {"lower": (0, 100, 100), "upper": (10, 255, 255)},   # Red (Gov/Test) part 1
                {"lower": (160, 100, 100), "upper": (180, 255, 255)},# Red (Gov/Test) part 2
            ]
        }

    def _prepare_processing_image(self, image: np.ndarray) -> Tuple[np.ndarray, float, float]:
        height, width = image.shape[:2]
        if width <= self.max_processing_width:
            return image, 1.0, 1.0

        scale = self.max_processing_width / float(width)
        new_width = self.max_processing_width
        new_height = max(1, int(height * scale))
        resized = cv2.resize(image, (new_width, new_height), interpolation=cv2.INTER_AREA)
        return resized, width / float(new_width), height / float(new_height)

    @staticmethod
    def _scale_bbox(
        bbox: Tuple[float, float, float, float],
        scale_x: float,
        scale_y: float,
    ) -> Tuple[float, float, float, float]:
        x1, y1, x2, y2 = bbox
        return x1 * scale_x, y1 * scale_y, x2 * scale_x, y2 * scale_y

    @staticmethod
    def _adjust_area_confidence(confidence: float, max_confidence: float, scale_x: float, scale_y: float) -> float:
        if max_confidence <= 0:
            return confidence
        area_scale = scale_x * scale_y
        return min((confidence / max_confidence) * area_scale, 1.0) * max_confidence

    def detect_plates_color_based(self, image: np.ndarray) -> List[Tuple[float, float, float, float, float]]:
        try:
            hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
            combined_mask = np.zeros(hsv.shape[:2], dtype=np.uint8)
            
            for color_range in self.plate_config.get("color_ranges", []):
                lower = np.array(color_range["lower"])
                upper = np.array(color_range["upper"])
                mask = cv2.inRange(hsv, lower, upper)
                combined_mask = cv2.bitwise_or(combined_mask, mask)

            kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
            mask = cv2.morphologyEx(combined_mask, cv2.MORPH_CLOSE, kernel)
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

            contours, _ = cv2.findContours(mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
            detections = []
            for contour in contours:
                x, y, w, h = cv2.boundingRect(contour)
                area = w * h
                aspect_ratio = w / h if h > 0 else 0

                if (
                    self.plate_config["min_aspect_ratio"] < aspect_ratio < self.plate_config["max_aspect_ratio"]
                    and w > self.plate_config["min_width"]
                    and h > self.plate_config["min_height"]
                    and area > self.plate_config["min_area"]
                ):
                    confidence = min(area / 30000, 1.0) * 0.6
                    detections.append((float(x), float(y), float(x + w), float(y + h), confidence))

            return detections
        except Exception as e:
            logger.exception(f"Error in color-based detection: {e}")
            return []

    def detect_plates_contour_based(self, image: np.ndarray) -> List[Tuple[float, float, float, float, float]]:
        try:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            blurred = cv2.GaussianBlur(gray, (5, 5), 0)
            
            # Use adaptive thresholding to find high contrast areas (like plate text)
            binary = cv2.adaptiveThreshold(
                blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 19, 9
            )
            
            # Use a wider horizontal kernel to connect text characters into a single rectangle
            kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 5))
            processed = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)

            contours, _ = cv2.findContours(processed, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
            detections = []
            for contour in contours:
                x, y, w, h = cv2.boundingRect(contour)
                area = w * h
                aspect_ratio = w / h if h > 0 else 0

                if (
                    self.plate_config["min_aspect_ratio"] < aspect_ratio < self.plate_config["max_aspect_ratio"]
                    and area > self.plate_config["min_area"]
                    and w > self.plate_config["min_width"]
                    and h > self.plate_config["min_height"]
                ):
                    confidence = min(area / 30000, 1.0) * 0.5
                    detections.append((float(x), float(y), float(x + w), float(y + h), confidence))

            return detections
        except Exception as e:
            logger.exception(f"Error in contour-based detection: {e}")
            return []

    @staticmethod
    def _nms_boxes(
        boxes: List[Tuple[float, float, float, float, float]],
        iou_threshold: float = 0.3,
    ) -> List[Tuple[float, float, float, float, float]]:
        if not boxes:
            return []

        boxes = sorted(boxes, key=lambda x: x[4], reverse=True)
        keep = []

        while boxes:
            current = boxes.pop(0)
            keep.append(current)
            remaining = []

            for box in boxes:
                x1_inter = max(current[0], box[0])
                y1_inter = max(current[1], box[1])
                x2_inter = min(current[2], box[2])
                y2_inter = min(current[3], box[3])
                inter_area = max(0, x2_inter - x1_inter) * max(0, y2_inter - y1_inter)
                box1_area = (current[2] - current[0]) * (current[3] - current[1])
                box2_area = (box[2] - box[0]) * (box[3] - box[1])
                union_area = box1_area + box2_area - inter_area
                iou = inter_area / union_area if union_area > 0 else 0

                if iou < iou_threshold:
                    remaining.append(box)

            boxes = remaining

        return keep

    def detect_plates_hybrid(
        self,
        image: np.ndarray,
        yolo_threshold: float = 0.5,
    ) -> List[Tuple[Tuple[float, float, float, float], float, str]]:
        fast_results = []
        yolo_results = []
        detections = []
        processing_image, scale_x, scale_y = self._prepare_processing_image(image)

        try:
            for x1, y1, x2, y2, conf in self.detect_plates_color_based(processing_image):
                adjusted_conf = self._adjust_area_confidence(conf, 0.9, scale_x, scale_y)
                detections.append(((x1, y1, x2, y2), adjusted_conf, "color"))
        except Exception as e:
            logger.exception(f"Color detection error: {e}")

        try:
            for x1, y1, x2, y2, conf in self.detect_plates_contour_based(processing_image):
                adjusted_conf = self._adjust_area_confidence(conf, 0.8, scale_x, scale_y)
                detections.append(((x1, y1, x2, y2), adjusted_conf, "contour"))
        except Exception as e:
            logger.exception(f"Contour detection error: {e}")

        if detections:
            fast_boxes = [(d[0][0], d[0][1], d[0][2], d[0][3], d[1]) for d in detections]
            fast_boxes = self._nms_boxes(fast_boxes, iou_threshold=0.3)
            for box in fast_boxes:
                scaled_bbox = self._scale_bbox((box[0], box[1], box[2], box[3]), scale_x, scale_y)
                fast_results.append((scaled_bbox, box[4], "fast"))

        if any(result[1] > 0.65 for result in fast_results):
            # This threshold is now harder to reach, ensuring YOLO runs more frequently
            return fast_results

        if self.yolo_engine is not None:
            now = time.monotonic()
            if now - self._last_yolo_fallback_ts < self.yolo_fallback_interval_seconds:
                return fast_results if fast_results else []

            self._last_yolo_fallback_ts = now
            try:
                for bbox, conf in self.yolo_engine._detect_plates_yolo(processing_image):
                    if conf >= yolo_threshold:
                        scaled_bbox = self._scale_bbox(bbox, scale_x, scale_y)
                        yolo_results.append((scaled_bbox, conf, "yolo"))
            except Exception as e:
                logger.exception(f"YOLO detection error: {e}")

            if yolo_results:
                return yolo_results

        return fast_results if fast_results else []

    def get_detection_stats(self) -> Dict:
        return {
            "has_yolo": self.yolo_engine is not None,
            "plate_config": self.plate_config.copy(),
        }


class PlateDetectionEngine:
    """
    Enhanced license plate detection engine with hybrid approach.
    Combines fast classical methods with YOLO for optimal speed and accuracy.
    """

    def __init__(self, model_name: str = "yolov8n.pt", confidence_threshold: float = 0.5):
        """
        Initialize the detection engine.

        Args:
            model_name: YOLO model name (yolov8n, yolov8s, yolov8m, etc.)
            confidence_threshold: Confidence threshold for detections
        """
        self.model_name = model_name
        self.confidence_threshold = confidence_threshold
        self.model = None

        self.load_model()
        self.hybrid_detector = HybridPlateDetector(yolo_engine=self)

    def load_model(self):
        """Load YOLO model."""
        try:
            with quiet_third_party_output():
                self.model = YOLO(self.model_name)
            logger.info(f"Model {self.model_name} loaded successfully")
        except Exception as e:
            fallback_model = Path("models/plate_best.pt")
            if str(self.model_name).endswith("plateYolo.pt") and fallback_model.exists():
                logger.warning(
                    f"Primary model {self.model_name} failed to load ({e}). "
                    f"Falling back to {fallback_model}."
                )
                self.model_name = str(fallback_model)
                with quiet_third_party_output():
                    self.model = YOLO(self.model_name)
                logger.info(f"Model {self.model_name} loaded successfully")
                return

            logger.exception(f"Error loading model: {e}")
            raise

    def detect_plates(self, image: np.ndarray) -> List[Tuple[Tuple[float, float, float, float], float]]:
        """
        Detect license plates with the fixed hybrid approach.

        Args:
            image: Input image
        Returns:
            List of tuples (bounding_box, confidence)
            where bounding_box is (x1, y1, x2, y2)
        """
        detections = self.hybrid_detector.detect_plates_hybrid(
            image,
            yolo_threshold=self.confidence_threshold,
        )
        return [((d[0][0], d[0][1], d[0][2], d[0][3]), d[1]) for d in detections]

    def _detect_plates_yolo(self, image: np.ndarray) -> List[Tuple[Tuple[float, float, float, float], float]]:
        """
        Pure YOLO detection (original method).

        Args:
            image: Input image

        Returns:
            List of tuples (bounding_box, confidence)
        """
        if self.model is None:
            return []

        try:
            results = self.model(image, conf=self.confidence_threshold, verbose=False)
            detections = []

            for result in results:
                for box in result.boxes:
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                    confidence = box.conf[0].cpu().numpy()

                    if confidence >= self.confidence_threshold:
                        detections.append(((x1, y1, x2, y2), float(confidence)))

            return detections

        except Exception as e:
            logger.exception(f"Error during YOLO detection: {e}")
            return []

    def detect_plates_batch(self, images: List[np.ndarray]) -> List[List[Tuple[Tuple[float, float, float, float], float]]]:
        """
        Detect plates in multiple images.

        Args:
            images: List of images (numpy arrays)

        Returns:
            List of detection lists, one per image
        """
        batch_detections = []
        for image in images:
            detections = self.detect_plates(image)
            batch_detections.append(detections)

        return batch_detections

    def set_confidence_threshold(self, threshold: float):
        """Update confidence threshold."""
        if 0.0 <= threshold <= 1.0:
            self.confidence_threshold = threshold
        else:
            raise ValueError("Confidence threshold must be between 0.0 and 1.0")

    def get_model_info(self) -> dict:
        """Get information about loaded model."""
        if self.model is None:
            return {}

        return {
            "name": self.model_name,
            "task": self.model.task,
            "device": str(self.model.device),
            "detection_mode": "hybrid"
        }

    def get_hybrid_stats(self) -> Dict:
        """Get statistics about hybrid detection."""
        return self.hybrid_detector.get_detection_stats()
