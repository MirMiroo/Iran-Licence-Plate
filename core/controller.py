import cv2
import numpy as np
from datetime import datetime, timedelta
from pathlib import Path
from typing import List, Tuple

from core.detection_engine import PlateDetectionEngine
from core.ocr_engine import PersianOCREngine
from core.preprocessor import ImagePreprocessor
from database.plate_db import PlateDatabase


class DetectionController:
    """Controller managing the complete detection pipeline."""

    def __init__(
        self,
        db_path: str = "database/plates.db",
        model_name: str = "models/plate_best.pt",
        confidence_threshold: float = 0.5,
    ):
        self.db = PlateDatabase(db_path)
        self.detection_engine = PlateDetectionEngine(
            model_name,
            confidence_threshold,
        )
        self.ocr_engine = PersianOCREngine()
        self.preprocessor = ImagePreprocessor()
        self.cooldown_seconds = 30
        self._recent_seen = {}
        self._unknown_plate = "\u0646\u0627\u0645\u0634\u062e\u0635"  # نامشخص

        # Live tracking + voting state (for stable OCR across frames)
        self._tracks = []
        self._next_track_id = 1
        self.track_max_age_seconds = 2.0
        self.track_iou_threshold = 0.2
        self.track_confirm_votes = 1

    def process_frame(self, frame: np.ndarray) -> List[dict]:
        return self._process_image(
            frame,
            save_images=True,
            check_duplicates=True,
            include_unknown=False,
        )

    def process_batch(self, image_paths: List[str]) -> List[dict]:
        all_results = []
        for file_path in image_paths:
            ext = Path(file_path).suffix.lower()
            if ext in ['.mp4', '.avi', '.mkv', '.mov']:
                cap = cv2.VideoCapture(file_path)
                frame_count = 0
                while cap.isOpened():
                    ret, frame = cap.read()
                    if not ret:
                        break
                    frame_count += 1
                    
                    # Process 1 frame every 10 frames to avoid huge duplicate detections
                    if frame_count % 10 != 0:
                        continue
                        
                    detections = self._process_image(
                        frame,
                        save_images=False,
                        check_duplicates=False,
                        include_unknown=True,
                    )
                    for item in detections:
                        item["full_image_path"] = f"{file_path}_frame{frame_count}"
                    all_results.extend(detections)
                cap.release()
            else:
                image = self.preprocessor.load_image(file_path)
                if image is None:
                    continue

                detections = self._process_image(
                    image,
                    save_images=False,
                    check_duplicates=False,
                    include_unknown=True,
                )
                for item in detections:
                    item["full_image_path"] = file_path
                all_results.extend(detections)
        return all_results

    def _process_image(
        self,
        frame: np.ndarray,
        save_images: bool,
        check_duplicates: bool,
        include_unknown: bool,
    ) -> List[dict]:
        detections_output = []
        plate_detections = self.detection_engine.detect_plates(frame)

        height, width = frame.shape[:2]
        for bbox, detection_conf in plate_detections:
            x1 = max(0, min(int(bbox[0]), width))
            y1 = max(0, min(int(bbox[1]), height))
            x2 = max(0, min(int(bbox[2]), width))
            y2 = max(0, min(int(bbox[3]), height))
            
            if x2 <= x1 or y2 <= y1:
                continue
                
            plate_image = self.preprocessor.crop_region(frame, (x1, y1, x2, y2))
            plate_text, ocr_conf = self.ocr_engine.extract_text(plate_image)

            if not plate_text and not include_unknown:
                continue
            if not plate_text:
                plate_text = self._unknown_plate

            is_duplicate = False
            plate_id = None
            now = datetime.now()

            if check_duplicates and plate_text != self._unknown_plate:
                stabilized_text = self._stabilize_live_plate((x1, y1, x2, y2), plate_text, now)
                if not stabilized_text:
                    continue
                plate_text = stabilized_text

                if plate_text in self._recent_seen:
                    last_seen, _ = self._recent_seen[plate_text]
                    if (now - last_seen).total_seconds() < self.cooldown_seconds:
                        is_duplicate = True

                if not is_duplicate:
                    recent_plate = self.db.get_recent_plate(plate_text, self.cooldown_seconds)
                    if recent_plate:
                        is_duplicate = True

                # Suppress repeated detections while same plate remains visible.
                if is_duplicate:
                    continue

            full_image_path = None
            plate_image_path = None
            plate_variant_paths = []
            if save_images:
                full_image_path = self._save_capture_image(frame, is_full=True)
                plate_image_path = self._save_capture_image(
                    plate_image, is_full=False, plate_text=plate_text
                )
                plate_variant_paths = self._save_plate_preview_variants(plate_image, plate_text)
            else:
                plate_image_path = self._save_capture_image(
                    plate_image, is_full=False, plate_text=plate_text
                )
                plate_variant_paths = self._save_plate_preview_variants(plate_image, plate_text)

            if check_duplicates and plate_text != self._unknown_plate:
                plate_id = self.db.insert_plate(
                    plate_number=plate_text,
                    full_image_path=full_image_path,
                    cropped_image_path=plate_image_path,
                    confidence=float(detection_conf),
                    is_duplicate=False,
                    duplicate_of_id=None,
                )
                self._recent_seen[plate_text] = (now, plate_id)

            detections_output.append(
                {
                    "plate_text": plate_text,
                    "bbox": bbox,
                    "confidence": float(detection_conf),
                    "plate_id": plate_id,
                    "is_duplicate": is_duplicate,
                    "ocr_confidence": ocr_conf,
                    "full_image_path": full_image_path,
                    "cropped_image_path": plate_image_path,
                    "plate_variant_paths": plate_variant_paths,
                }
            )

        return detections_output

    def _stabilize_live_plate(self, bbox: Tuple[int, int, int, int], plate_text: str, now: datetime) -> str:
        self._prune_old_tracks(now)
        track = self._find_matching_track(bbox, now)
        if track is None:
            if self.track_confirm_votes <= 1:
                return plate_text

            self._tracks.append(
                {
                    "id": self._next_track_id,
                    "bbox": bbox,
                    "last_seen": now,
                    "votes": {plate_text: 1},
                    "emitted_texts": set(),
                }
            )
            self._next_track_id += 1
            return ""

        track["bbox"] = bbox
        track["last_seen"] = now
        track["votes"][plate_text] = track["votes"].get(plate_text, 0) + 1
        best_text, best_votes = max(track["votes"].items(), key=lambda kv: kv[1])

        if best_votes < self.track_confirm_votes:
            return ""
        if best_text in track["emitted_texts"]:
            return ""

        track["emitted_texts"].add(best_text)
        return best_text

    def _prune_old_tracks(self, now: datetime):
        max_age = timedelta(seconds=self.track_max_age_seconds)
        self._tracks = [t for t in self._tracks if now - t["last_seen"] <= max_age]

    def _find_matching_track(self, bbox: Tuple[int, int, int, int], now: datetime):
        best_track = None
        best_iou = 0.0
        for track in self._tracks:
            if (now - track["last_seen"]).total_seconds() > self.track_max_age_seconds:
                continue
            iou = self._bbox_iou(bbox, track["bbox"])
            if iou >= self.track_iou_threshold and iou > best_iou:
                best_iou = iou
                best_track = track
        return best_track

    @staticmethod
    def _bbox_iou(a: Tuple[int, int, int, int], b: Tuple[int, int, int, int]) -> float:
        ax1, ay1, ax2, ay2 = a
        bx1, by1, bx2, by2 = b
        inter_x1 = max(ax1, bx1)
        inter_y1 = max(ay1, by1)
        inter_x2 = min(ax2, bx2)
        inter_y2 = min(ay2, by2)
        inter_w = max(0, inter_x2 - inter_x1)
        inter_h = max(0, inter_y2 - inter_y1)
        inter_area = inter_w * inter_h
        if inter_area <= 0:
            return 0.0
        area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
        area_b = max(0, bx2 - bx1) * max(0, by2 - by1)
        union = area_a + area_b - inter_area
        return inter_area / union if union > 0 else 0.0

    def _save_capture_image(self, image: np.ndarray, is_full: bool = True, plate_text: str = "") -> str:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        captures_dir = Path("captures")
        captures_dir.mkdir(exist_ok=True)

        if is_full:
            filename = f"full_{timestamp}.jpg"
        else:
            filename = f"plate_{plate_text.replace('/', '_')}_{timestamp}.jpg"

        filepath = captures_dir / filename
        self.preprocessor.save_image(image, str(filepath))
        return str(filepath)

    def _save_plate_preview_variants(self, plate_image: np.ndarray, plate_text: str = "") -> List[dict]:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        variants_dir = Path("captures") / "plate_variants"
        variants_dir.mkdir(parents=True, exist_ok=True)

        safe_plate_text = (plate_text or self._unknown_plate).replace("/", "_")
        saved_variants = []
        variants = self.preprocessor.create_plate_preview_variants(plate_image)
        for index, (label, variant_image) in enumerate(variants, start=1):
            filename = f"plate_{safe_plate_text}_{timestamp}_v{index}.jpg"
            filepath = variants_dir / filename
            if self.preprocessor.save_image(variant_image, str(filepath)):
                saved_variants.append({"label": label, "path": str(filepath)})
        return saved_variants

    def get_all_detections(self) -> List[dict]:
        plates = self.db.get_all_plates()
        return self._format_db_results(plates)

    def search_plate(self, plate_number: str) -> List[dict]:
        plates = self.db.search_plate(plate_number)
        return self._format_db_results(plates)

    def get_detections_by_date(self, start_date: str, end_date: str) -> List[dict]:
        plates = self.db.get_plates_by_date(start_date, end_date)
        return self._format_db_results(plates)

    def _format_db_results(self, db_results: List) -> List[dict]:
        formatted = []
        for row in db_results:
            formatted.append(
                {
                    "id": row[0],
                    "plate_text": row[1],
                    "detected_at": row[2],
                    "full_image_path": row[3],
                    "cropped_image_path": row[4],
                    "plate_variant_paths": [],
                    "confidence": row[5],
                    "is_duplicate": row[6],
                }
            )
        return formatted

    def set_cooldown(self, seconds: int):
        self.cooldown_seconds = seconds

    def set_track_confirm_votes(self, votes: int):
        self.track_confirm_votes = max(1, int(votes))

    def set_track_max_age(self, seconds: float):
        self.track_max_age_seconds = max(0.2, float(seconds))

    def set_track_iou_threshold(self, threshold: float):
        self.track_iou_threshold = min(0.95, max(0.05, float(threshold)))

    def set_confidence_threshold(self, threshold: float):
        self.detection_engine.set_confidence_threshold(threshold)

    def get_detection_stats(self) -> dict:
        return {
            "model_info": self.detection_engine.get_model_info(),
            "hybrid_stats": self.detection_engine.get_hybrid_stats(),
        }

    def delete_detection(self, plate_id: int):
        self.db.delete_plate(plate_id)

    def close(self):
        self.db.close()
