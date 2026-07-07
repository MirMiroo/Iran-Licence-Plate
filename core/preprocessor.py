import cv2
import numpy as np
from typing import List, Tuple, Optional
import logging

logger = logging.getLogger(__name__)


class ImagePreprocessor:
    """Image preprocessing utilities using OpenCV."""

    @staticmethod
    def resize_image(image: np.ndarray, max_width: int = 1280, max_height: int = 720) -> np.ndarray:
        """Resize image to fit within max dimensions while maintaining aspect ratio."""
        height, width = image.shape[:2]

        if width > max_width or height > max_height:
            scale = min(max_width / width, max_height / height)
            new_width = int(width * scale)
            new_height = int(height * scale)
            image = cv2.resize(image, (new_width, new_height), interpolation=cv2.INTER_AREA)

        return image

    @staticmethod
    def enhance_contrast(image: np.ndarray, alpha: float = 1.2, beta: float = 30) -> np.ndarray:
        """Enhance image contrast using formula: new_image = alpha * image + beta."""
        enhanced = cv2.convertScaleAbs(image, alpha=alpha, beta=beta)
        return enhanced

    @staticmethod
    def adjust_brightness_contrast(image: np.ndarray, alpha: float = 1.0, beta: float = 0.0) -> np.ndarray:
        """Adjust brightness and contrast without losing detail to absolute-value conversion."""
        adjusted = image.astype(np.float32) * alpha + beta
        return np.clip(adjusted, 0, 255).astype(np.uint8)

    @staticmethod
    def apply_clahe(image: np.ndarray, clip_limit: float = 2.0,
                   tile_grid_size: Tuple[int, int] = (8, 8)) -> np.ndarray:
        """Apply Contrast Limited Adaptive Histogram Equalization."""
        if len(image.shape) == 3:
            image_lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
            l, a, b = cv2.split(image_lab)

            clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
            l = clahe.apply(l)

            image = cv2.merge((l, a, b))
            image = cv2.cvtColor(image, cv2.COLOR_LAB2BGR)
        else:
            clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
            image = clahe.apply(image)

        return image

    @staticmethod
    def sharpen_image(image: np.ndarray) -> np.ndarray:
        """Apply a light sharpening kernel for previewing plate character edges."""
        kernel = np.array([
            [0, -1, 0],
            [-1, 5, -1],
            [0, -1, 0],
        ], dtype=np.float32)
        return cv2.filter2D(image, -1, kernel)

    @staticmethod
    def upscale_image(image: np.ndarray, scale: int = 3) -> np.ndarray:
        """Upscale small plate crops for easier manual inspection."""
        height, width = image.shape[:2]
        new_size = (max(1, width * scale), max(1, height * scale))
        return cv2.resize(image, new_size, interpolation=cv2.INTER_CUBIC)

    @classmethod
    def create_plate_preview_variants(cls, image: np.ndarray) -> List[Tuple[str, np.ndarray]]:
        """Create multiple plate crop views for manual verification in the preview dialog."""
        if image is None or image.size == 0:
            return []

        upscaled = cls.upscale_image(image, scale=3)
        gray = cls.convert_to_grayscale(image)
        clahe_color = cls.apply_clahe(image, clip_limit=2.0)
        clahe_gray = cls.apply_clahe(gray, clip_limit=2.0)
        darker = cls.adjust_brightness_contrast(image, alpha=0.85, beta=-35)
        contrast = cls.adjust_brightness_contrast(image, alpha=1.25, beta=-20)
        sharpened = cls.sharpen_image(clahe_color)
        threshold = cv2.adaptiveThreshold(
            gray,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            31,
            5,
        )

        return [
            ("آپ‌اسکیل شده", upscaled),
            ("تیره‌تر", darker),
            ("کنتراست بیشتر", contrast),
            ("خاکستری", cv2.cvtColor(clahe_gray, cv2.COLOR_GRAY2BGR)),
            ("شارپ", sharpened),
            ("Threshold تطبیقی", cv2.cvtColor(threshold, cv2.COLOR_GRAY2BGR)),
        ]

    @staticmethod
    def rotate_image(image: np.ndarray, angle: float) -> np.ndarray:
        """Rotate image by specified angle."""
        height, width = image.shape[:2]
        center = (width // 2, height // 2)

        rotation_matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
        rotated_image = cv2.warpAffine(image, rotation_matrix, (width, height))

        return rotated_image

    @staticmethod
    def crop_region(image: np.ndarray, box: Tuple[int, int, int, int]) -> np.ndarray:
        """Crop image region specified by bounding box (x1, y1, x2, y2)."""
        x1, y1, x2, y2 = box
        cropped = image[y1:y2, x1:x2]
        return cropped

    @staticmethod
    def draw_bbox(image: np.ndarray, box: Tuple[int, int, int, int],
                 text: str = "", confidence: float = 0.0,
                 color: Tuple[int, int, int] = (0, 255, 0),
                 thickness: int = 2, font_scale: float = 0.6) -> np.ndarray:
        """Draw bounding box with text on image."""
        image = image.copy()
        x1, y1, x2, y2 = [int(v) for v in box]

        cv2.rectangle(image, (x1, y1), (x2, y2), color, thickness)

        if text:
            label = f"{text} ({confidence:.2f})" if confidence > 0 else text
            font = cv2.FONT_HERSHEY_SIMPLEX
            font_color = (255, 255, 255)
            bg_color = color

            text_size = cv2.getTextSize(label, font, font_scale, thickness)[0]
            text_x = x1
            text_y = max(y1 - 5, 20)

            cv2.rectangle(image, (text_x, text_y - text_size[1] - 4),
                         (text_x + text_size[0] + 4, text_y + 4), bg_color, -1)
            cv2.putText(image, label, (text_x + 2, text_y - 2),
                       font, font_scale, font_color, thickness)

        return image

    @staticmethod
    def normalize_image(image: np.ndarray) -> np.ndarray:
        """Normalize image pixel values to 0-1 range."""
        return image.astype(np.float32) / 255.0

    @staticmethod
    def denormalize_image(image: np.ndarray) -> np.ndarray:
        """Denormalize image from 0-1 range to 0-255."""
        return (image * 255).astype(np.uint8)

    @staticmethod
    def save_image(image: np.ndarray, path: str) -> bool:
        """Save image to file path."""
        try:
            file_ext = "." + path.rsplit(".", 1)[-1] if "." in path else ".jpg"
            success, encoded = cv2.imencode(file_ext, image)
            if success:
                encoded.tofile(path)
                return True
            return bool(cv2.imwrite(path, image))
        except Exception as e:
            logger.error(f"Error saving image: {e}")
            return False

    @staticmethod
    def load_image(path: str) -> Optional[np.ndarray]:
        """Load image from file path."""
        try:
            image_data = np.fromfile(path, dtype=np.uint8)
            if image_data.size:
                image = cv2.imdecode(image_data, cv2.IMREAD_COLOR)
                if image is not None:
                    return image
            return cv2.imread(path)
        except Exception as e:
            logger.error(f"Error loading image: {e}")
            return None

    @staticmethod
    def convert_to_grayscale(image: np.ndarray) -> np.ndarray:
        """Convert BGR image to grayscale."""
        if len(image.shape) == 3 and image.shape[2] == 3:
            return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        return image
