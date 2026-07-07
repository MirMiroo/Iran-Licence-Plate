import os
import cv2
from pathlib import Path
from core.controller import DetectionController

def evaluate_system(dataset_path: str):
    """
    Evaluate the plate detection system on a folder of images.
    Expected dataset structure:
      dataset_path/
        ├── image1.jpg
        ├── image2.png
        ...
    """
    dataset_dir = Path(dataset_path)
    if not dataset_dir.exists():
        print(f"Dataset path {dataset_path} does not exist.")
        return

    images = list(dataset_dir.glob("*.jpg")) + list(dataset_dir.glob("*.png"))
    if not images:
        print("No images found in the dataset folder.")
        return

    controller = DetectionController(db_path=":memory:")
    total_images = len(images)
    detected_plates = 0

    print(f"Starting evaluation on {total_images} images...")
    
    for img_path in images:
        frame = cv2.imread(str(img_path))
        if frame is None:
            continue
            
        results = controller._process_image(
            frame, 
            save_images=False, 
            check_duplicates=False, 
            include_unknown=False
        )
        
        if results and results[0].get("plate_text") and results[0].get("plate_text") != controller._unknown_plate:
            detected_plates += 1
            print(f"[OK] {img_path.name}: {results[0]['plate_text']} (Conf: {results[0]['confidence']:.2f})")
        else:
            print(f"[FAIL] {img_path.name}: No plate detected.")

    accuracy = (detected_plates / total_images) * 100
    print("-" * 30)
    print(f"Total Images: {total_images}")
    print(f"Detected Plates: {detected_plates}")
    print(f"Detection Rate: {accuracy:.2f}%")
    
if __name__ == '__main__':
    # Default test path
    evaluate_system("datasets/eval_images")
