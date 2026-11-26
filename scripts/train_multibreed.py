"""
Automated Multi-Breed Chicken Fine-Tuning Script
Fine-tunes YOLOv8 on data/multibreed_dataset for 20 epochs to detect black,
brown, barred, and multi-colored chickens while retaining broiler knowledge.
"""
import shutil
from pathlib import Path
import torch
from ultralytics import YOLO

ROOT_DIR = Path(__file__).resolve().parent.parent
ASSETS_YAML = ROOT_DIR.parent / "assets" / "datasets" / "multibreed_dataset" / "data.yaml"
LOCAL_YAML = ROOT_DIR / "data" / "multibreed_dataset" / "data.yaml"
DATA_YAML = ASSETS_YAML if ASSETS_YAML.is_file() else LOCAL_YAML
BASE_WEIGHTS = ROOT_DIR / "backend" / "weights" / "best.pt"
OUTPUT_WEIGHTS_DIR = ROOT_DIR / "backend" / "weights"
FINAL_TARGET = OUTPUT_WEIGHTS_DIR / "chicken_detector_multibreed.pt"

def main():
    print("=" * 60)
    print("Multi-Breed Chicken Fine-Tuning Pipeline")
    print("=" * 60)

    # 1. Check GPU Availability
    device = "0" if torch.cuda.is_available() else "cpu"
    device_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    print(f"[1/4] Device: {device} ({device_name})")
    print(f"      Base Model: {BASE_WEIGHTS}")
    print(f"      Dataset:    {DATA_YAML}")

    if not BASE_WEIGHTS.exists():
        raise FileNotFoundError(f"Base weights not found at: {BASE_WEIGHTS}")
    if not DATA_YAML.exists():
        raise FileNotFoundError(f"Dataset config not found at: {DATA_YAML}")

    # 2. Load model
    print("\n[2/4] Loading YOLOv8 baseline model for transfer learning...")
    model = YOLO(str(BASE_WEIGHTS))

    # 3. Start Fine-Tuning (20 epochs)
    print("\n[3/4] Starting Fine-Tuning (20 epochs)...")
    print("      Color augmentations enabled: hsv_s=0.7, hsv_v=0.7, erasing=0.4")
    results = model.train(
        data=str(DATA_YAML),
        epochs=20,
        imgsz=640,
        batch=16 if torch.cuda.is_available() else 8,
        device=device,
        workers=0,
        hsv_h=0.03,
        hsv_s=0.7,
        hsv_v=0.7,
        erasing=0.4,
        fliplr=0.5,
        project=str(ROOT_DIR / "runs"),
        name="multibreed_finetune",
        exist_ok=True,
    )

    # 4. Save and Register Weights
    best_trained = ROOT_DIR / "runs" / "multibreed_finetune" / "weights" / "best.pt"
    if best_trained.exists():
        print(f"\n[4/4] Training Complete! Copying weights to: {FINAL_TARGET}")
        shutil.copy(str(best_trained), str(FINAL_TARGET))
        print("=" * 60)
        print("SUCCESS! New multi-breed model is ready at:")
        print(f"  {FINAL_TARGET}")
        print("=" * 60)
    else:
        print(f"Warning: Could not find best.pt at {best_trained}")

if __name__ == "__main__":
    main()
