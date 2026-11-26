# Data Directory

The full datasets (~1.3 GB) are organized in:
`../../assets/datasets/`

Subdirectories:
- `annotations/`: Surveillance keyframe ground-truth YOLO (.txt) & Pascal VOC (.xml) labels
- `chicken_head/`: Part-detection dataset for feeding & drinking behavior
- `multibreed_dataset/`: Outdoor and backyard multi-breed chicken imagery (YOLO format)
- `primary/`: Commercial broiler rearing environment dataset
- `sample_videos/`: 9 surveillance benchmark MP4 video sequences
- `secondary/`: Prince of Songkla University research dataset
- `test_images/`: 28 benchmark evaluation frames
- `train_images/`: High-density broiler surveillance keyframes

To run the application, the backend automatically detects datasets in either:
1. `../assets/datasets/<subfolder>` (default parent assets folder)
2. `data/<subfolder>` (local repository folder)
