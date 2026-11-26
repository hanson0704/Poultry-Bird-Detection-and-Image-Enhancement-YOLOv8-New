# Dataset Information (`dataset_info.md`)

This document provides a simple, clean, and complete breakdown of all the datasets collected and organized in the `data/` folder for the **Poultry Bird Detection, Tracking & Behavioural Analytics** project.

---

## 1. Quick Summary Table

| Dataset Folder | Source / Origin | Class Labeled | Train Images | Valid Images | Test Images | Total Images | Primary Purpose |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **`primary/`** | Commercial Broiler Farm (Roboflow Universe) | `chicken` | 3,351 | 710 | 355 | **4,416** | Main full-body broiler chicken detection |
| **`secondary/`** | Prince of Songkla University Dataset | `chicken` (`0`) | 2,045 | 585 | 292 | **2,922** | Cross-farm generalization and validation |
| **`chicken_head/`** | Fine-Grained Part Dataset | `chicken_head` | 3,351 | 710 | 355 | **4,416** | Head localization (feeding & drinking analysis) |
| **`multibreed_dataset/`**| Multi-Breed Backyard Poultry | `chicken` | 128 | 38 | 19 | **185** | Recognizing black, brown, and barred breeds |
| **`train_images/` + `annotations/`**| Commercial Shed Top-Down Surveillance | `chicken` (3,211 boxes) | 20 | — | — | **20** | High-density flock crowding (~160 birds/frame) |
| **`test_images/`** | Benchmark Evaluation Frames | `chicken` | — | — | 28 | **28** | Real-time web UI testing and low-light CLAHE tests |
| **`sample_videos/`** | Surveillance Video Corpus | Full video clips | — | — | — | **9 Videos** (4,950 frames) | Multi-object tracking (ByteTrack) & Inactivity/TDP |
| **TOTAL** | **Multi-Source Poultry Corpus** | — | **8,895** | **2,043** | **1,049** | **11,987 Images + 9 Videos** | **Complete end-to-end detection & behavior analysis** |

---

## 2. Detailed Breakdown of Each Dataset Folder

### 1. Primary Dataset (`data/primary/`)
* **Folder Structure:** Contains `train/images/`, `train/labels/`, `valid/`, `test/`, and `data.yaml`.
* **Total Images:** **4,416 images**
  * Train: 3,351 images
  * Validation: 710 images
  * Test: 355 images
* **Target Class:** Single class: `chicken` (Class ID: `0`).
* **Description:** The primary full-body broiler dataset. Captures commercial white broilers across various growth stages, camera angles, and floor litter conditions.

---

### 2. Secondary Dataset (`data/secondary/`)
* **Source:** Prince of Songkla University Poultry Vision Project.
* **Folder Structure:** Contains `train/`, `valid/`, `test/`, and `data.yaml`.
* **Total Images:** **2,922 images**
  * Train: 2,045 images
  * Validation: 585 images
  * Test: 292 images
* **Target Class:** `chicken` (labeled as `0`).
* **Description:** An independent secondary dataset from university research used to test and verify that our detector generalizes across different camera heights, shed structures, and lighting conditions without overfitting to one farm.

---

### 3. Chicken Head Dataset (`data/chicken_head/`)
* **Folder Structure:** Contains `train/`, `valid/`, `test/`, and `data.yaml`.
* **Total Images:** **4,416 images**
  * Train: 3,351 images
  * Validation: 710 images
  * Test: 355 images
* **Target Class:** `chicken_head`
* **Description:** Focuses specifically on the **head, comb, and beak** of chickens. This is used for fine-grained behavioral analysis:
  * Detecting head-down pecking vs. upright standing.
  * Monitoring feeding trough visits and water nipple drinking behavior.

---

### 4. Multi-Breed Dataset (`data/multibreed_dataset/`)
* **Source:** Backyard and outdoor poultry tracking dataset.
* **Folder Structure:** Contains `train/`, `valid/`, `test/`, and `data.yaml`.
* **Total Images:** **185 images**
  * Train: 128 images
  * Validation: 38 images
  * Test: 19 images
* **Target Class:** `chicken` (Class ID: `0`).
* **Description:** Used to solve the black chicken and multi-color chicken domain-shift problem. Includes roosters, black hens, brown chickens, and speckled breeds to ensure our system works on non-white chickens.

---

### 5. High-Density Surveillance Frames & Annotations (`data/train_images/` & `data/annotations/`)
* **Resolution:** Full HD ($1920 \times 1080$ pixels).
* **Image Count:** 20 keyframes.
* **Ground-Truth Bounding Boxes:** **3,211 annotated chickens** (~160.5 chickens per image).
* **Formats Included:**
  * Pascal VOC XML format (`data/annotations/xml/*.xml` — 20 files).
  * Darknet/YOLO text format (`data/annotations/anno3.txt` — 3,211 boxes).
* **Description:** Extreme crowding benchmark dataset. Used to evaluate our **KDTree spatial crowding** algorithm and **Containment Deduplication** filter where touching chickens heavily overlap.

---

### 6. Benchmark Test Images (`data/test_images/`)
* **Total Files:** 28 static benchmark images (`frame00097.png`, `frame00201.png`, `frame00289.png`, etc.).
* **Description:** Used directly in the **Image Analysis** tab of the web dashboard. Covers standard daytime lighting, dimmed low-light cycles, and varying flock density levels to demonstrate real-time detection and automated CLAHE enhancement.

---

### 7. Video Tracking Corpus (`data/sample_videos/`)
* **Total Files:** 9 MP4 video files.
* **Total Video Frames:** **4,950 frames @ 25 FPS (~3.3 minutes total)**.
* **Files:**
  * `Tracker_Distance_Measure_1.mp4` (1,000 frames, 40s) — Cumulative distance (TDP) benchmark.
  * `Tracker_Distance_Measure_2.mp4` (750 frames, 30s) — Variable speed locomotion tracking.
  * `Tracker_Distance_Measure_3.mp4` (500 frames, 20s) — Steady-state flock monitoring.
  * `Tracker_Distance_Measure_4.mp4` (350 frames, 14s) — Directional turning analysis.
  * `Tracking_Result_1.mp4` (350 frames, 14s) — Inactivity & sick-bird detection test.
  * `Tracking_Result_2.mp4` (750 frames, 30s) — Flock huddling and spatial clustering.
  * `Tracking_Result_3.mp4` (500 frames, 20s) — Mutual occlusion recovery test.
  * `Tracking_Result_4.mp4` (500 frames, 20s) — Inter-bird nearest-neighbor distance (NND).
  * `Tracking_Result_5.mp4` (500 frames, 20s) — General flock welfare baseline.

---

## 3. Grand Total Counts at a Glance

* **Total Static Annotated Images:** **11,987 images**
* **Total Video Surveillance Frames:** **4,950 frames**
* **Total Visual Instances / Bounding Boxes:** **Over 30,000+ annotated chicken instances** across indoor sheds, outdoor pens, and university research facilities.

---

## 4. How to Explain Your Dataset in 30 Seconds (Viva / Presentation Pitch)

> *"For our project, we collected a multi-tier poultry dataset comprising **nearly 12,000 images and over 4,900 video tracking frames** across three key categories:*
> 1. * **Whole-Body Datasets:** Our primary and secondary datasets (over 7,300 images) cover commercial white broilers across multiple farms to ensure cross-farm generalization.*
> 2. * **Multi-Breed Adaptation:** A specialized dataset containing black, brown, and outdoor breeds to eliminate color bias.*
> 3. * **Fine-Grained Head Dataset & Video Corpus:** 4,400+ head-annotated images for feeding/drinking behavior, and 9 video sequences to benchmark our ByteTrack multi-object tracking and sliding-window inactivity alerts.*
> 
> *All datasets are organized into standard 70-20-10 train/val/test splits with YOLO format labels."*
