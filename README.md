# Dental Panoramic X-ray Analysis with YOLOv8

Two-stage deep learning pipeline for panoramic dental X-rays (OPG): **FDI tooth numbering** and **pathology detection** (caries, deep caries, periapical lesion, impacted teeth), with MLflow experiment tracking, a Streamlit app, and automated report generation.

> **Status:** Portfolio project built to demonstrate an end-to-end 2D medical imaging workflow. It is **not** a medical device and has **not** been validated for clinical use.

![App screenshot](docs/app_screenshot.png)

## Why this project

I am an oral and maxillofacial surgeon turned clinical data scientist. This project shows practical skills in 2D medical image analysis: dataset curation and label correction, object detection, experiment tracking, error analysis, and presenting model output in a clinically readable form.

## A note on the earlier repository name

This repository was originally named `dental_vlm_detector`. It does **not** use a vision-language model. Vision-language models were considered but were too compute-heavy for this project, so the final system uses **YOLOv8s** detectors. The name has been updated to reflect this.

## How it works

```
Panoramic X-ray
      │
      ├──► Stage 1: Enumeration model (YOLOv8s, 32 FDI classes)
      │        → tooth numbers, de-duplicated by highest confidence
      │        → teeth not detected are listed as "missing / not detected"
      │
      ├──► Stage 2: Disease model (YOLOv8s, 4 classes)
      │        → Impacted, Caries, Periapical lesion, Deep caries
      │
      ├──► Stage 3: Matching
      │        → each pathology box is assigned to a tooth by IoU,
      │          with nearest-centre fallback
      │
      ├──► Stage 4: Structured report
      │        → teeth by quadrant with confidence, low-confidence flags (<50%),
      │          missing teeth, pathology findings, summary, disclaimer
      │
      └──► Stage 5 (optional): LLM-written clinical summary
               → GPT-4o-mini, text findings only (no images sent),
                 requires your own OpenAI API key, off by default
```

**App controls:** separate confidence thresholds for tooth and pathology detection (defaults 0.20 and 0.30), optional CLAHE contrast enhancement, and a horizontal flip option for images displayed in radiograph rather than patient orientation. Reports and annotated images can be downloaded.

## Dataset

Trained on the public **DENTEX** panoramic X-ray dataset (Hamamci et al., 2023), released under **CC BY-NC-SA 4.0** (non-commercial use, attribution required, share-alike). During preparation I found and corrected a zero-indexing error in the category IDs, which would otherwise have produced wrong FDI tooth numbers (IDs needed +1 correction).

| | Disease model | Enumeration model |
|---|---|---|
| Images in the original release | 705 | 634 |
| Used (train / validation) | 543 / 135 | 508 / 126 |

*(Disease: 543 + 135 = 678 of the 705 images were used; 27 were excluded in cleaning. Confirm the reason, for example no annotations or duplicates, from the `explore_data.py` output and `split_data.py`. Enumeration: all 634 images were used.)* The split is a random 80/20 image-level split (seed 42).

The dataset is **not** included in this repository. Download it from the official DENTEX release at <https://github.com/ibrahimethemhamamci/DENTEX> and place it in a folder called `dentex/` (see the data preparation scripts below). No patient data from any institution is included here.

## Results

Metrics are on the **validation** split.

| Model | Setting | mAP@0.5 | mAP@0.5:0.95 |
|---|---|---|---|
| Disease detection | YOLOv8s, 1024 px, 100 epochs (final) | **0.558** | 0.363 |
| Tooth enumeration | YOLOv8s, 640 px, 50 epochs | **0.942** | 0.547 |

**Per-class disease detection, final model (mAP@0.5):**

| Class | mAP@0.5 |
|---|---|
| Impacted | 0.925 |
| Deep caries | 0.543 |
| Caries | 0.474 |
| Periapical lesion | 0.290 |
| **All classes** | **0.558** |

The overall score hides a wide spread. The model detects impacted teeth well, deep caries and caries moderately, and periapical lesions poorly. The periapical lesion curve is jagged because the validation set contains few examples, so that figure is the least reliable of the four.

**Precision-recall curves.** The curve closer to the top-right corner is better. In the disease plot each coloured line is one class. In the enumeration plot each grey line is one of the 32 teeth and the blue line is the average.

| Disease detection (final: 1024 px, 100 epochs) | Tooth enumeration (640 px, 50 epochs) |
|---|---|
| <img src="docs/BoxPR_curve_disease.png" width="450"> | <img src="docs/BoxPR_curve_enumeration.png" width="450"> |

Enumeration scores much higher than disease detection because teeth are large, regular and always in the same place, whereas lesions are small, varied and subjectively labelled.

<details>
<summary>Disease detection with augmentation (640 px, 50 epochs), shown for comparison</summary>

<img src="docs/BoxPR_curve_disease_augmented.png" width="450">

This run changed augmentation, image size and epochs relative to the final run, so the per-class differences cannot be attributed to a single change.

</details>

**Disease model comparison (four runs tracked in MLflow):**

| Run | Image size | Epochs | mAP@0.5 | mAP@0.5:0.95 |
|---|---|---|---|---|
| YOLOv8n baseline | 640 | 50 | 0.492 | 0.308 |
| YOLOv8s | 640 | 50 | 0.550 | 0.342 |
| YOLOv8s with augmentation | 640 | 50 | 0.517 | 0.323 |
| YOLOv8s, higher resolution (selected) | 1024 | 100 | **0.558** | 0.363 |

Models were trained on Google Colab (A100). **Caveat:** there is no separate held-out test set. The final disease model was chosen as the best of four runs on the same validation split, so these figures are likely slightly optimistic. An external or held-out test set is the main next step.

### Example output

Two panoramic X-rays from the DENTEX **validation** split (CC BY-NC-SA 4.0, attribution in the License section), run through both models. They were not used to update the model weights, but the validation split was used to choose between runs, so these are illustrations, not an independent performance measure.

| Panoramic X-ray | Tooth enumeration (FDI numbers) | Disease detection |
|---|---|---|
| <img src="docs/1.png" width="300"> | <img src="docs/enumeration_1.jpg" width="300"> | <img src="docs/pathology_1.jpg" width="300"> |
| <img src="docs/2.png" width="300"> | <img src="docs/enumeration_2.jpg" width="300"> | <img src="docs/pathology_2.jpg" width="300"> |

The full text reports generated for these two images are in [`docs/dental_report_1.txt`](docs/dental_report_1.txt) and [`docs/dental_report_2.txt`](docs/dental_report_2.txt).

## Limitations

Please read this before drawing conclusions from the numbers above.

- **Weaker performance on X-rays from other sources.** On images outside DENTEX, I observed lower confidence scores and some teeth not detected. Likely causes are differences in machine, exposure, contrast, resolution and annotation style (domain shift). This is based on a small number of qualitative examples, not a formal external evaluation.
- **Single-source training and small data.** The models have not learned to be robust to variation between machines or populations.
- **Rare classes are weak.** Periapical lesion has few training examples (158) and the lowest score (0.290).
- **Class definitions matter.** Developing or unerupted third molars may be labelled "impacted". *(Confirm this against your own review before keeping this line.)*
- **"Missing" means "not detected above threshold".** It is not a clinical finding of absence.
- **No clinical validation.** All output must be reviewed by a qualified dental professional.

Possible next steps: stronger augmentation (contrast, noise, blur), training on multiple sources, external validation, and calibration of confidence thresholds.

## Experiment tracking

Training runs were tracked with MLflow (parameters, mAP metrics, curves). The raw `mlruns/` data is not included here; screenshots of the run comparison are in `docs/`.

![MLflow comparison](docs/mlflow_comparison.png)

*Disease detection, validation mAP@0.5 for three of the runs (YOLOv8n baseline, YOLOv8s, YOLOv8s with augmentation). The selected higher-resolution run (mAP@0.5 0.558) was logged separately in MLflow and is listed in the table above.*

## Repository structure

```
.
├── app.py              # Streamlit app
├── inference.py        # two-stage detector, matching, report generation
├── Dockerfile
├── requirements.txt
├── models/             # trained YOLOv8s weights (disease, enumeration)
├── scripts/            # data exploration, YOLO conversion, train/val split
├── notebooks/          # training and inference notebooks
└── docs/               # screenshots, example report, MLflow screenshots
```

### Data preparation scripts (`scripts/`)

| Script | Purpose |
|---|---|
| `explore_data.py` | Explore the DENTEX COCO-format annotations |
| `convert_enumeration_to_yolo.py` | Convert enumeration annotations to YOLO format (with FDI index correction) |
| `convert_disease_to_yolo.py` | Convert disease annotations to YOLO format |
| `split_data.py` | Create train/validation splits |

**Run order.** Download DENTEX into `dentex/`, then run `explore_data.py` (optional), `convert_disease_to_yolo.py`, `convert_enumeration_to_yolo.py` and `split_data.py`. Paths are relative to the repository root. The converters also write a `data.yaml` for each dataset, which the training notebook points to.

### Notebooks

- `Training.ipynb`: Google Colab notebook (A100) that trains the YOLOv8 detectors and tracks every run with MLflow. It uses the `data.yaml` files written by the converters.

## Quick start

### Run locally

```bash
git clone https://github.com/deepabharani/dental-panoramic-yolov8.git
cd dental-panoramic-yolov8
pip install -r requirements.txt
streamlit run app.py
```

Then open the address Streamlit prints (usually http://localhost:8501).

### Run with Docker

```bash
docker build -t dental-detector .
docker run -p 7860:7860 dental-detector
```

Then open http://localhost:7860. The first build takes several minutes and needs a few GB of disk space. Tested locally with Docker Desktop.

### Use the detector in Python

```python
from inference import DentalDetector

detector = DentalDetector(
    "models/disease-yolov8s-100ep-1024_best.pt",
    "models/enum-yolov8s-50ep-640_best.pt",
)
results = detector.run("your_image.png", enum_conf=0.20, disease_conf=0.30)
print(results["full_report"])
```

### Optional LLM summary

Tick "Enable AI clinical summary" in the sidebar and paste your own OpenAI API key into the password field. The key is used for that session only. Only text findings (tooth numbers, pathology names, confidence values) are sent, never images. Do not commit API keys to the repository.

## License and attribution

- **Dataset:** DENTEX is released under CC BY-NC-SA 4.0 by its authors (<https://github.com/ibrahimethemhamamci/DENTEX>). The example images shown here come from it and are shared under the same terms.
- **Models:** the trained weights in `models/` were trained on DENTEX and are provided for **non-commercial research and education only**.
- **Code:** the code in this repository is released under the MIT License (see `LICENSE`). The MIT licence covers the code only, not the dataset, the example images or the trained weights.

If you use DENTEX, please cite: Hamamci et al., *DENTEX: An Abnormal Tooth Detection with Dental Enumeration and Diagnosis Benchmark for Panoramic X-rays*, arXiv:2305.19112 (2023), and Hamamci et al., *Diffusion-based hierarchical multi-label object detection to analyze panoramic dental x-rays*, MICCAI 2023.

## Disclaimer

For research and portfolio demonstration only. Not a medical device and not for diagnosis or treatment decisions. Findings require verification by a qualified dental professional.

## Author

Deepa Bharani. Clinical data scientist, NUS/NUHS, Singapore.
