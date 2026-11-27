# DamageAugment AI: Vehicle Damage Photo Augmenter

**Domain / Industry:** Automotive Aftermarket  
**Technique Category:** Domain-Specific Data Augmentation  
**Use Case:** Vehicle damage photo augmentation pipeline for estimation-model robustness across real-world claim, body-shop intake, and fleet-inspection submissions.

---

## 1. Problem & Solution Overview

AI-based vehicle damage-estimation models trained on limited real damage photos often fail to generalize across:
- **Lighting variation:** Harsh midday sun glare, overcast/shade color-temperature shifts, dark parking garages, and cast shadows.
- **Camera angle & lens geometry:** High/low handheld angles, oblique 3/4 views, smartphone wide-angle barrel distortion, and left/right vehicle symmetry.
- **Vehicle-type & surface appearance:** Paint color/saturation differences across sedans, SUVs, pickups, and hatchbacks, clearcoat reflections, and lower-panel road grime.
- **Mobile sensor & weather artifacts:** Handheld motion blur, low-light ISO noise, rain/mist haze, and mobile upload JPEG compression.

**DamageAugment AI** solves this with a deterministic, annotation-aware 4-stage augmentation pipeline that transforms vehicle photos **together with their bounding boxes (COCO & YOLO) and segmentation masks**, preserving damage localization while expanding training diversity.

---

## 2. Project Structure

```text
damage_augment_ai/
├── configs/
│   └── default.yaml                 # Presets: mild, standard, harsh_field
├── examples/
│   └── run_end_to_end_demo.py       # Runnable demo with synthetic vehicle damage photos
├── src/damage_augment_ai/
│   ├── __init__.py
│   ├── annotations.py               # BoundingBox, DamageSample, AugmentedResult
│   ├── config.py                    # YAML & dataclass config loader
│   ├── pipeline.py                  # DamageAugmentationPipeline & COCO/YOLO/JSONL exporter
│   ├── metrics.py                   # Photometric diversity & bbox retention metrics
│   ├── synthetic_demo.py            # Procedural vehicle damage generator (sedan, suv, pickup)
│   ├── visualize.py                 # Side-by-side comparison grid renderer
│   ├── cli.py                       # CLI (`damage-augment demo` / `damage-augment augment`)
│   └── augmenters/
│       ├── lighting.py              # Exposure, gamma, Kelvin temp, cast shadows, sun glare
│       ├── angle.py                 # Perspective homography, roll, scale, flip, barrel distortion
│       ├── vehicle.py               # Mask-aware paint hue/sat shift, road grime, clearcoat streak
│       └── sensor.py                # Motion blur, rain haze, ISO noise, JPEG artifacts
├── tests/
│   └── test_pipeline.py             # Unit & integration tests (unittest)
├── demo_output/                     # Pre-generated sample outputs, metrics & comparison_grid.png
├── pyproject.toml
├── requirements.txt
└── README.md
```

---

## 3. Quick Start

### Installation
```bash
pip install -r requirements.txt
pip install -e .
```

### Run the End-to-End Demo
```bash
PYTHONPATH=src python3 examples/run_end_to_end_demo.py
```
Or via the CLI:
```bash
PYTHONPATH=src python3 -m damage_augment_ai.cli demo --preset standard --variants 4 --output-dir demo_output
```

### Augment Your Own Dataset (Images + YOLO `.txt` Labels)
```bash
PYTHONPATH=src python3 -m damage_augment_ai.cli augment \
  --input-dir /path/to/raw_claims \
  --output-dir /path/to/augmented_dataset \
  --preset harsh_field \
  --variants 5
```

### Run Tests
```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
```

---

## 4. Python API Usage

```python
from damage_augment_ai import DamageAugmentationPipeline, load_config
from damage_augment_ai.synthetic_demo import generate_demo_batch
from damage_augment_ai.metrics import evaluate_augmentation_set

cfg = load_config(preset="harsh_field")
cfg.variants_per_image = 4

pipeline = DamageAugmentationPipeline(cfg)
originals = generate_demo_batch()
augmented = pipeline.augment_batch(originals)

pipeline.export_dataset(augmented, "output_dataset")
report = evaluate_augmentation_set(originals, augmented)
print(report)
```

---

## 5. Outputs & Provenance

Every export directory contains:
- `images/` — Augmented `.jpg` / `.png` vehicle damage photos
- `labels/` — Updated YOLO-format `.txt` bounding-box labels
- `masks/` — Warped binary/instance damage masks (`.png`)
- `coco_annotations.json` — Full COCO-format dataset annotations
- `manifest.jsonl` — Per-variant transform provenance log (exact parameters applied)
- `metrics_report.json` — Luminance, contrast, colorfulness, sharpness, and bbox retention stats
- `comparison_grid.png` — Visual grid of original vs. augmented samples with bounding boxes
