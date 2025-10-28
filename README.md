# Anomaly-Detection-PatchCore

A practical, lightweight implementation of **image anomaly detection** inspired by **PatchCore** (KNN on deep patch embeddings).  
Perfect for visual inspection when you **only have normal data**.

- Backbone: **ResNet-50** (torchvision) patch embeddings (layer2/3/4).
- Memory bank with **coreset subsampling**.
- Scoring via **kNN distances** → pixel-level heatmap (upsampled).
- **Streamlit app** for quick demos on single images/folders.
- Ready to plug into datasets like **MVTec AD** (or your own).

> This is engineered for clarity and portfolio appeal rather than SOTA squeezing.


## Quickstart

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 1) Build memory from NORMAL images
python scripts/build_memory_bank.py --normal_dir data/normals --out memory/bank.pkl

# 2) Run inference on test images
python scripts/infer.py --images data/test --bank memory/bank.pkl --out out

# 3) Launch the demo app
streamlit run app/streamlit_app.py
```

### Data format
```
data/
├── normals/      # only normal images for memory bank
└── test/         # images to score (normal or defective)
```

---

## Repo Layout

```
Anomaly-Detection-PatchCore/
├── app/
│   └── streamlit_app.py            # UI for scoring images/folders
├── configs/
│   └── defaults.yaml               # feature layers, patch sizes, k
├── memory/
│   └── bank.pkl                    # built by build_memory_bank.py
├── scripts/
│   ├── build_memory_bank.py        # extracts patches + coreset
│   └── infer.py                    # scores images and writes heatmaps
├── utils/
│   ├── backbone.py                 # ResNet feature hooks
│   ├── patchcore.py                # memory bank + coreset + scoring
│   ├── image_io.py                 # common image helpers
│   └── viz.py                      # heatmap creation/overlay
├── tests/
│   └── test_bank.py
├── requirements.txt
├── .gitignore
└── README.md
```

---

## Method sketch
- Extract multi-scale features (layers 2–4) and upsample to a common stride; **concatenate** along channels → patch embeddings.
- Build a large memory from all normal patches; apply **coreset** (k-Center-Greedy) to keep a compact subset.
- For a query image, build its patch embeddings and compute **distance to nearest memory sample** per patch.
- Convert to heatmap; the **max patch distance** is the image anomaly score.

---

## Roadmap
- [ ] Add CLIP-ViT backbone option for stronger features.
- [ ] ONNX export for real-time scoring.
- [ ] Simple labeling tool for ROI-level feedback.
