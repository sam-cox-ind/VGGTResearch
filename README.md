# VGGT Research Project

This repository contains a **customized implementation and research framework** built on top of VGGT (Visual Geometry Grounded Transformer).

The goal of this project is to explore how VGGT performs in practical settings by focusing on:
- Running inference outside of demo environments
- Measuring performance (runtime, GPU usage)
- Testing on custom image datasets
- Simplifying the workflow for experimentation

---

## Overview

This project modifies the base VGGT workflow to make it easier to use for research and testing.

Key features:
- Batch image processing (load entire folders of images)
- Simple timing/benchmarking tools
- GPU support with mixed precision
- Lightweight scripts (no Gradio or UI overhead)

---

## What is VGGT?

VGGT is a transformer-based model for understanding 3D geometry from images.

It can be used for:
- Scene understanding
- Multi-view geometry
- Depth and structure prediction

This project focuses on **running and evaluating the model**, not modifying its core architecture.

---

## Setup

### 1. Clone the repository

```bash
git clone https://github.com/your-username/VGGTResearch.git
cd VGGTResearch
```

### 2. Create a virtual environment

```bash
python -m venv .venv
source .venv/bin/activate   # Linux / WSL
# OR
.venv\Scripts\activate      # Windows
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

If using a GPU:

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
```

---

## Running Inference

Example script:

```python
import torch
from vggt.models.vggt import VGGT
from vggt.utils.load_fn import load_and_preprocess_images

device = "cuda" if torch.cuda.is_available() else "cpu"

model = VGGT.from_pretrained("facebook/VGGT-1B").to(device)

image_paths = [
    "images/img1.png",
    "images/img2.png",
    "images/img3.png",
]

images = load_and_preprocess_images(image_paths).to(device)

with torch.no_grad():
    predictions = model(images)
```

---

## Running on a Folder of Images

Example using all `.png` files:

```python
import glob
import time

image_paths = glob.glob("images/*.png")

start = time.time()

images = load_and_preprocess_images(image_paths).to(device)

with torch.no_grad():
    predictions = model(images)

end = time.time()

print(f"Processed {len(image_paths)} images in {end - start:.2f} seconds")
```

---

## Research Focus

This project is focused on:

- Evaluating inference speed on GPU systems
- Testing scalability with larger image batches
- Understanding bottlenecks (I/O, preprocessing, model runtime)
- Comparing performance with and without demo tools (like Gradio)

---

## Notes

- First run may be slow due to model download
- GPU is strongly recommended for reasonable performance
- Large batches may require significant VRAM

---

## Future Work

- Add automated benchmarking scripts
- Integrate logging for GPU memory usage
- Test on larger real-world datasets
- Explore model optimization techniques

---

## References

- Original VGGT repository: https://github.com/facebookresearch/vggt
- Paper: *VGGT: Visual Geometry Grounded Transformer*

---

## License

This project follows the same license as the original VGGT repository.