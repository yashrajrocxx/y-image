# Y-Image

Local Flask application for CUDA-accelerated image upscaling and face restoration.

## Project Layout

```text
Y-Image/
├── app.py
├── ai_engine.py
├── requirements.txt
├── models/
├── static/
│   ├── css/
│   ├── uploads/
│   └── results/
└── templates/
    ├── base.html
    └── index.html
```

## Setup

1. Create and activate a Python virtual environment.
2. Install the CUDA 12.1 Torch stack and app dependencies:

```bash
pip install -r requirements.txt
```

3. Download the model weights and place them in `models/` with these filenames:

- `RealESRGAN_x4plus.pth`
- `RealESRGAN_x4plus_anime_6B.pth`
- `GFPGANv1.4.pth`

## Model Downloads

Use the official releases from the upstream projects:

- Real-ESRGAN: https://github.com/xinntao/Real-ESRGAN
- GFPGAN: https://github.com/TencentARC/GFPGAN

Download the `.pth` files from the release assets or model links provided by those projects, then copy them into `models/`.

## Run

```bash
python app.py
```

Then open `http://127.0.0.1:5000` in your browser.

## Notes

- The app uses CUDA automatically when `torch.cuda.is_available()` returns true.
- Uploads are stored temporarily in `static/uploads/`.
- Processed images are written to `static/results/`.
- Portrait mode runs GFPGAN after upscaling.
- Batch upload is supported through the multi-file form field.
