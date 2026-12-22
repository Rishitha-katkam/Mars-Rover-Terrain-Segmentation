# 02 — Mars Rover Terrain Segmentation

Pixel-wise segmentation of Curiosity rover images into **soil, bedrock, sand, big rock** using NASA JPL's AI4Mars dataset and DeepLabV3+ with a ResNet-50 encoder.

## Run in Google Colab (recommended)
Use a GPU runtime, then:
```bash
!git clone <your-repository-url>
%cd 02_mars_terrain_segmentation
!pip install -r requirements.txt
!python -m src.train --epochs 10
```
The script downloads the Hugging Face dataset automatically. First run can take time.

## Dataset and labels
Hugging Face dataset: `hassanjbara/AI4MARS`.
- 0 soil, 1 bedrock, 2 sand, 3 big rock, 255 ignored/unlabeled.
- Rover body and range mask (>30 m) are excluded from training/evaluation.
- Training split is divided into train/validation; expert `test_min3` is kept for final evaluation.

## Train and demo
```bash
python -m src.train --epochs 10 --batch-size 8
python app.py
```
Open the Gradio local URL, upload a rover image, and view the predicted terrain overlay. The demo uses the trained checkpoint at `artifacts/model.pt`.

## Metrics
Reports per-class IoU, mean IoU and pixel accuracy. Compare with an all-soil baseline. Do not use pixel accuracy alone because soil dominates the labeled pixels.

## Resume line
> Built a DeepLabV3+ terrain segmentation model on NASA JPL AI4Mars, achieving **[measured mean IoU]** and **[measured sand IoU]** on expert-labeled rover images.

## Notes
Training is memory-intensive. Reduce batch size or image size if GPU memory is exhausted. The guide's reference result is around 96.7% pixel accuracy in a particular paper setup; that is not a guaranteed result for this implementation.
