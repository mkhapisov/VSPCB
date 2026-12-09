# VSPCB

VSPCB turns RGB video into a segmented 3D point cloud for an entire scene. It predicts geometry for each frame, places the points in a shared coordinate system using camera poses, and transfers pixel-level instance masks to the corresponding 3D points. The local browser viewer lets you compare depth and segmentation models, inspect individual instances, and scrub through the source video alongside its points.

| Stage | Models and data |
| --- | --- |
| Geometry | **Depth Pro 2** is the viewer default. It predicts metric depth in video mode, then the pipeline back-projects depth using the camera intrinsics. **MoGe-3** supplies camera-space XYZ directly. The exporter uses those predicted points and applies the scene poses. |
| Segmentation | **SAM 3.1 + SmolVLM** is the viewer default. SmolVLM discovers object names from RGB, and SAM 3.1 finds and tracks the named objects. **SAM2.1 + YOLO-World** uses the discovered names as its detector vocabulary and passes boxes to the SAM2.1 video tracker. |
| Scene export | A binary PLY stores the combined scene with per-vertex color and instance IDs. Metadata records the point range and source RGB image for each frame. |

A merged cloud accumulates observations across time, so moving people and objects may appear along their paths. Use the timeline to inspect their position in one frame.

## Viewer gallery

[![IRS RoyalRoom screenshot comparing both segmentation backends on MoGe-3 geometry.](docs/images/comparison/irs-royalroom-moge-3.jpg)](docs/images/comparison/irs-royalroom-moge-3.jpg)

Each comparison shows the same video frame, camera view, and depth geometry for both segmentation backends. Click a preview to inspect it at full resolution.

| IRS kitchen with Depth Pro 2 | IRS RoyalRoom with MoGe-3 |
| --- | --- |
| [![Kitchen cloud and synchronized RGB in the viewer.](docs/images/viewer-irs-kitchen.jpg)](docs/images/viewer-irs-kitchen.jpg) | [![Bedroom cloud with MoGe-3 and synchronized RGB.](docs/images/viewer-moge-royal-room.jpg)](docs/images/viewer-moge-royal-room.jpg) |

[Full viewer screenshot for DAVIS crossing](docs/images/viewer-davis-crossing.jpg)

<!-- scene-gallery:begin -->
The gallery covers 15 scenes and 1,367 source frames. Each image shows both backends side by side, with the source RGB at the top.

| Dataset | Scene | Frames | Depth Pro 2 | MoGe-3 |
| --- | --- | ---: | --- | --- |
| IRS | `ArchVizInterior03Data` | 80 | [Compare](docs/images/comparison/irs-archvizinterior03data-depth-pro-2.jpg) | [Compare](docs/images/comparison/irs-archvizinterior03data-moge-3.jpg) |
| IRS | `ArchvizKitchen_T1` | 80 | [Compare](docs/images/comparison/irs-archvizkitchen-t1-depth-pro-2.jpg) | [Compare](docs/images/comparison/irs-archvizkitchen-t1-moge-3.jpg) |
| IRS | `ConvenienceStore_Day` | 80 | [Compare](docs/images/comparison/irs-conveniencestore-day-depth-pro-2.jpg) | [Compare](docs/images/comparison/irs-conveniencestore-day-moge-3.jpg) |
| IRS | `ModernHotelRoom` | 128 | [Compare](docs/images/comparison/irs-modernhotelroom-depth-pro-2.jpg) | [Compare](docs/images/comparison/irs-modernhotelroom-moge-3.jpg) |
| IRS | `RoyalRoom` | 80 | [Compare](docs/images/comparison/irs-royalroom-depth-pro-2.jpg) | [Compare](docs/images/comparison/irs-royalroom-moge-3.jpg) |
| IRS | `Supermarket` | 128 | [Compare](docs/images/comparison/irs-supermarket-depth-pro-2.jpg) | [Compare](docs/images/comparison/irs-supermarket-moge-3.jpg) |
| DDAD | `000020` | 100 | [Compare](docs/images/comparison/ddad-000020-depth-pro-2.jpg) | [Compare](docs/images/comparison/ddad-000020-moge-3.jpg) |
| DDAD | `000049` | 80 | [Compare](docs/images/comparison/ddad-000049-depth-pro-2.jpg) | [Compare](docs/images/comparison/ddad-000049-moge-3.jpg) |
| DDAD | `000178` | 40 | [Compare](docs/images/comparison/ddad-000178-depth-pro-2.jpg) | [Compare](docs/images/comparison/ddad-000178-moge-3.jpg) |
| KITTI | `2011_09_26_drive_0005_sync` | 128 | [Compare](docs/images/comparison/kitti-2011-09-26-drive-0005-sync-depth-pro-2.jpg) | [Compare](docs/images/comparison/kitti-2011-09-26-drive-0005-sync-moge-3.jpg) |
| KITTI | `2011_09_26_drive_0013_sync` | 80 | [Compare](docs/images/comparison/kitti-2011-09-26-drive-0013-sync-depth-pro-2.jpg) | [Compare](docs/images/comparison/kitti-2011-09-26-drive-0013-sync-moge-3.jpg) |
| DAVIS | `breakdance` | 84 | [Compare](docs/images/comparison/davis-breakdance-depth-pro-2.jpg) | [Compare](docs/images/comparison/davis-breakdance-moge-3.jpg) |
| DAVIS | `crossing` | 52 | [Compare](docs/images/comparison/davis-crossing-depth-pro-2.jpg) | [Compare](docs/images/comparison/davis-crossing-moge-3.jpg) |
| IndoorActionDataset | `Dining room cleaning` | 115 | [Compare](docs/images/comparison/indooractiondataset-dining-room-cleaning-depth-pro-2.jpg) | [Compare](docs/images/comparison/indooractiondataset-dining-room-cleaning-moge-3.jpg) |
| IndoorActionDataset | `Living room walking` | 112 | [Compare](docs/images/comparison/indooractiondataset-living-room-walking-depth-pro-2.jpg) | [Compare](docs/images/comparison/indooractiondataset-living-room-walking-moge-3.jpg) |
<!-- scene-gallery:end -->

The SAM2.1 + YOLO-World view of DDAD `000178` shows unlabeled geometry because YOLO-World yielded no tracks at the saved confidence threshold.

## Open the browser viewer

From the repository root in Windows PowerShell, start the local server.

```powershell
.\.venv\Scripts\python.exe -B .\view_point_clouds.py
```

Open [http://127.0.0.1:8765/](http://127.0.0.1:8765/) and leave the terminal running. Use `--port 8766` if port 8765 is in use and open the corresponding URL. The viewer needs a browser with WebGL2. If you only want to view saved results, you can launch the server with `py -3.14 -B .\view_point_clouds.py`. NumPy enables camera hints, and PyAV can read the frame rate from a saved preview when the report omits it.

The server reads `outputs/*/validation.json` at startup. Keep a run’s PLY and sidecar files together. For synchronized RGB, the directories named in `source_frames.json` also need to be available. After adding or restoring runs, stop the server with `Ctrl+C` and start it again. To inspect a single PLY, open [point_cloud_viewer.html](point_cloud_viewer.html) in your browser and use **Open PLY** or drag the file onto the page.

| Viewer control | What it does |
| --- | --- |
| **Depth model**, **Segmentation model**, scene list | Choose an exported combination. Changing models on the same scene lets you compare its geometry and masks from the same view. Instance IDs belong to their own segmentation run. |
| **Timeline**, **Play**, **All frames** | Scrub to or play a frame to view its points and synchronized RGB. Select **All frames** to return to the merged scene. The time shown is relative to the clip. |
| **RGB** | Toggle the source-image panel when the run includes an RGB sequence. |
| **Pane divider** | Drag the border between the point cloud and RGB to resize the panes. On narrow screens, drag the divider up or down. You can also focus the divider and use the arrow keys. |
| **Instance**, **Hide unlabeled points** | Isolate a tracked instance or hide points whose instance ID is zero. |
| **Color legend** | Match point colors to instance numbers and class names from `objects.json` in saved scenes. Each tracked instance can have its own color, even when several share a class. A standalone PLY with instance IDs shows instance numbers. |
| **Detail**, **Point size** | Change the display density or size of the points. **Full cloud** uses all exported points. |
| Mouse and keyboard | Drag to orbit. Right-drag or Shift-drag to pan. Scroll to zoom. Use the arrow keys to orbit, **+** or **−** to zoom, and **Home** to reset. |

## Full-split validation

The depth benchmark covers the local IRS test split, DDAD validation front camera (`CAMERA_01`), and KITTI depth-prediction validation left camera (`image_02`). It evaluates every labeled frame in those indexes and uses the original ground-truth pixel grids. Depth Pro 2 runs in buffered video mode with a 12-frame window and 3-frame overlap. IRS test frames are ordered within each scene. MoGe-3 uses the camera-axis depth of its native XYZ prediction. Both models receive the dataset calibration and RGB capped at 960 pixels wide. Scores use metric scale directly. Reference depth is bounded to 10 m for IRS, 200 m for DDAD, and 80 m for KITTI. Invalid predictions are counted in coverage and scored at the range limit. [IRS](https://github.com/blackjack2015/IRS) · [DDAD](https://github.com/tri-ml/ddad) · [KITTI depth prediction](https://www.cvlibs.net/datasets/kitti/eval_depth.php?benchmark=depth_prediction)

**δ₁ (delta1)** is the percentage of scored depth pixels where `max(prediction / reference, reference / prediction) < 1.25`. The JSON stores it as `delta_1`.

The mask benchmark covers all 30 clips in the local DAVIS 2017 validation split. SAM 3.1 + SmolVLM and SAM2.1 + YOLO-World use the same six or fewer names from five RGB samples per clip. SAM 3.1 finds and tracks the named objects with its video text-grounding model. In the SAM2.1 pipeline, YOLO-World locates the objects and SAM2.1 tracks their masks. RGB is capped at 960 pixels wide, and ground-truth annotations are used for scoring. Foreground IoU and one-to-one matched-track IoU are averaged equally across clips. [DAVIS 2017 evaluation resources](https://davischallenge.org/davis2017/code.html)

**Video-mask mAP** uses class-agnostic tracks. Each track is ranked by its highest YOLO-World box confidence or SAM 3.1 text-grounding confidence. Predictions match annotated tracks in the same clip using mask IoU pooled over time. The score averages 101-point interpolated AP across ten IoU thresholds from 0.50 to 0.95. [YouTube-VIS metric](https://youtube-vos.org/dataset/vis/) · [COCO interpolation](https://github.com/cocodataset/cocoapi/blob/master/PythonAPI/pycocotools/cocoeval.py)

The prepared IRS, DDAD, and KITTI copies supply depth labels. The DAVIS copy supplies pixel-level instance labels. The local IndoorActionDataset copy contains RGB video only.

<!-- full-validation:begin -->
| Depth dataset and split | Model | Evaluated frames | AbsRel ↓ | RMSE (m) ↓ | δ₁ (delta1) ↑ | Valid depth predictions ↑ |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| IRS (test) | Depth Pro 2 | 5,407 / 5,407 | 12.24% | 0.492 | 90.39% | 100.00% |
| IRS (test) | MoGe-3 | 5,407 / 5,407 | 4.45% | 0.227 | 96.54% | 100.00% |
| DDAD (val, CAMERA_01) | Depth Pro 2 | 3,950 / 3,950 | 14.40% | 11.077 | 89.72% | 99.96% |
| DDAD (val, CAMERA_01) | MoGe-3 | 3,950 / 3,950 | 15.61% | 14.212 | 76.44% | 99.79% |
| KITTI (val, image_02) | Depth Pro 2 | 3,426 / 3,426 | 9.47% | 2.776 | 96.84% | 100.00% |
| KITTI (val, image_02) | MoGe-3 | 3,426 / 3,426 | 10.97% | 3.859 | 91.05% | 100.00% |

| Instance-mask dataset | Pipeline | Evaluated clips | Evaluated frames | Foreground IoU ↑ | Matched-track IoU ↑ | Video-mask mAP ↑ |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| DAVIS 2017 val | SAM2.1 + YOLO-World | 30 / 30 | 1,999 / 1,999 | 54.47% | 50.71% | 20.67% |
| DAVIS 2017 val | SAM 3.1 + SmolVLM | 30 / 30 | 1,999 / 1,999 | 29.63% | 60.23% | 27.66% |
<!-- full-validation:end -->

The clip vocabulary affects both prompted pipelines. On `goat`, SmolVLM proposed `rocks` and `plants`, leaving the goat outside their vocabulary. On `soapbox`, SAM 3.1 lost tracker conditioning for `trees`, so that prompt contributed no masks. The JSON records each clip’s selected prompts and any tracker failures.

The [validation results JSON](docs/validation_results.json) contains the settings, per-sequence scores, and completion counts. Run the suite on Windows with the CUDA, MoGe-3, and Transformers environments described below. It resumes at completed sequence boundaries and updates the report and tables as results become available.

```powershell
.\.venv\Scripts\python.exe -B .\validate_datasets.py suite --datasets 'F:\Datasets' --readme README.md
```

## Saved-run spot checks

### Temporal depth consistency

**Relative depth drift** measures how much the predicted depth of a surface changes relative to its ground-truth depth across two views. The evaluator projects a ground-truth pixel into the next indexed frame using the camera poses and intrinsics. It keeps matches whose target ground-truth depth agrees within 5 cm or 2%, whichever is larger. The score is the mean absolute difference between the two `prediction / reference` ratios. Lower is better. A constant scale bias contributes zero drift, so read it alongside the accuracy metrics above.

The [consistency report](docs/depth_consistency.json) covers posed samples from the IRS test, DDAD validation, and KITTI validation splits. Both models are scored on the same correspondences with finite positive predictions in both frames. IRS poses are estimated from RGB-D registration. The results describe these sampled clips and their frame spacing.

| Held-out clip | Scored frame pairs | Depth Pro 2 drift ↓ | MoGe-3 drift ↓ |
| --- | ---: | ---: | ---: |
| IRS `ArchvizKitchen_T1` | 11 | 0.95% | 1.60% |
| DDAD `000178` | 39 | 1.57% | 2.11% |
| KITTI `2011_09_26_drive_0013_sync` | 39 | 1.69% | 1.99% |

```powershell
$python = ".\.venv\Scripts\python.exe"
$env:PYTHONPATH = (Resolve-Path .\.venv\moge3-deps).Path
& $python -B .\validate_depth_consistency.py --datasets 'F:\Datasets' --prepared .\outputs\expanded_scene_inputs
```

### IRS metric depth

The comparison covers 320 frames from four saved IRS clips spanning the prepared train and test splits. Depth Pro 2 uses its saved metric depth. For MoGe-3, the evaluator reads camera-axis depth from the exported native XYZ points using the saved poses. Both models are scored on the same every-fourth-pixel grid wherever the reference and both predictions are finite and positive. The indoor table uses 10,205,466 samples with reference depth up to 10 m and caps predictions at 10 m. Scores use each model’s metric scale directly. [IRS dataset](https://github.com/blackjack2015/IRS)

| IRS clip | Frames | Depth Pro 2 AbsRel ↓ | RMSE (m) ↓ | δ₁ ↑ | MoGe-3 AbsRel ↓ | RMSE (m) ↓ | δ₁ ↑ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ArchVizInterior03Data | 80 | 2.49% | 0.166 | 99.26% | 2.62% | 0.122 | 99.19% |
| ArchvizKitchen_T1 | 80 | 4.68% | 0.224 | 99.77% | 1.88% | 0.126 | 99.84% |
| RoyalRoom | 80 | 4.76% | 0.209 | 99.33% | 2.13% | 0.143 | 99.35% |
| ConvenienceStore_Day | 80 | 5.38% | 0.676 | 96.27% | 1.92% | 0.146 | 99.69% |
| **All clips** | **320** | 4.33% | 0.380 | 98.65% | 2.14% | 0.135 | 99.51% |

AbsRel averages the absolute error divided by reference depth. RMSE is in meters. δ₁ is the percentage of estimates whose multiplicative error is below 1.25. With the cap and reference-range filter removed, the 10,327,641 shared samples give **3,581.01 m RMSE for Depth Pro 2** and **9.21 m for MoGe-3**. Extreme finite predictions dominate the raw error. The evaluator reports the full uncapped results alongside the indoor scores.

### DAVIS instance segmentation

The two viewer clips contain 136 annotated frames. Both pipelines start with names discovered by SmolVLM. SAM 3.1 takes the names as text prompts, and SAM2.1 takes boxes detected by YOLO-World. Foreground IoU scores the union of the masks. Matched-track IoU uses one-to-one matches of video masks, with unmatched reference tracks scored as zero. Void pixels are ignored. [DAVIS dataset and evaluation paper](https://openaccess.thecvf.com/content_cvpr_2016/html/Perazzi_A_Benchmark_Dataset_CVPR_2016_paper.html)

<!-- davis-viewer-clips:begin -->
| DAVIS clip | Frames | Segmentation | Foreground IoU ↑ | Matched-track IoU ↑ |
| --- | ---: | --- | ---: | ---: |
| `breakdance` | 84 | SAM2.1 + YOLO-World | 0.00% | 0.00% |
| `breakdance` | 84 | SAM 3.1 + SmolVLM | 11.26% | 96.33% |
| `crossing` | 52 | SAM2.1 + YOLO-World | 62.29% | 42.24% |
| `crossing` | 52 | SAM 3.1 + SmolVLM | 23.92% | 95.22% |
<!-- davis-viewer-clips:end -->

Run the evaluator from the repository root with the exported reports and original dataset files in place. It reads saved predictions and writes the metrics as JSON to the console. Use `--help` to select other report paths. The original RGB paths in each `source_frames.json` locate the reference depth maps and annotations. [Evaluation script](evaluate_saved_runs.py)

```powershell
.\.venv\Scripts\python.exe -B .\evaluate_saved_runs.py
```

Runtime and VRAM measurements are in the [IRS kitchen comparison](#irs-kitchen-comparison).

## Set up an inference environment

The commands below assume the repository root and PowerShell. The existing Windows inference environment uses 64-bit Python 3.14, a CUDA build of PyTorch, and an NVIDIA GPU. The scene-building pipeline and the SAM3 and MoGe-3 exporters use CUDA. A GPU with 16 GB of VRAM was used for the saved examples. Actual memory use depends on the model, image size, temporal window, and tracking settings.

If you already have a working `.venv`, use it. To set up a new one, install 64-bit Python, create the environment, and choose the Windows CUDA packages for your NVIDIA driver from the [PyTorch installation selector](https://pytorch.org/get-started/locally/). Run the selector’s install command with `& $python -m pip` in place of `pip`. The existing environment uses PyTorch `2.15.0+cu132` and torchvision `0.29.2+cu132`.

```powershell
py -3.14 -m venv .venv
$python = ".\.venv\Scripts\python.exe"
$env:PYTHONUTF8 = '1'

# Install torch and torchvision with the PyTorch selector before continuing.
& $python -m pip install "setuptools==78.1.0" numpy Pillow pillow-heif av click matplotlib scipy opencv-python imageio-ffmpeg
& $python -m pip install ultralytics lap hydra-core iopath einops ftfy regex pycocotools psutil timm safetensors huggingface-hub tqdm
& $python -m pip install "triton-windows==3.9.0.post30"
& $python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
```

For inference on CUDA, the last value should be `True`. The top-level scripts import the copies of `depth_pro_2/`, `sam2/`, `sam3/`, and `moge/` included in this repository. SAM3 uses Triton for GPU kernels and imports `pkg_resources`, which is why the setup pins setuptools. The UTF-8 setting also allows Cyrillic paths and CLI help containing Unicode to print correctly in PowerShell.

### Checkpoints

Put the weights for the selected models in the paths below relative to the repository root. If the two local Depth Pro 2 files are absent, its loader uses the Apple download URLs. The scene builder exports both segmentation backends by default.

| Model | Local checkpoint | GitHub repository | Weights |
| --- | --- | --- | --- |
| Depth Pro 2 H+ | `checkpoints/depthpro2-h-eivtm5w7m5.pt` | [Depth Pro 2](https://github.com/apple-aiml-research/ml-depth-pro-2) | [H+ checkpoint](https://ml-site.cdn-apple.com/models/depth-pro-2/depthpro2-h-eivtm5w7m5.pt) |
| Depth Pro 2 focal-length head | `checkpoints/depthpro2-fov-ew55zg4kq7.pt` | [Depth Pro 2](https://github.com/apple-aiml-research/ml-depth-pro-2) | [Focal-length checkpoint](https://ml-site.cdn-apple.com/models/depth-pro-2/depthpro2-fov-ew55zg4kq7.pt) |
| YOLO-World v2 Small | `checkpoints/yolov8s-worldv2.pt` | [YOLO-World](https://github.com/AILab-CVC/YOLO-World) · [Ultralytics implementation](https://github.com/ultralytics/ultralytics) | [Ultralytics checkpoint](https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8s-worldv2.pt) |
| SAM2.1 Hiera Large | `checkpoints/sam2.1_hiera_large.pt` | [SAM 2](https://github.com/facebookresearch/sam2) | [Checkpoint download script](https://github.com/facebookresearch/sam2/blob/main/checkpoints/download_ckpts.sh) |
| SAM 3.1 Multiplex | `checkpoints/sam3/sam3.1_multiplex.pt` | [SAM 3](https://github.com/facebookresearch/sam3) | Request access and sign in to download the file. [SAM 3.1 checkpoints](https://huggingface.co/facebook/sam3.1) |
| SmolVLM-256M-Instruct | `checkpoints/smolvlm-256m/` (optional) | [SmolVLM](https://github.com/huggingface/smollm) | [SmolVLM-256M-Instruct files](https://huggingface.co/HuggingFaceTB/SmolVLM-256M-Instruct/tree/main) |
| MoGe-3 ViT-G | `checkpoints/moge3_vitg.pt` | [MoGe](https://github.com/microsoft/MoGe) | Download `model.pt` and save it under the local name. [MoGe-3 ViT-G files](https://huggingface.co/Ruicheng/moge-3-vitg/tree/main) |

### Additional Windows dependencies for MoGe-3

Install Git and CUDA-enabled PyTorch first. The working Windows configuration installs the following dependencies.

```powershell
& $python -m pip install --no-deps "utils3d_moge @ git+https://github.com/EasternJournalist/utils3d-moge.git@62f09d58509485564e24d5d9f6aac9ee9ebc0c37"
& $python -m pip install --no-deps "flex-gemm @ git+https://github.com/JeffreyXiang/FlexGEMM.git@b2fadb29d41846c7981ade6801ffc689fae119cf"
& $python -m pip install --no-deps --target .\.venv\moge3-deps "triton-windows==3.7.1.post27"
```

Use the isolated Triton directory in the PowerShell session that runs MoGe-3. See the export command below. The path is used to select the Triton build compatible with the sparse refinement kernels.

## Build browser-ready scenes from datasets

[prepare_viewer_clips.py](prepare_viewer_clips.py) prepares the selected collection. The examples assume the datasets are under `F:\Datasets`. Point `--datasets` at their parent directory if your layout differs.

| Collection | Datasets and example scenes |
| --- | --- |
| `original` | DDAD `000020`, KITTI `2011_09_26_drive_0005_sync`, DAVIS `breakdance`. |
| `expanded` | IRS `ArchVizInterior03Data`, `ArchvizKitchen_T1`, `RoyalRoom`, `ConvenienceStore_Day`, plus DDAD `000049`, KITTI `2011_09_26_drive_0013_sync`, and DAVIS `crossing`. |
| `irs-extended` | IRS `Supermarket` and `ModernHotelRoom`. |
| `indoor-action` | Two fixed-view clips from `F:\Datasets\IndoorActionDataset-video`, one showing walking and one showing cleaning. |

- **IRS** expects the prepared `IRS` image folders and split lists. It reads pixel intrinsics from the metadata and estimates poses using RGB features, the prepared metric depth, and perspective-n-point registration. The exported geometry comes from the selected depth model.
- **DDAD** reads the prepared `DDAD/clips.jsonl` and frame metadata, including camera intrinsics and sensor-to-world poses.
- **KITTI** reads `KITTI/.index.txt` and the prepared rectified color frames. Preparation retrieves the corresponding official calibration and synchronized OXTS pose data over the network.
- **DAVIS** reads `DAVIS-2017-trainval-Full-Resolution/DAVIS/JPEGImages/Full-Resolution`. The selected DAVIS and IndoorActionDataset clips use identity poses and estimated intrinsics. Treat their scene geometry as approximate.
- **DynamicReplica** is excluded from the browser catalog. You can open an existing DynamicReplica PLY through **Open PLY**.

Run preparation first, then build the Depth Pro 2 and segmentation results. The default comparison uses the [SmolVLM setup](#discover-text-prompts-with-smolvlm) and the [YOLO-World setup](#prompt-sam21-with-yolo-world-boxes).

```powershell
$python = ".\.venv\Scripts\python.exe"
$env:PYTHONUTF8 = '1'
$env:PYTHONPATH = (Resolve-Path .\.venv\vlm-deps).Path

& $python -B .\prepare_viewer_clips.py --datasets 'F:\Datasets' --collection indoor-action --max-frames 128 --width 960 --output .\outputs\my_indoor_inputs
& $python -B .\build_viewer_clips.py .\outputs\my_indoor_inputs --stride 4 --output .\outputs\my_indoor_depthpro2
```

Preparation writes resized RGB frames, camera poses, and manifests. Set `--max-frames` to cap the clip length. `--width` caps the exported frame width and preserves aspect ratio. Switch to `--collection expanded` to build the larger IRS collection and choose fresh output names.

[build_viewer_clips.py](build_viewer_clips.py) runs Depth Pro 2 in buffered video mode with a 12-frame window and 3-frame overlap. It then writes one merged cloud per scene and segmentation backend. `--stride 4` samples every fourth pixel on both axes. Run the same command with the same stride to resume completed stages after an interruption. Use a fresh output directory when changing the input, text prompts, or stride.

The run stores numeric depth and aligned RGB under `geometry/<dataset>/<scene>/`. Each segmented PLY, mask sequence, and its metadata live under `<backend>/<dataset>/<scene>/`. The run's `validation.json` links those clouds to the viewer. Keep the prepared input folder if you want to retain synchronized RGB or generate MoGe-3 variants later.

### Add MoGe-3 for the same scenes

In a separate PowerShell session opened at the repository root, point MoGe-3 at the completed Depth Pro 2 report.

```powershell
$python = ".\.venv\Scripts\python.exe"
$env:PYTHONUTF8 = '1'
$env:PYTHONPATH = (Resolve-Path .\.venv\moge3-deps).Path

& $python -B .\moge_point_clouds.py .\outputs\my_indoor_depthpro2\validation.json --output .\outputs\my_indoor_moge3
```

[moge_point_clouds.py](moge_point_clouds.py) uses MoGe-3’s native camera-space point map and the saved camera-to-world matrices. It reuses the segmentation masks at the same pixel coordinates, so switching depth models changes the geometry while preserving the segmentation for that backend. You can pass multiple report paths and repeat `--scene 'DATASET/SCENE'` to select specific scenes. `--dataset-root 'DATASET=PATH'` overrides a moved RGB root when regenerating. Restart the viewer after export to pick up the new model variants.

## Use your own video

### Predict video depth and make an RGB/depth preview

[video_depth.py](video_depth.py) uses Depth Pro 2’s temporal inference API. Buffered mode processes groups of frames with overlapping windows. Unbuffered mode is causal and processes the video in order with past context. The default preset is `depthpro2-h`. The `--model` flag also accepts `depthpro2-s`, `depthpro2-b`, and `depthpro2-l`.

```powershell
$python = ".\.venv\Scripts\python.exe"
$env:PYTHONUTF8 = '1'

& $python -B .\video_depth.py .\inputs\clip.mp4 -o .\outputs\clip_depth --mode buffered --window 16 --overlap 4 --png16
```

This creates `clip-depth.mp4` for viewing and `clip-depth/000000.npz` onward for reconstruction. Each NPZ contains `depth` in meters and `focallength_px`. `--png16` also writes quantized inverse-depth preview frames under `clip-depth16/`.

To place the input RGB and the colorized prediction side by side, use the FFmpeg executable bundled with `imageio-ffmpeg`.

```powershell
$ffmpeg = & $python -c "import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())"
& $ffmpeg -i .\inputs\clip.mp4 -i .\outputs\clip_depth\clip-depth.mp4 -filter_complex "[0:v]scale=640:-2,setsar=1[l];[1:v]scale=640:-2,setsar=1[r];[l][r]hstack=inputs=2:shortest=1[v]" -map "[v]" -an -c:v libx264 -pix_fmt yuv420p .\outputs\clip_rgb_depth.mp4
```

The command assumes the preview and RGB have matching frame timing and aspect ratio. For variable-frame-rate input, use the same constant-frame-rate source for both inference and the comparison.

### Reconstruct one cloud for the entire scene

[depth_to_point_cloud.py](depth_to_point_cloud.py) pairs RGB and numeric depth in frame order. Use an RGB video or an ordered image directory and the matching `.npz` or `.npy` depth maps. A calibrated intrinsics file may look like the following. Replace the example matrix and image size with the values for the exported frames.

```json
{
  "intrinsics_px": [[800, 0, 479.5], [0, 800, 269.5], [0, 0, 1]],
  "image_size": [960, 540]
}
```

Supply one 4×4 camera-to-world matrix per frame in `camera_to_world.npy`, with shape `(T, 4, 4)`. The camera coordinate convention is x right, y down, z forward. Depth is measured along the optical z axis. Use meters for pose translation and rescale intrinsics if you resize the RGB and depth frames. The exporter computes `p_camera = Z * K^-1 * [u, v, 1]^T` and applies the corresponding frame pose. For a fixed camera, repeated identity transforms are a reasonable approximation. For a moving camera, provide its pose sequence to align the frames.

```powershell
& $python -B .\depth_to_point_cloud.py --rgb .\inputs\clip.mp4 --depth .\outputs\clip_depth\clip-depth --intrinsics .\inputs\intrinsics.json --poses .\inputs\camera_to_world.npy --stride 4 --output .\outputs\clip_rgb_cloud.ply
```

Without `--poses`, a multiframe sequence exports one PLY per frame to an output directory. A single image can be exported directly to a PLY.

### Segment the video and transfer the labels to 3D

Use the same RGB, depth, intrinsics, and poses. Choose `--backend sam3-smolvlm` for SAM 3.1 with automatic text prompts or `--backend sam2-yolo-world` for SAM2.1 with detector boxes. The standalone script defaults to `sam2-yolo-world`.

A posed [segment_point_cloud.py](segment_point_cloud.py) run writes `scene.ply`, `objects.json`, `frame_offsets.json`, and `masks/*.npz`. Each mask stores a pixel grid under `instance_id`. Zero denotes background or an unlabeled pixel. Use `--colors rgb` to retain the original RGB as the PLY vertex colors while keeping its instance IDs.

### Discover text prompts with SmolVLM

Choose `sam3-smolvlm` to describe the clip with SmolVLM-256M-Instruct, then find and track the named objects using SAM 3.1's video text prompts. SmolVLM reads five evenly spaced RGB frames by default. Names are ranked by how often they appear in the samples. The backend filters common background terms and takes up to six object names by default. SAM 3.1 runs a full video session for each selected name and merges strongly overlapping tracks. The clip still exports with unlabeled points if no usable names are found. [SmolVLM model card](https://huggingface.co/HuggingFaceTB/SmolVLM-256M-Instruct) · [SAM3](https://github.com/facebookresearch/sam3)

```powershell
$python = ".\.venv\Scripts\python.exe"
& $python -m pip install --target .\.venv\vlm-deps 'transformers==5.24.1'
$env:PYTHONPATH = (Resolve-Path .\.venv\vlm-deps).Path

& $python -B .\segment_point_cloud.py --backend sam3-smolvlm --rgb .\inputs\clip.mp4 --depth .\outputs\clip_depth\clip-depth --intrinsics .\inputs\intrinsics.json --poses .\inputs\camera_to_world.npy --stride 4 --output .\outputs\clip_sam3_smolvlm
```

Use `--vlm-samples` to inspect more RGB frames and `--sam3-max-prompts` to change the number of names sent to SAM 3.1. Each additional name adds a full-clip SAM 3.1 pass. The run writes the sampled responses and selected names to `prompt_discovery.json`. Pass `--reuse-prompts` with a report from the same clip to skip SmolVLM inference. Use a fresh output directory when changing the prompt selection.

```powershell
& $python -B .\build_viewer_clips.py .\outputs\expanded_scene_inputs --scene 'IRS/ArchvizKitchen_T1' --backend sam3-smolvlm --sam3-max-prompts 6 --output .\outputs\expanded_scene_depthpro2
```

The builder reuses Depth Pro 2 geometry and any saved SAM2.1 + YOLO-World prompt discovery for the scene. The **SAM 3.1 + SmolVLM** option appears after you restart the viewer. For more control over the concept list, [sam3_auto_prompts.py](sam3_auto_prompts.py) accepts a local VLM checkpoint with `--model`, repeated `--exclude-concept` options, and a separate `--max-prompts` limit. Its output appears as a separate viewer example.

### Prompt SAM2.1 with YOLO-World boxes

The `sam2-yolo-world` backend gives the names from SmolVLM to YOLO-World as its clip vocabulary. ByteTrack links the boxes over time. SAM2.1 propagates masks through 16 new frames per window and carries masks through the one-frame overlap. Use the same `--vlm-samples` and `--reuse-prompts` options to control discovery. YOLO-World uses CLIP to encode the supplied text. [Ultralytics YOLO-World](https://docs.ultralytics.com/models/yolo-world/) · [SAM2.1 video inference](https://github.com/facebookresearch/sam2) · [Ultralytics CLIP fork](https://github.com/ultralytics/CLIP) · [ByteTrack](https://github.com/FoundationVision/ByteTrack)

```powershell
& $python -m pip install 'git+https://github.com/ultralytics/CLIP.git@7ffa84b3bfa40c42ecc1c77147a855e69cb2dd40'
& $python -B .\segment_point_cloud.py --backend sam2-yolo-world --rgb .\inputs\clip.mp4 --depth .\outputs\clip_depth\clip-depth --intrinsics .\inputs\intrinsics.json --poses .\inputs\camera_to_world.npy --stride 4 --output .\outputs\clip_yolo_world
```

#### IRS kitchen comparison

The original run sampled five RGB frames from the 80-frame `IRS/ArchvizKitchen_T1` clip with SmolVLM and sent eight concepts to SAM3. The cached run reused the prompt log and tracked `table`, `counter`, `chairs`, `window`, `books`, and `bowl`. Its 11 tracks matched the original run’s count for those categories. The original also had six wall tracks, and the printer proposal produced no track.

Both PLYs contain the same 2,553,549 point coordinates in the same order. Across the 80 frames, 99.96% of pixels given a non-wall label in either run agreed on their category. The cached export took 3 min 11 s with SAM3 batch size 2 while the GPU was shared.

| Saved scene | Local run directory |
| --- | --- |
| `ArchvizKitchen_T1 (automatic prompts)` | `outputs/irs_kitchen_sam3_auto/` |
| `ArchvizKitchen_T1 (cached six prompts)` | `outputs/irs_kitchen_sam3_cached_six/` |

These runs are local outputs and are ignored by Git. If they are present, start the viewer with `& $python -B .\view_point_clouds.py --port 8768`, or select either scene by name in your running viewer. The links below use port 8768. [Cached six prompts](http://127.0.0.1:8768/?depth_model=depth-pro-2&backend=sam3-smolvlm&scene=IRS%2FArchvizKitchen_T1%20%28cached%20six%20prompts%29) · [Original eight prompts](http://127.0.0.1:8768/?depth_model=depth-pro-2&backend=sam3-smolvlm&scene=IRS%2FArchvizKitchen_T1%20%28automatic%20prompts%29)

In a separate benchmark on the RTX 5070 Ti, the SAM3 runs used batch size 4 and reused the saved Depth Pro 2 geometry. SAM3 times include writing the masks and PLY. VRAM figures are PyTorch peak reserved memory. SmolVLM released its allocations before SAM3 started, so the two stages use GPU memory sequentially.

| Benchmark stage | Time | Peak VRAM |
| --- | ---: | ---: |
| SmolVLM prompt discovery on five RGB frames | 5.8 s | 0.95 GiB |
| SAM3 with eight concepts | 140.3 s | 9.60 GiB |
| SAM3 with six cached concepts | 110.4 s | 9.29 GiB |

### Prepare a custom scene for both model switches

To use the same batch pipeline as the supported datasets, make a prepared input folder with the following layout.

```text
my_custom_inputs/
  clips.json
  Custom/Room01/
    intrinsics.json
    camera_to_world.npy
    source_frames.json
    frames/
      000000/image.jpg
      000001/image.jpg
      000002/image.jpg
```

`clips.json` is an array with one record per clip.

```json
[
  {
    "dataset": "Custom",
    "scene": "Room01",
    "fps": 16,
    "frames": 3,
    "image_size": [960, 540],
    "pose_source": "Calibrated capture",
    "intrinsics_source": "Calibrated capture"
  }
]
```

In `source_frames.json`, use an absolute `root` and an ordered list of frame directories relative to it. Update the sample path for your checkout.

```json
{
  "root": "C:/Project/VSPCB/outputs/my_custom_inputs",
  "frames": [
    "Custom/Room01/frames/000000",
    "Custom/Room01/frames/000001",
    "Custom/Room01/frames/000002"
  ]
}
```

All images must be the same size. Provide a single intrinsics matrix for the batch clip or omit `intrinsics.json` to use Depth Pro 2’s focal-length estimate and a centered principal point. Supply the pose array either way. Use this input folder with `build_viewer_clips.py`, then use the resulting report with `moge_point_clouds.py` to add the second geometry model.

### Register an existing segmented PLY

A batch export writes its viewer report automatically. To register a standalone segmentation run, create `outputs/<run>/validation.json` beside the result and restart the server. The example below represents a three-frame run.

```json
{
  "depth_model": "depth-pro-2",
  "scenes": [
    {
      "dataset": "Custom",
      "scene": "Room01",
      "backend": "sam3-smolvlm",
      "vocabulary": ["person"],
      "cloud": "scene.ply",
      "frames": 3,
      "vertices": 6600,
      "fps": 16,
      "cloud_frame_vertex_offsets": [0, 2200, 4500, 6600]
    }
  ]
}
```

The `cloud` path is relative to the report and must stay inside its directory. Supported identifiers are `depth-pro-2` and `moge-3` for geometry and `sam2-yolo-world` and `sam3-smolvlm` for segmentation. Set `cloud_frame_vertex_offsets` to the cumulative vertex offsets from the run’s `frame_offsets.json`. There must be one more offset than frames. The last offset equals the number of vertices in the PLY. Add `source_frames.json` beside the PLY with one JPEG directory per frame to enable synchronized RGB. `objects.json` supplies instance names, and `camera_to_world.npy` provides viewing hints. To reuse the run with MoGe-3, also keep the masks, intrinsics, and poses together with the cloud.

## Troubleshooting

| Symptom | What to check |
| --- | --- |
| The viewer opens but a run or model is missing | Check `outputs/<run>/validation.json`, its model identifiers, and the PLY path. Restart the server after changes. |
| The cloud loads but there is no RGB or timeline | Check the frame offsets, then verify that the RGB manifest has the same number of frames as the report and points to existing `image.jpg` files. |
| The scene appears smeared or misaligned | Try one timeline frame. If that frame looks correct, check pose order, camera-to-world convention, pose units, and moving objects in the all-frames view. |
| Depth or segmentation runs out of GPU memory | Try `--window 8 --overlap 2` or a smaller Depth Pro 2 preset in the standalone command. For a dataset export, reduce `--width` or `--max-frames`. For standalone SAM3, reduce `--sam3-batch-size`. For MoGe-3, reduce `--resolution-level` or `--refine-steps`. |
| MoGe-3 reports a Triton pointer bitcast error | Run it in the shell with `.venv\moge3-deps` on `PYTHONPATH` as shown above. |
| The console raises `UnicodeEncodeError` | Set `$env:PYTHONUTF8 = '1'` before running the Python command. |
| The viewer reports a WebGL error | Use a browser with WebGL2 and hardware acceleration enabled. |
| There are too many points to navigate smoothly | Reduce **Detail** in the viewer or increase `--stride` when exporting a new run. |

Every entry-point script accepts `--help` for its full set of options.
