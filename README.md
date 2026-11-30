# VSPCB

VSPCB turns RGB video into a segmented 3D point cloud for an entire scene. It predicts geometry for each frame, places the points in a shared coordinate system using camera poses, and transfers pixel-level instance masks to the corresponding 3D points. The local browser viewer lets you compare depth and segmentation models, inspect individual instances, and scrub through the source video alongside its points.

| Stage | Models and data |
| --- | --- |
| Geometry | **Depth Pro 2** is the viewer default. It predicts metric depth in video mode, then the pipeline back-projects depth using the camera intrinsics. **MoGe-3** supplies camera-space XYZ directly. The exporter uses those predicted points and applies the scene poses. |
| Segmentation | **SAM3** is the viewer default and uses the SAM 3.1 video checkpoint with a text concept per scene. **SAM2 + YOLO26** uses YOLO26 detection boxes to prompt SAM 2.1 and propagates the masks across frames. The dataset workflow uses YOLO26 proposals exclusively. |
| Scene export | A binary PLY stores the combined scene with per-vertex color and instance IDs. Metadata records the point range and source RGB image for each frame. |

SAM3 searches for the scene’s text concept, such as `person`, `chair`, or `shelf`. The YOLO26 route detects objects from the classes supported by its weights. Visible objects can remain unlabeled in either mode. A merged cloud accumulates observations across time, so moving people and objects may appear along their paths. Use the timeline to inspect their position in one frame.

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
| **Instance**, **Hide unlabeled points** | Isolate a tracked instance or hide points whose instance ID is zero. |
| **Detail**, **Point size** | Change the display density or size of the points. **Full cloud** uses all exported points. |
| Mouse and keyboard | Drag to orbit. Right-drag or Shift-drag to pan. Scroll to zoom. Use the arrow keys to orbit, **+** or **−** to zoom, and **Home** to reset. |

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

Put the weights in the paths below relative to the repository root. If the two local Depth Pro 2 files are absent, its loader uses the Apple download URLs. The scene builder runs both segmentation backends and expects their local checkpoints.

| Model | Local checkpoint | Upstream source |
| --- | --- | --- |
| Depth Pro 2 H+ | `checkpoints/depthpro2-h-eivtm5w7m5.pt` | [Apple Depth Pro 2](https://github.com/apple-aiml-research/ml-depth-pro-2) |
| Depth Pro 2 focal-length head | `checkpoints/depthpro2-fov-ew55zg4kq7.pt` | [Apple Depth Pro 2](https://github.com/apple-aiml-research/ml-depth-pro-2) |
| YOLO26 Detect | `checkpoints/yolo26n.pt` | [Ultralytics YOLO26 weights](https://docs.ultralytics.com/models/yolo26/) |
| SAM 2.1 Hiera Large | `checkpoints/sam2.1_hiera_large.pt` | [Meta checkpoint download script](https://github.com/facebookresearch/sam2/blob/main/checkpoints/download_ckpts.sh) |
| SAM 3.1 Multiplex | `checkpoints/sam3/sam3.1_multiplex.pt` | [Meta SAM 3.1](https://huggingface.co/facebook/sam3.1). Request access and sign in to download the file. |
| MoGe-3 ViT-G | `checkpoints/moge3_vitg.pt` | Download `model.pt` and save it under the local name. [MoGe-3 ViT-G files](https://huggingface.co/Ruicheng/moge-3-vitg/tree/main) |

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
| `indoor-action` | Two fixed-view clips from `F:\Datasets\IndoorActionDataset-video`, one showing walking and one showing cleaning. |

- **IRS** expects the prepared `IRS` image folders and split lists. It reads pixel intrinsics from the metadata and estimates poses using RGB features, the prepared metric depth, and perspective-n-point registration. The exported geometry comes from the selected depth model.
- **DDAD** reads the prepared `DDAD/clips.jsonl` and frame metadata, including camera intrinsics and sensor-to-world poses.
- **KITTI** reads `KITTI/.index.txt` and the prepared rectified color frames. Preparation retrieves the corresponding official calibration and synchronized OXTS pose data over the network.
- **DAVIS** reads `DAVIS-2017-trainval-Full-Resolution/DAVIS/JPEGImages/Full-Resolution`. The selected DAVIS and IndoorActionDataset clips use identity poses and estimated intrinsics. Treat their scene geometry as approximate.
- **DynamicReplica** is excluded from the browser catalog. You can open an existing DynamicReplica PLY through **Open PLY**.

Run preparation first, then build the Depth Pro 2 and segmentation results.

```powershell
$python = ".\.venv\Scripts\python.exe"
$env:PYTHONUTF8 = '1'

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

Use the same RGB, depth, intrinsics, and poses. For SAM3, choose a text concept present in the video. The standalone script defaults to SAM2 + YOLO26. Use `--backend sam2-yolo26 --auto-masks 0` to limit the prompts to YOLO26 detections.

```powershell
& $python -B .\segment_point_cloud.py --rgb .\inputs\clip.mp4 --depth .\outputs\clip_depth\clip-depth --intrinsics .\inputs\intrinsics.json --poses .\inputs\camera_to_world.npy --backend sam3 --prompt person --stride 4 --output .\outputs\clip_sam3
```

A posed [segment_point_cloud.py](segment_point_cloud.py) run writes `scene.ply`, `objects.json`, `frame_offsets.json`, and `masks/*.npz`. Each mask stores a pixel grid under `instance_id`. Zero denotes background or an unlabeled pixel. Use `--colors rgb` to retain the original RGB as the PLY vertex colors while keeping its instance IDs.

### Discover SAM3 prompts from RGB

[sam3_auto_prompts.py](sam3_auto_prompts.py) samples RGB frames across a saved Depth Pro 2 clip and asks a local vision-language model to name visible objects. It ranks the concepts by how often they appear in the samples, tracks each selected concept with SAM3, and merges tracks that strongly overlap across frames. Where different objects overlap, the earlier concept keeps the shared pixels. The model can miss or misname objects, especially small ones and objects visible briefly. [Default SmolVLM model](https://huggingface.co/HuggingFaceTB/SmolVLM-256M-Instruct)

To try it on the saved IRS kitchen clip, install the optional Transformers dependency into a separate directory and run the experiment from the repository root.

```powershell
$python = ".\.venv\Scripts\python.exe"
$env:PYTHONUTF8 = '1'
& $python -m pip install --target .\.venv\vlm-deps "transformers==5.24.1"
$env:PYTHONPATH = (Resolve-Path .\.venv\vlm-deps).Path

& $python -B .\sam3_auto_prompts.py .\outputs\expanded_scene_depthpro2\validation.json --scene 'IRS/ArchvizKitchen_T1' --output .\outputs\my_sam3_auto_trial
```

The script uses the local checkpoint under `checkpoints/smolvlm-256m` if present and downloads the default model on first use otherwise. Use `--model` to select a different checkpoint, `--samples` to inspect more RGB frames, and `--max-prompts` to adjust the number of SAM3 passes. Each run saves the per-frame model responses and selected concepts in `prompt_discovery.json` and appears in the viewer as a scene with the suffix **(automatic prompts)**. Restart the local server to load it.

After the first run, pass `--reuse-prompts` to load a saved discovery report and skip the VLM entirely. This path uses the existing SAM3 environment and works without the optional Transformers dependency. Repeat `--exclude-concept` to omit specific names, use `--max-prompts` to cap the number of full-clip SAM3 passes, and adjust `--sam3-batch-size` for available VRAM. The following example keeps six concepts and skips the wall and printer proposals.

```powershell
& $python -B .\sam3_auto_prompts.py .\outputs\expanded_scene_depthpro2\validation.json --scene 'IRS/ArchvizKitchen_T1' --reuse-prompts .\outputs\my_sam3_auto_trial\prompt_discovery.json --exclude-concept wall --exclude-concept printer --max-prompts 6 --sam3-batch-size 2 --output .\outputs\my_sam3_filtered_trial
```

To display multiple SAM3 exports of the same source clip, give each run a distinct `scenes[0].scene` value in its `validation.json` and restart the viewer. The saved comparison below uses this approach.

#### IRS kitchen comparison

The original run sampled five RGB frames from the 80-frame `IRS/ArchvizKitchen_T1` clip with SmolVLM and sent eight concepts to SAM3. The cached run reused the prompt log and tracked `table`, `counter`, `chairs`, `window`, `books`, and `bowl`. Its 11 tracks matched the original run’s count for those categories. The original also had six wall tracks, and the printer proposal produced no track.

Both PLYs contain the same 2,553,549 point coordinates in the same order. Across the 80 frames, 99.96% of pixels given a non-wall label in either run agreed on their category. The cached export took 3 min 11 s with SAM3 batch size 2 while the GPU was shared.

| Saved scene | Local run directory |
| --- | --- |
| `ArchvizKitchen_T1 (automatic prompts)` | `outputs/irs_kitchen_sam3_auto/` |
| `ArchvizKitchen_T1 (cached six prompts)` | `outputs/irs_kitchen_sam3_cached_six/` |

These runs are local outputs and are ignored by Git. If they are present, start the viewer with `& $python -B .\view_point_clouds.py --port 8768`, or select either scene by name in your running viewer. The links below use port 8768. [Cached six prompts](http://127.0.0.1:8768/?depth_model=depth-pro-2&backend=sam3&scene=IRS%2FArchvizKitchen_T1%20%28cached%20six%20prompts%29) · [Original eight prompts](http://127.0.0.1:8768/?depth_model=depth-pro-2&backend=sam3&scene=IRS%2FArchvizKitchen_T1%20%28automatic%20prompts%29)

In a separate benchmark on the RTX 5070 Ti, the SAM3 runs used batch size 4 and reused the saved Depth Pro 2 geometry. SAM3 times include writing the masks and PLY. VRAM figures are PyTorch peak reserved memory. SmolVLM released its allocations before SAM3 started, so the two stages use GPU memory sequentially.

| Benchmark stage | Time | Peak VRAM |
| --- | ---: | ---: |
| SmolVLM prompt discovery on five RGB frames | 5.8 s | 0.95 GiB |
| SAM3 with one concept | 32.4 s | 9.41 GiB |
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
    "prompt": "person",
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
      "backend": "sam3",
      "sam3_concept": "person",
      "cloud": "scene.ply",
      "frames": 3,
      "vertices": 6600,
      "fps": 16,
      "cloud_frame_vertex_offsets": [0, 2200, 4500, 6600]
    }
  ]
}
```

The `cloud` path is relative to the report and must stay inside its directory. Supported identifiers are `depth-pro-2` and `moge-3` for geometry and `sam3` and `sam2-yolo26` for segmentation. Set `cloud_frame_vertex_offsets` to the cumulative vertex offsets from the run’s `frame_offsets.json`. There must be one more offset than frames. The last offset equals the number of vertices in the PLY. Add `source_frames.json` beside the PLY with one JPEG directory per frame to enable synchronized RGB. `objects.json` supplies instance names, and `camera_to_world.npy` provides viewing hints. To reuse the run with MoGe-3, also keep the masks, intrinsics, and poses together with the cloud.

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
