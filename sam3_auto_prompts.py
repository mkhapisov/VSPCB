"""Discover object concepts in saved RGB frames and export a SAM3 point cloud."""

from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Iterable
import gc
import json
from pathlib import Path
import re
from shutil import copyfile
from tempfile import TemporaryDirectory

from PIL import Image

from depth_to_point_cloud import IMAGE_SUFFIXES, ordered_files
from segment_point_cloud import CHECKPOINTS, SAM3_SMOLVLM_BACKEND, SEGMENTATION_BACKENDS, export


DEFAULT_MODEL = "HuggingFaceTB/SmolVLM-256M-Instruct"
LOCAL_MODEL = CHECKPOINTS / "smolvlm-256m"
DISCOVERY_PROMPT = "What objects are visible in this image? List them separated by commas."


def parse_concepts(response: str) -> list[str]:
    start = response.find("[")
    end = response.rfind("]")
    if start >= 0 and end > start:
        concepts = json.loads(response[start:end + 1])
        if not isinstance(concepts, list) or not all(isinstance(item, str) for item in concepts):
            raise ValueError("The vision-language model returned an invalid concept list.")
    else:
        concepts = re.split(r",|\n|\band\b", response, flags=re.IGNORECASE)
    result = []
    for concept in concepts:
        name = " ".join(concept.casefold().strip(" -.*:\"`\t\r\n").split())
        name = re.sub(r"^(?:the image (?:shows|contains) |there (?:is|are) )?(?:a |an |the )?", "", name)
        name = re.sub(r" in (?:the|this) (?:image|picture)$", "", name)
        if len(name.split()) <= 5 and re.fullmatch(r"[a-z][a-z0-9 '-]{0,55}", name):
            result.append(name)
    return list(dict.fromkeys(result))


def load_discovery_model(model_id: str, device):
    import torch
    from transformers import AutoModelForMultimodalLM, AutoProcessor

    dtype = torch.float32
    if device.type == "cuda":
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    print(f"Loading {model_id} for prompt discovery.", flush=True)
    processor = AutoProcessor.from_pretrained(model_id)
    model = AutoModelForMultimodalLM.from_pretrained(model_id, dtype=dtype).to(device).eval()
    return model, processor


def sample_frame_indices(frame_count: int, samples: int) -> list[int]:
    count = min(samples, frame_count)
    return [round(i * (frame_count - 1) / max(count - 1, 1)) for i in range(count)]


def discover_concepts(images: list[Path], args: argparse.Namespace, loaded=None, allow_empty: bool = False) -> dict:
    import torch

    device = torch.device(args.device)
    if loaded is None and (device.type != "cuda" or not torch.cuda.is_available()):
        raise ValueError("The SAM3 experiment requires a CUDA device.")

    def samples():
        for index in sample_frame_indices(len(images), args.samples):
            with Image.open(images[index]) as original:
                image = original.convert("RGB")
            yield index, image

    return discover_frame_concepts(samples(), args, loaded, allow_empty)


def discover_frame_concepts(
    samples: Iterable[tuple[int, Image.Image]], args: argparse.Namespace, loaded=None, allow_empty: bool = False
) -> dict:
    import torch

    device = torch.device(args.device)
    model, processor = loaded if loaded is not None else load_discovery_model(args.model, device)
    observations = []
    frequencies = Counter()
    with torch.inference_mode():
        for index, image in samples:
            image.thumbnail((700, 700), Image.Resampling.LANCZOS)
            messages = [{"role": "user", "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": DISCOVERY_PROMPT},
            ]}]
            inputs = processor.apply_chat_template(
                messages, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt"
            ).to(device)
            inputs.pop("token_type_ids", None)
            generated = model.generate(**inputs, max_new_tokens=256, do_sample=False)
            response = processor.decode(generated[0, inputs.input_ids.shape[1]:], skip_special_tokens=True)
            observation = {"frame": index, "response": response}
            try:
                concepts = parse_concepts(response)
                if not concepts:
                    raise ValueError("The vision-language model did not return object names.")
            except ValueError as error:
                print(f"Frame {index}: {error} Response: {response[:300]!r}", flush=True)
                observation["error"] = str(error)
            else:
                observation["concepts"] = concepts
                frequencies.update(concepts)
                print(f"Frame {index}: {', '.join(concepts)}", flush=True)
            observations.append(observation)
    if not frequencies and not allow_empty:
        raise ValueError("Prompt discovery produced no valid concepts.")
    return {
        "model": args.model,
        "discovery_prompt": DISCOVERY_PROMPT,
        "sampled_frames": observations,
        "concept_frequencies": dict(frequencies.most_common()),
    }


def select_concepts(discovery: dict, max_prompts: int, excluded: set[str]) -> list[str]:
    frequencies = discovery.get("concept_frequencies")
    if not isinstance(frequencies, dict) or any(
        not name.strip() or type(count) is not int or count < 1 for name, count in frequencies.items()
    ):
        raise ValueError("The prompt report must contain positive concept frequencies.")
    ranked = sorted(frequencies, key=frequencies.__getitem__, reverse=True)
    concepts = [name for name in ranked if name.casefold() not in excluded][:max_prompts]
    if not concepts:
        raise ValueError("No concepts remain after filtering the prompt report.")
    return concepts


def run(args: argparse.Namespace) -> None:
    import torch

    report = json.loads(args.report.read_text(encoding="utf-8"))
    if report.get("depth_model") != "depth-pro-2":
        raise ValueError("Use a Depth Pro 2 validation.json from build_viewer_clips.py.")
    row = next((row for row in report["scenes"] if row.get("backend") in SEGMENTATION_BACKENDS
                and f"{row['dataset']}/{row['scene']}" == args.scene), None)
    if row is None:
        raise ValueError(f"No supported result for {args.scene!r} in the input report.")
    run_dir = args.report.resolve().parent
    dataset, scene = row["dataset"], row["scene"]
    original = (run_dir / row["cloud"]).resolve().parent
    geometry = (run_dir / "geometry" / dataset / scene).resolve()
    if not original.is_relative_to(run_dir) or not geometry.is_relative_to(run_dir / "geometry"):
        raise ValueError("The selected scene paths must be inside the input run.")
    rgb = geometry / "rgb"
    poses = original / "camera_to_world.npy"
    intrinsics = geometry / "intrinsics.json"
    frame_manifest = original / "source_frames.json"
    checkpoint = CHECKPOINTS / "sam3" / "sam3.1_multiplex.pt"
    images = ordered_files(rgb, IMAGE_SUFFIXES)
    if len(images) != row["frames"]:
        raise ValueError("The saved RGB frame count differs from the report.")
    for path in (poses, intrinsics, frame_manifest, checkpoint):
        if not path.is_file():
            raise ValueError(f"Missing scene input {path}.")

    if args.reuse_prompts is None:
        discovery = discover_concepts(images, args)
        gc.collect()
        torch.cuda.empty_cache()
    else:
        discovery = json.loads(args.reuse_prompts.read_text(encoding="utf-8"))
        if not isinstance(discovery, dict):
            raise ValueError("The cached prompt report must be a JSON object.")
        discovery["reused_from"] = str(args.reuse_prompts.resolve())
        print(f"Using cached prompts from {args.reuse_prompts}.", flush=True)
    excluded = {" ".join(concept.casefold().split()) for concept in args.exclude_concept}
    concepts = select_concepts(discovery, args.max_prompts, excluded)
    discovery["selected_concepts"] = concepts
    discovery["excluded_concepts"] = sorted(excluded)
    print(f"Selected {len(concepts)} concepts: {', '.join(concepts)}", flush=True)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".sam3-auto-", dir=args.output.parent) as temporary:
        staging = Path(temporary) / "trial"
        stride = args.stride if args.stride is not None else report.get("point_stride_px", 4)
        vertices, instances = export(argparse.Namespace(
            rgb=rgb, depth=geometry / "depth", intrinsics=intrinsics, poses=poses, output=staging,
            backend=SAM3_SMOLVLM_BACKEND, device=args.device,
            sam3_checkpoint=checkpoint,
            sam3_max_objects=16, sam3_batch_size=args.sam3_batch_size,
            colors="instance", stride=stride, min_depth=0, max_depth=float("inf"),
        ), discovery=discovery)
        for path in (intrinsics, poses, frame_manifest):
            copyfile(path, staging / path.name)
        offsets = json.loads((staging / "frame_offsets.json").read_text(encoding="utf-8"))
        title = f"{scene} (automatic prompts)"
        result = {
            "depth_model": "depth-pro-2",
            "point_stride_px": stride,
            "source_scene": args.scene,
            "prompt_discovery": "prompt_discovery.json",
            "scenes": [{
                **row, "scene": title, "cloud": "scene.ply", "vertices": vertices,
                "backend": SAM3_SMOLVLM_BACKEND, "vocabulary": concepts,
                "cloud_frame_vertex_offsets": offsets,
            }],
        }
        (staging / "validation.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        staging.rename(args.output)
    print(f"Saved {dataset}/{title}: {vertices:,} points, {instances} instance records.", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path, help="Depth Pro 2 validation.json from build_viewer_clips.py.")
    parser.add_argument("--scene", required=True, metavar="DATASET/SCENE")
    parser.add_argument("--output", "-o", required=True, type=Path, help="New run folder under outputs/.")
    model = str(LOCAL_MODEL) if (LOCAL_MODEL / "model.safetensors").is_file() else DEFAULT_MODEL
    parser.add_argument("--model", default=model, help="Vision-language model ID or local checkpoint folder.")
    parser.add_argument("--samples", type=int, default=5, help="Number of RGB frames sampled across the clip.")
    parser.add_argument("--max-prompts", type=int, default=8, help="Maximum concepts, ranked by sample frequency.")
    parser.add_argument("--reuse-prompts", type=Path, help="Read a previous prompt_discovery.json and skip the VLM.")
    parser.add_argument("--exclude-concept", action="append", default=[], metavar="NAME",
                        help="Omit an exact concept name after discovery. Can be repeated.")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--stride", type=int, help="Defaults to the stride in the source report.")
    parser.add_argument("--sam3-batch-size", type=int, default=4)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output directory.")
    if min(args.samples, args.max_prompts, args.sam3_batch_size) < 1 or (args.stride is not None and args.stride < 1):
        parser.error("Samples, prompt cap, stride, and batch size must be positive.")
    try:
        run(args)
    except (ImportError, OSError, RuntimeError, ValueError) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")


if __name__ == "__main__":
    main()
