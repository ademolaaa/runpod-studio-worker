"""
RunPod Serverless GPU Worker — MuseTalk 1.5 Native 1080p Lip-Sync
==================================================================
Runs inside /workspace/MuseTalk on RunPod RTX 4090 / A10G / L4 GPUs.
- Keeps MuseTalk 1.5 UNet (FP16), SD-VAE (FP16), Whisper-Tiny, DWPose,
  and BiSeNet FaceParsing warm in GPU VRAM between requests.
- Caches preprocessed base presenter video materials (frames, face boxes,
  jaw blending masks, SD-VAE latents) both on disk (/tmp/avatar_cache)
  and in RAM for instant 25-30+ fps multi-chunk sermon throughput.
- Pipes rendered 1080p frames directly into FFmpeg stdin -> H.264 MP4
  (zero per-frame PNG writes) and streams the finished chunk directly to
  callback_upload_url or falls back to safe video_base64 (< 18 MB).
"""

import os
import sys
import glob
import time
import json
import uuid
import math
import shutil
import base64
import hashlib
import threading
import subprocess
from typing import Dict, Any, Optional, Tuple, List

import requests

MUSETALK_DIR = os.environ.get("MUSETALK_DIR", "/workspace/MuseTalk")
if os.path.isdir(MUSETALK_DIR) and os.getcwd() != MUSETALK_DIR:
    os.chdir(MUSETALK_DIR)
if MUSETALK_DIR not in sys.path:
    sys.path.insert(0, MUSETALK_DIR)

AVATAR_CACHE_ROOT = "/tmp/avatar_cache"
JOB_SCRATCH_ROOT = "/tmp/musetalk_jobs"
os.makedirs(AVATAR_CACHE_ROOT, exist_ok=True)
os.makedirs(JOB_SCRATCH_ROOT, exist_ok=True)

_MODELS = None
_MODELS_LOCK = threading.Lock()
_AVATAR_MEM_CACHE: Dict[str, Dict[str, Any]] = {}
_AVATAR_LOCKS: Dict[str, threading.Lock] = {}
_AVATAR_LOCK_GUARD = threading.Lock()


def _get_avatar_lock(key: str) -> threading.Lock:
    with _AVATAR_LOCK_GUARD:
        if key not in _AVATAR_LOCKS:
            _AVATAR_LOCKS[key] = threading.Lock()
        return _AVATAR_LOCKS[key]


def _load_models():
    """Lazily initializes and caches MuseTalk 1.5 models once per worker lifetime."""
    global _MODELS
    if _MODELS is not None:
        return _MODELS

    with _MODELS_LOCK:
        if _MODELS is not None:
            return _MODELS

        os.chdir(MUSETALK_DIR)
        import torch
        from transformers import WhisperModel
        from musetalk.utils.utils import load_all_model, datagen
        from musetalk.utils.preprocessing import get_landmark_and_bbox, read_imgs, coord_placeholder
        from musetalk.utils.blending import get_image_prepare_material, get_image_blending
        from musetalk.utils.audio_processor import AudioProcessor
        from musetalk.utils.face_parsing import FaceParsing

        t0 = time.time()
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        use_fp16 = torch.cuda.is_available()

        vae, unet, pe = load_all_model(
            unet_model_path="./models/musetalkV15/unet.pth",
            vae_type="sd-vae",
            unet_config="./models/musetalkV15/musetalk.json",
            device=device,
        )

        if use_fp16:
            pe = pe.half().to(device)
            vae.vae = vae.vae.half().to(device)
            unet.model = unet.model.half().to(device)
        else:
            pe = pe.to(device)
            vae.vae = vae.vae.to(device)
            unet.model = unet.model.to(device)

        unet.model.eval()
        vae.vae.eval()
        weight_dtype = unet.model.dtype

        audio_processor = AudioProcessor(feature_extractor_path="./models/whisper")
        whisper = WhisperModel.from_pretrained("./models/whisper")
        whisper = whisper.to(device=device, dtype=weight_dtype).eval()
        whisper.requires_grad_(False)

        fp = FaceParsing(left_cheek_width=90, right_cheek_width=90)

        _MODELS = {
            "torch": torch,
            "device": device,
            "use_fp16": use_fp16,
            "weight_dtype": weight_dtype,
            "timesteps": torch.tensor([0], device=device),
            "vae": vae,
            "unet": unet,
            "pe": pe,
            "audio_processor": audio_processor,
            "whisper": whisper,
            "fp": fp,
            "datagen": datagen,
            "get_landmark_and_bbox": get_landmark_and_bbox,
            "read_imgs": read_imgs,
            "coord_placeholder": coord_placeholder,
            "get_image_prepare_material": get_image_prepare_material,
            "get_image_blending": get_image_blending,
        }
        print(f"[MuseTalkWorker] Models loaded in {time.time() - t0:.2f}s on {device} (dtype={weight_dtype})")
        return _MODELS


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            blk = f.read(1048576)
            if not blk:
                break
            h.update(blk)
    return h.hexdigest()


def _download_file(url: str, dst_path: str, timeout: int = 120) -> str:
    last_err = None
    for attempt in range(3):
        try:
            with requests.get(url, stream=True, timeout=timeout) as r:
                r.raise_for_status()
                with open(dst_path, "wb") as f:
                    for chunk in r.iter_content(chunk_size=1048576):
                        if chunk:
                            f.write(chunk)
            return dst_path
        except Exception as exc:
            last_err = exc
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"Failed to download {url}: {last_err}")


def _materialize_input(job_dir: str, url: Optional[str], b64_data: Optional[str], default_name: str) -> str:
    dst = os.path.join(job_dir, default_name)
    if url:
        return _download_file(url, dst)
    if b64_data:
        raw = b64_data.split(",", 1)[1] if "," in b64_data else b64_data
        with open(dst, "wb") as f:
            f.write(base64.b64decode(raw))
        return dst
    raise ValueError(f"Missing input URL or base64 payload for {default_name}")


def _normalize_presenter_clip(raw_video_path: str, normalized_path: str, fps: int = 25, max_seconds: int = 30) -> Tuple[int, int]:
    """
    Normalizes any user base presenter clip (MP4/MOV/WEBM) or single image to a crisp,
    even-dimension <=1080p MP4 @ target fps so Whisper chunks align 1:1 with frames.
    """
    import cv2

    ext = os.path.splitext(raw_video_path)[1].lower()
    is_image = ext in (".jpg", ".jpeg", ".png", ".webp", ".bmp")
    vf = (
        f"fps={int(fps)},"
        "scale='min(1920,iw)':'min(1080,ih)':force_original_aspect_ratio=decrease,"
        "scale=trunc(iw/2)*2:trunc(ih/2)*2"
    )

    if is_image:
        cmd = [
            "ffmpeg", "-y", "-v", "error",
            "-loop", "1", "-t", "5", "-i", raw_video_path,
            "-vf", vf,
            "-c:v", "libx264", "-preset", "fast", "-crf", "16", "-pix_fmt", "yuv420p",
            normalized_path,
        ]
    else:
        cmd = [
            "ffmpeg", "-y", "-v", "error",
            "-i", raw_video_path,
            "-t", str(int(max_seconds)),
            "-an",
            "-vf", vf,
            "-c:v", "libx264", "-preset", "fast", "-crf", "16", "-pix_fmt", "yuv420p",
            normalized_path,
        ]

    subprocess.run(cmd, check=True)
    cap = cv2.VideoCapture(normalized_path)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    if w <= 0 or h <= 0:
        raise RuntimeError("Normalized presenter clip has invalid dimensions")
    return w, h


def _fill_missing_bboxes(coord_list: List[Any], placeholder: Any) -> List[Any]:
    """Carries nearest valid face bounding box if a single frame temporarily fails S3FD detection."""
    valid_indices = [i for i, b in enumerate(coord_list) if tuple(b) != tuple(placeholder)]
    if not valid_indices:
        raise RuntimeError("No human face detected in presenter clip. Use a front/semi-front chest-up clip with unobstructed face.")

    fixed = list(coord_list)
    for i, b in enumerate(fixed):
        if tuple(b) == tuple(placeholder):
            nearest = min(valid_indices, key=lambda v: abs(v - i))
            fixed[i] = list(coord_list[nearest])
    return fixed


def _prepare_or_load_avatar(
    models: Dict[str, Any],
    raw_video_path: str,
    cache_key: str,
    fps: int = 25,
    bbox_shift: int = 0,
    extra_margin: int = 10,
    parsing_mode: str = "jaw",
    ping_pong: bool = True,
) -> Dict[str, Any]:
    """
    Preprocesses and caches presenter base clip materials (frames, face boxes,
    jaw parsing masks, SD-VAE latents) without any interactive terminal prompts.
    """
    import cv2
    import pickle

    torch = models["torch"]
    vae = models["vae"]
    fp = models["fp"]
    get_landmark_and_bbox = models["get_landmark_and_bbox"]
    read_imgs = models["read_imgs"]
    coord_placeholder = models["coord_placeholder"]
    get_image_prepare_material = models["get_image_prepare_material"]

    full_cache_key = f"{cache_key}_fps{fps}_bb{bbox_shift}_m{extra_margin}_{parsing_mode}_{int(ping_pong)}"

    if full_cache_key in _AVATAR_MEM_CACHE:
        return _AVATAR_MEM_CACHE[full_cache_key]

    lock = _get_avatar_lock(full_cache_key)
    with lock:
        if full_cache_key in _AVATAR_MEM_CACHE:
            return _AVATAR_MEM_CACHE[full_cache_key]

        cache_dir = os.path.join(AVATAR_CACHE_ROOT, full_cache_key)
        ready_flag = os.path.join(cache_dir, "READY.json")
        full_imgs_dir = os.path.join(cache_dir, "full_imgs")
        mask_dir = os.path.join(cache_dir, "mask")
        coords_path = os.path.join(cache_dir, "coords.pkl")
        mask_coords_path = os.path.join(cache_dir, "mask_coords.pkl")
        latents_path = os.path.join(cache_dir, "latents.pt")

        if os.path.exists(ready_flag) and os.path.exists(latents_path):
            with open(ready_flag, "r", encoding="utf-8") as f:
                meta = json.load(f)
            input_latent_list_cycle = torch.load(latents_path, map_location="cpu")
            with open(coords_path, "rb") as f:
                coord_list_cycle = pickle.load(f)
            with open(mask_coords_path, "rb") as f:
                mask_coords_list_cycle = pickle.load(f)
            img_paths = sorted(glob.glob(os.path.join(full_imgs_dir, "*.png")))
            mask_paths = sorted(glob.glob(os.path.join(mask_dir, "*.png")))
            frame_list_cycle = read_imgs(img_paths)
            mask_list_cycle = read_imgs(mask_paths)
            payload = {
                "width": meta["width"],
                "height": meta["height"],
                "fps": fps,
                "frame_list_cycle": frame_list_cycle,
                "coord_list_cycle": coord_list_cycle,
                "input_latent_list_cycle": input_latent_list_cycle,
                "mask_list_cycle": mask_list_cycle,
                "mask_coords_list_cycle": mask_coords_list_cycle,
            }
            _AVATAR_MEM_CACHE.clear()  # Keep single active avatar in RAM to protect memory
            _AVATAR_MEM_CACHE[full_cache_key] = payload
            print(f"[MuseTalkWorker] Loaded disk-cached avatar {full_cache_key} ({len(frame_list_cycle)} cycle frames)")
            return payload

        if os.path.exists(cache_dir):
            shutil.rmtree(cache_dir, ignore_errors=True)
        os.makedirs(full_imgs_dir, exist_ok=True)
        os.makedirs(mask_dir, exist_ok=True)

        norm_mp4 = os.path.join(cache_dir, "normalized_base.mp4")
        width, height = _normalize_presenter_clip(raw_video_path, norm_mp4, fps=fps)

        # Extract base frames as PNGs for DWPose landmark detection
        raw_frames_dir = os.path.join(cache_dir, "raw_frames")
        os.makedirs(raw_frames_dir, exist_ok=True)
        cap = cv2.VideoCapture(norm_mp4)
        idx = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            cv2.imwrite(os.path.join(raw_frames_dir, f"{idx:08d}.png"), frame)
            idx += 1
        cap.release()

        if idx == 0:
            raise RuntimeError("No frames extracted from presenter clip")

        input_img_list = sorted(glob.glob(os.path.join(raw_frames_dir, "*.png")))
        coord_list, frame_list = get_landmark_and_bbox(input_img_list, bbox_shift)
        coord_list = _fill_missing_bboxes(coord_list, coord_placeholder)

        input_latent_list = []
        valid_coords = []
        valid_frames = []
        for bbox, frame in zip(coord_list, frame_list):
            x1, y1, x2, y2 = [int(v) for v in bbox]
            y2 = min(y2 + int(extra_margin), frame.shape[0])
            x1 = max(0, x1)
            y1 = max(0, y1)
            x2 = min(frame.shape[1], x2)
            if x2 <= x1 + 8 or y2 <= y1 + 8:
                continue
            valid_coords.append([x1, y1, x2, y2])
            valid_frames.append(frame)
            crop_frame = frame[y1:y2, x1:x2]
            resized_crop_frame = cv2.resize(crop_frame, (256, 256), interpolation=cv2.INTER_LANCZOS4)
            with torch.no_grad():
                latents = vae.get_latents_for_unet(resized_crop_frame)
            input_latent_list.append(latents.detach().cpu())

        shutil.rmtree(raw_frames_dir, ignore_errors=True)

        if not valid_frames:
            raise RuntimeError("Face crop boxes were invalid across all frames.")

        if ping_pong and len(valid_frames) > 2:
            # Avoid duplicating exact turnaround endpoint frames for ultra-smooth ping-pong
            rev_frames = valid_frames[-2:0:-1]
            rev_coords = valid_coords[-2:0:-1]
            rev_latents = input_latent_list[-2:0:-1]
            frame_list_cycle = valid_frames + rev_frames
            coord_list_cycle = valid_coords + rev_coords
            input_latent_list_cycle = input_latent_list + rev_latents
        else:
            frame_list_cycle = valid_frames
            coord_list_cycle = valid_coords
            input_latent_list_cycle = input_latent_list

        mask_coords_list_cycle = []
        mask_list_cycle = []

        for i, frame in enumerate(frame_list_cycle):
            cv2.imwrite(os.path.join(full_imgs_dir, f"{i:08d}.png"), frame)
            bbox = coord_list_cycle[i]
            mask, crop_box = get_image_prepare_material(frame, bbox, fp=fp, mode=parsing_mode)
            cv2.imwrite(os.path.join(mask_dir, f"{i:08d}.png"), mask)
            mask_coords_list_cycle.append(crop_box)
            mask_list_cycle.append(mask)

        with open(mask_coords_path, "wb") as f:
            pickle.dump(mask_coords_list_cycle, f)
        with open(coords_path, "wb") as f:
            pickle.dump(coord_list_cycle, f)
        torch.save(input_latent_list_cycle, latents_path)
        with open(ready_flag, "w", encoding="utf-8") as f:
            json.dump({"width": width, "height": height, "fps": fps, "cycle_len": len(frame_list_cycle)}, f)

        payload = {
            "width": width,
            "height": height,
            "fps": fps,
            "frame_list_cycle": frame_list_cycle,
            "coord_list_cycle": coord_list_cycle,
            "input_latent_list_cycle": input_latent_list_cycle,
            "mask_list_cycle": mask_list_cycle,
            "mask_coords_list_cycle": mask_coords_list_cycle,
        }
        _AVATAR_MEM_CACHE.clear()
        _AVATAR_MEM_CACHE[full_cache_key] = payload
        print(f"[MuseTalkWorker] Prepared & cached avatar {full_cache_key} ({width}x{height}, {len(frame_list_cycle)} cycle frames)")
        return payload


def _normalize_audio_16k(raw_audio_path: str, wav_out_path: str) -> float:
    """Converts incoming MP3/WAV/AAC audio chunk to clean 16kHz mono WAV and returns duration."""
    subprocess.run(
        ["ffmpeg", "-y", "-v", "error", "-i", raw_audio_path, "-ac", "1", "-ar", "16000", wav_out_path],
        check=True,
    )
    import soundfile as sf
    info = sf.info(wav_out_path)
    return float(info.duration)


def handler(job: Dict[str, Any]) -> Dict[str, Any]:
    """RunPod Serverless entrypoint for MuseTalk 1.5 inference."""
    t_start = time.time()
    inp = job.get("input") or {}
    job_id = str(inp.get("job_id") or job.get("id") or f"rp_{uuid.uuid4().hex[:10]}")
    chunk_idx = int(inp.get("chunk_index", 0))

    job_dir = os.path.join(JOB_SCRATCH_ROOT, f"{job_id}_{chunk_idx}_{uuid.uuid4().hex[:6]}")
    os.makedirs(job_dir, exist_ok=True)

    try:
        fps = int(inp.get("fps", 25))
        batch_size = int(inp.get("batch_size", 16))
        bbox_shift = int(inp.get("bbox_shift", 0))
        extra_margin = int(inp.get("extra_margin", 10))
        parsing_mode = str(inp.get("parsing_mode", "jaw"))
        ping_pong = bool(inp.get("ping_pong", True))
        frame_offset = int(inp.get("frame_offset", 0))
        output_crf = int(inp.get("output_crf", 18))

        models = _load_models()
        torch = models["torch"]
        device = models["device"]
        weight_dtype = models["weight_dtype"]
        timesteps = models["timesteps"]
        vae = models["vae"]
        unet = models["unet"]
        pe = models["pe"]
        audio_processor = models["audio_processor"]
        whisper = models["whisper"]
        datagen = models["datagen"]
        get_image_blending = models["get_image_blending"]

        import cv2
        import copy
        import numpy as np

        # 1. Materialize & cache presenter base clip
        raw_vid_path = _materialize_input(
            job_dir,
            inp.get("video_url"),
            inp.get("video_base64"),
            "presenter_input.mp4",
        )
        cache_key = str(inp.get("video_sha256") or _sha256_file(raw_vid_path)[:16])

        t_prep = time.time()
        avatar = _prepare_or_load_avatar(
            models=models,
            raw_video_path=raw_vid_path,
            cache_key=cache_key,
            fps=fps,
            bbox_shift=bbox_shift,
            extra_margin=extra_margin,
            parsing_mode=parsing_mode,
            ping_pong=ping_pong,
        )
        prep_s = time.time() - t_prep

        # 2. Materialize & normalize chunk audio
        raw_aud_path = _materialize_input(
            job_dir,
            inp.get("audio_url"),
            inp.get("audio_base64"),
            "chunk_audio_raw.wav",
        )
        wav_path = os.path.join(job_dir, "chunk_16k.wav")
        audio_dur = _normalize_audio_16k(raw_aud_path, wav_path)
        if audio_dur < 0.08:
            raise RuntimeError(f"Audio chunk too short ({audio_dur:.3f}s)")

        # 3. Extract Whisper audio features
        with torch.no_grad():
            whisper_input_features, librosa_length = audio_processor.get_audio_feature(wav_path, weight_dtype=weight_dtype)
            whisper_chunks = audio_processor.get_whisper_chunk(
                whisper_input_features,
                device,
                weight_dtype,
                whisper,
                librosa_length,
                fps=fps,
                audio_padding_length_left=2,
                audio_padding_length_right=2,
            )

        video_num = len(whisper_chunks)
        if video_num == 0:
            raise RuntimeError("Whisper produced zero video frames for audio chunk")

        width = avatar["width"]
        height = avatar["height"]
        frame_cycle = avatar["frame_list_cycle"]
        coord_cycle = avatar["coord_list_cycle"]
        latent_cycle = avatar["input_latent_list_cycle"]
        mask_cycle = avatar["mask_list_cycle"]
        mask_coord_cycle = avatar["mask_coords_list_cycle"]
        cycle_len = len(frame_cycle)

        # 4. Open FFmpeg rawvideo stdin pipe muxing direct 1080p MP4 with chunk audio
        out_mp4 = os.path.join(job_dir, f"chunk_{chunk_idx:04d}.mp4")
        ffmpeg_cmd = [
            "ffmpeg", "-y", "-v", "error",
            "-f", "rawvideo",
            "-vcodec", "rawvideo",
            "-s", f"{width}x{height}",
            "-pix_fmt", "bgr24",
            "-r", str(fps),
            "-i", "-",
            "-i", wav_path,
            "-c:v", "libx264",
            "-preset", "fast",
            "-crf", str(output_crf),
            "-pix_fmt", "yuv420p",
            "-c:a", "aac",
            "-b:a", "128k",
            "-shortest",
            "-movflags", "+faststart",
            out_mp4,
        ]
        ff_proc = subprocess.Popen(ffmpeg_cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)

        t_inf = time.time()
        frame_idx = 0
        try:
            gen = datagen(whisper_chunks, latent_cycle, batch_size=batch_size, delay_frame=frame_offset, device=device)
            with torch.no_grad():
                for whisper_batch, latent_batch in gen:
                    audio_feature_batch = pe(whisper_batch.to(device=device, dtype=weight_dtype))
                    latent_batch = latent_batch.to(device=device, dtype=weight_dtype)

                    pred_latents = unet.model(
                        latent_batch,
                        timesteps,
                        encoder_hidden_states=audio_feature_batch,
                    ).sample
                    pred_latents = pred_latents.to(device=device, dtype=vae.vae.dtype)
                    recon = vae.decode_latents(pred_latents)

                    for res_frame in recon:
                        if frame_idx >= video_num:
                            break
                        c_idx = (frame_offset + frame_idx) % cycle_len
                        bbox = coord_cycle[c_idx]
                        ori_frame = copy.deepcopy(frame_cycle[c_idx])
                        x1, y1, x2, y2 = bbox
                        resized = cv2.resize(res_frame.astype(np.uint8), (x2 - x1, y2 - y1))
                        mask = mask_cycle[c_idx]
                        mask_crop_box = mask_coord_cycle[c_idx]
                        combine_frame = get_image_blending(ori_frame, resized, bbox, mask, mask_crop_box)
                        ff_proc.stdin.write(np.ascontiguousarray(combine_frame, dtype=np.uint8).tobytes())
                        frame_idx += 1
        finally:
            if ff_proc.stdin:
                ff_proc.stdin.close()

        ff_stderr = ff_proc.stderr.read().decode("utf-8", errors="replace") if ff_proc.stderr else ""
        rc = ff_proc.wait()
        if rc != 0 or not os.path.exists(out_mp4):
            raise RuntimeError(f"FFmpeg mux failed (rc={rc}): {ff_stderr[-400:]}")

        inf_s = time.time() - t_inf
        size_bytes = os.path.getsize(out_mp4)

        # 5. Deliver finished chunk back to Contabo VPS or fallback base64
        callback_url = inp.get("callback_upload_url")
        callback_token = str(inp.get("callback_token") or "")

        if callback_url:
            headers = {
                "Content-Type": "video/mp4",
                "X-Upload-Token": callback_token,
            }
            last_up_err = None
            for attempt in range(3):
                try:
                    with open(out_mp4, "rb") as vf:
                        up_resp = requests.post(callback_url, data=vf, headers=headers, timeout=180)
                    up_resp.raise_for_status()
                    return {
                        "status": "ok",
                        "uploaded_via": "callback",
                        "job_id": job_id,
                        "chunk_index": chunk_idx,
                        "frames": frame_idx,
                        "next_frame_offset": frame_offset + frame_idx,
                        "duration_s": round(audio_dur, 3),
                        "size_bytes": size_bytes,
                        "prep_s": round(prep_s, 2),
                        "inference_s": round(inf_s, 2),
                        "total_s": round(time.time() - t_start, 2),
                    }
                except Exception as up_exc:
                    last_up_err = up_exc
                    time.sleep(1.5 * (attempt + 1))
            raise RuntimeError(f"Callback upload failed after retries: {last_up_err}")

        # Base64 fallback for small local/direct /runsync clips (stay cleanly below RunPod 30 MB cap)
        if size_bytes > 18 * 1024 * 1024:
            compact_mp4 = os.path.join(job_dir, f"chunk_{chunk_idx:04d}_compact.mp4")
            subprocess.run(
                [
                    "ffmpeg", "-y", "-v", "error", "-i", out_mp4,
                    "-c:v", "libx264", "-preset", "fast", "-crf", "24", "-c:a", "copy", "-movflags", "+faststart",
                    compact_mp4,
                ],
                check=True,
            )
            out_mp4 = compact_mp4
            size_bytes = os.path.getsize(out_mp4)

        with open(out_mp4, "rb") as vf:
            b64_out = base64.b64encode(vf.read()).decode("ascii")

        return {
            "status": "ok",
            "uploaded_via": "base64",
            "job_id": job_id,
            "chunk_index": chunk_idx,
            "frames": frame_idx,
            "next_frame_offset": frame_offset + frame_idx,
            "duration_s": round(audio_dur, 3),
            "size_bytes": size_bytes,
            "prep_s": round(prep_s, 2),
            "inference_s": round(inf_s, 2),
            "total_s": round(time.time() - t_start, 2),
            "video_base64": b64_out,
        }

    except Exception as exc:
        import traceback
        traceback.print_exc()
        return {"error": str(exc), "job_id": job_id, "chunk_index": chunk_idx}
    finally:
        shutil.rmtree(job_dir, ignore_errors=True)


if __name__ == "__main__":
    import runpod
    runpod.serverless.start({"handler": handler})
