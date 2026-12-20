import io
import time
import base64
import requests
from PIL import Image, ImageOps


def build_flux_workflow(prompt: str, width: int = 1024, height: int = 1024, seed: int = 42) -> dict:
    """Flujo base de ComfyUI para generación de imágenes (FLUX / Checkpoint estándar)."""
    return {
        "3": {
            "class_type": "KSampler",
            "inputs": {
                "seed": seed,
                "steps": 20,
                "cfg": 3.5,
                "sampler_name": "euler",
                "scheduler": "simple",
                "denoise": 1,
                "model": ["4", 0],
                "positive": ["6", 0],
                "negative": ["7", 0],
                "latent_image": ["5", 0],
            },
        },
        "4": {
            "class_type": "CheckpointLoaderSimple",
            "inputs": {"ckpt_name": "flux1-dev-fp8.safetensors"},
        },
        "5": {
            "class_type": "EmptyLatentImage",
            "inputs": {"width": width, "height": height, "batch_size": 1},
        },
        "6": {
            "class_type": "CLIPTextEncode",
            "inputs": {"text": prompt, "clip": ["4", 1]},
        },
        "7": {
            "class_type": "CLIPTextEncode",
            "inputs": {"text": "", "clip": ["4", 1]},
        },
        "8": {
            "class_type": "VAEDecode",
            "inputs": {"samples": ["3", 0], "vae": ["4", 2]},
        },
        "9": {
            "class_type": "SaveImage",
            "inputs": {"filename_prefix": "ai_studio", "images": ["8", 0]},
        },
    }


def run_comfyui_job(
    api_key: str,
    endpoint_id: str,
    workflow: dict,
    timeout_sec: int = 300,
) -> bytes:
    """Envía un trabajo de imagen a RunPod Serverless y devuelve los bytes del PNG."""
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    base_url = f"https://api.runpod.ai/v2/{endpoint_id}"

    resp = requests.post(
        f"{base_url}/run",
        headers=headers,
        json={"input": {"workflow": workflow}},
        timeout=30,
    )
    resp.raise_for_status()
    job_id = resp.json()["id"]

    start = time.time()
    while time.time() - start < timeout_sec:
        status_resp = requests.get(f"{base_url}/status/{job_id}", headers=headers, timeout=30)
        status_resp.raise_for_status()
        data = status_resp.json()
        status = data.get("status")

        if status == "COMPLETED":
            output = data.get("output", {})
            images = output.get("images") or output.get("message")
            if isinstance(images, list) and images:
                first = images[0]
                if isinstance(first, dict) and "data" in first:
                    return base64.b64decode(first["data"])
                if isinstance(first, str) and first.startswith("http"):
                    return requests.get(first, timeout=60).content
            if isinstance(output.get("message"), str):
                return base64.b64decode(output["message"])
            raise ValueError(f"Formato de salida inesperado de RunPod: {output}")

        if status in ("FAILED", "CANCELLED", "TIMED_OUT"):
            raise RuntimeError(f"El trabajo en RunPod falló ({status}): {data.get('error')}")

        time.sleep(3)

    raise TimeoutError("RunPod tardó demasiado en responder (timeout alcanzado).")


def _decode_video_output(output) -> bytes:
    """Extrae los bytes del MP4 sin importar si el worker responde en base64 o URL."""
    if isinstance(output, str):
        if output.startswith("http"):
            return requests.get(output, timeout=120).content
        return base64.b64decode(output.split(",")[-1])

    if isinstance(output, dict):
        for key in ("video", "video_base64", "video_url", "output", "message"):
            val = output.get(key)
            if isinstance(val, str) and val:
                if val.startswith("http"):
                    return requests.get(val, timeout=120).content
                return base64.b64decode(val.split(",")[-1])
        videos = output.get("videos")
        if isinstance(videos, list) and videos:
            first = videos[0]
            if isinstance(first, dict) and "data" in first:
                return base64.b64decode(first["data"].split(",")[-1])
            if isinstance(first, str):
                if first.startswith("http"):
                    return requests.get(first, timeout=120).content
                return base64.b64decode(first.split(",")[-1])

    raise ValueError(f"Formato de salida de video no reconocido: {output}")


def _to_jpeg_data_uri(image_bytes: bytes) -> str:
    """Convierte cualquier imagen (PNG/JPG/WEBP) a JPEG RGB en formato Data URI."""
    with Image.open(io.BytesIO(image_bytes)) as img:
        img = ImageOps.exif_transpose(img)
        if img.mode != "RGB":
            img = img.convert("RGB")
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=95)
        b64_str = base64.b64encode(buf.getvalue()).decode("utf-8")
    return f"data:image/jpeg;base64,{b64_str}"


def run_video_job(
    api_key: str,
    endpoint_id: str,
    prompt: str,
    image_bytes: bytes = None,
    width: int = 832,
    height: int = 480,
    seed: int = 42,
    timeout_sec: int = 600,
    negative_prompt: str = "blurry, low quality, distorted, deformed, watermark",
    length: int = 81,
    steps: int = 10,
    cfg: float = 2.0,
) -> bytes:
    """Envía un trabajo de video (T2V o I2V) al endpoint de Wan2.2 / LTX en RunPod."""
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    base_url = f"https://api.runpod.ai/v2/{endpoint_id}"

    payload = {
        "prompt": prompt,
        "negative_prompt": negative_prompt,
        "seed": seed,
        "cfg": cfg,
        "width": width,
        "height": height,
        "length": length,
        "steps": steps,
    }
    if image_bytes:
        payload["image_base64"] = _to_jpeg_data_uri(image_bytes)

    resp = requests.post(
        f"{base_url}/run",
        headers=headers,
        json={"input": payload},
        timeout=30,
    )
    resp.raise_for_status()
    job_id = resp.json()["id"]

    start = time.time()
    while time.time() - start < timeout_sec:
        status_resp = requests.get(f"{base_url}/status/{job_id}", headers=headers, timeout=30)
        status_resp.raise_for_status()
        data = status_resp.json()
        status = data.get("status")

        if status == "COMPLETED":
            return _decode_video_output(data.get("output"))

        if status in ("FAILED", "CANCELLED", "TIMED_OUT"):
            raise RuntimeError(f"El trabajo de video falló ({status}): {data.get('error')}")

        time.sleep(5)

    raise TimeoutError("RunPod tardó demasiado en generar el video (timeout de 10 min).")
