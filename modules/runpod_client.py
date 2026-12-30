import io
import time
import base64
import requests
from PIL import Image, ImageOps

RESAMPLE_LANCZOS = Image.Resampling.LANCZOS if hasattr(Image, "Resampling") else Image.LANCZOS


def _sanitize_for_debug(obj, parent_key: str = ""):
    """Resume cadenas base64 largas para mostrar el payload real en el panel de diagnóstico."""
    if isinstance(obj, dict):
        return {k: _sanitize_for_debug(v, parent_key=k) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize_for_debug(v, parent_key=parent_key) for v in obj]
    if isinstance(obj, str):
        if parent_key in ("prompt", "negative_prompt", "text"):
            return obj
        if len(obj) > 250:
            approx_kb = round(len(obj) * 0.75 / 1024, 1)
            return f"<base64 ~{approx_kb} KB>"
    return obj


def _extract_meta(job_id: str, data: dict, payload_sent: dict) -> dict:
    """Extrae tiempos reales de RunPod y resumen del JSON enviado."""
    output = data.get("output")
    if isinstance(output, dict):
        output_summary = list(output.keys())
    else:
        output_summary = type(output).__name__

    return {
        "job_id": job_id,
        "status": data.get("status"),
        "delay_sec": round((data.get("delayTime") or 0) / 1000.0, 2),
        "exec_sec": round((data.get("executionTime") or 0) / 1000.0, 2),
        "output_keys": output_summary,
        "payload_sent": _sanitize_for_debug(payload_sent),
    }


def prepare_comfyui_image(
    image_bytes: bytes,
    width: int,
    height: int,
    filename: str,
) -> dict:
    """Ajusta una imagen al tamaño destino en PNG base64 para el payload 'images' de worker-comfyui."""
    with Image.open(io.BytesIO(image_bytes)) as raw:
        img = ImageOps.exif_transpose(raw).convert("RGB")
        img = ImageOps.fit(img, (width, height), method=RESAMPLE_LANCZOS)
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        b64 = base64.b64encode(buf.getvalue()).decode("utf-8")
    return {"name": filename, "image": b64}


def build_flux_workflow(
    prompt: str,
    width: int = 1024,
    height: int = 1024,
    seed: int = 42,
    steps: int = 20,
    cfg: float = 3.5,
    input_image_name: str = None,
    denoise: float = 1.0,
) -> dict:
    """Flujo de ComfyUI para FLUX en modo Texto -> Imagen o Imagen -> Imagen (Img2Img)."""
    workflow = {
        "4": {
            "class_type": "CheckpointLoaderSimple",
            "inputs": {"ckpt_name": "flux1-dev-fp8.safetensors"},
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

    if input_image_name:
        workflow["10"] = {
            "class_type": "LoadImage",
            "inputs": {"image": input_image_name},
        }
        workflow["11"] = {
            "class_type": "VAEEncode",
            "inputs": {"pixels": ["10", 0], "vae": ["4", 2]},
        }
        latent_ref = ["11", 0]
        sampler_denoise = float(denoise)
    else:
        workflow["5"] = {
            "class_type": "EmptyLatentImage",
            "inputs": {"width": width, "height": height, "batch_size": 1},
        }
        latent_ref = ["5", 0]
        sampler_denoise = 1.0

    workflow["3"] = {
        "class_type": "KSampler",
        "inputs": {
            "seed": seed,
            "steps": steps,
            "cfg": cfg,
            "sampler_name": "euler",
            "scheduler": "simple",
            "denoise": sampler_denoise,
            "model": ["4", 0],
            "positive": ["6", 0],
            "negative": ["7", 0],
            "latent_image": latent_ref,
        },
    }
    return workflow


def _poll_job(base_url: str, job_id: str, headers: dict, timeout_sec: int, interval_sec: int) -> dict:
    """Consulta el estado de un job con reintentos breves ante microcortes de red."""
    start = time.time()
    consecutive_errors = 0

    while time.time() - start < timeout_sec:
        try:
            status_resp = requests.get(f"{base_url}/status/{job_id}", headers=headers, timeout=30)
            status_resp.raise_for_status()
            data = status_resp.json()
            consecutive_errors = 0
        except requests.RequestException:
            consecutive_errors += 1
            if consecutive_errors >= 5:
                raise RuntimeError(
                    f"Se perdió conexión consultando el job {job_id} en RunPod; "
                    "revisa su estado en el panel para no lanzarlo dos veces."
                )
            time.sleep(interval_sec)
            continue

        status = data.get("status")
        if status == "COMPLETED":
            return data
        if status in ("FAILED", "CANCELLED", "TIMED_OUT"):
            raise RuntimeError(f"El trabajo en RunPod falló ({status}, job={job_id}): {data.get('error')}")

        time.sleep(interval_sec)

    raise TimeoutError(f"RunPod tardó demasiado (timeout alcanzado, job={job_id}).")


def _decode_image_output(output) -> bytes:
    """Extrae los bytes del PNG desde la respuesta de worker-comfyui."""
    if isinstance(output, dict):
        images = output.get("images") or output.get("message")
        if isinstance(images, list) and images:
            first = images[0]
            if isinstance(first, dict) and "data" in first:
                return base64.b64decode(first["data"].split(",")[-1])
            if isinstance(first, str):
                if first.startswith("http"):
                    return requests.get(first, timeout=60).content
                return base64.b64decode(first.split(",")[-1])
        if isinstance(output.get("message"), str):
            msg = output["message"]
            if msg.startswith("http"):
                return requests.get(msg, timeout=60).content
            return base64.b64decode(msg.split(",")[-1])
    raise ValueError(f"Formato de salida inesperado de RunPod: {str(output)[:300]}")


def run_comfyui_job(
    api_key: str,
    endpoint_id: str,
    workflow: dict,
    timeout_sec: int = 300,
    input_images: list = None,
    return_meta: bool = False,
):
    """Envía un trabajo de imagen a RunPod Serverless y devuelve los bytes del PNG (y metadatos si se piden)."""
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    base_url = f"https://api.runpod.ai/v2/{endpoint_id}"

    job_input = {"workflow": workflow}
    if input_images:
        job_input["images"] = input_images

    resp = requests.post(
        f"{base_url}/run",
        headers=headers,
        json={"input": job_input},
        timeout=30,
    )
    resp.raise_for_status()
    job_id = resp.json()["id"]

    data = _poll_job(base_url, job_id, headers, timeout_sec=timeout_sec, interval_sec=3)
    img_bytes = _decode_image_output(data.get("output", {}))

    if return_meta:
        debug_summary = {
            "endpoint_id": endpoint_id,
            "mode": "Img2Img" if input_images else "Text2Img",
            "sampler": workflow.get("3", {}).get("inputs", {}),
            "prompt": workflow.get("6", {}).get("inputs", {}).get("text", ""),
            "images": input_images or [],
        }
        return img_bytes, _extract_meta(job_id, data, debug_summary)
    return img_bytes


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

    raise ValueError(f"Formato de salida de video no reconocido: {str(output)[:300]}")


def _to_jpeg_base64(image_bytes: bytes, width: int = None, height: int = None) -> str:
    """Convierte a JPEG RGB en base64 puro (sin prefijo data:) y ajusta al aspecto destino."""
    with Image.open(io.BytesIO(image_bytes)) as raw:
        img = ImageOps.exif_transpose(raw).convert("RGB")
        if width and height:
            img = ImageOps.fit(img, (width, height), method=RESAMPLE_LANCZOS)
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=90)
        return base64.b64encode(buf.getvalue()).decode("utf-8")


def _normalize_lora_pairs(lora_pairs: list) -> list:
    """Valida y normaliza pares LoRA al formato esperado por el worker de RunPod."""
    cleaned = []
    for idx, item in enumerate(lora_pairs):
        if not isinstance(item, dict):
            raise ValueError(f"El elemento #{idx + 1} de lora_pairs debe ser un diccionario.")
        high = str(item.get("high") or "").strip()
        low = str(item.get("low") or "").strip()
        if not high or not low:
            raise ValueError(f"El par LoRA #{idx + 1} requiere los nombres 'high' y 'low' (.safetensors).")
        cleaned.append(
            {
                "high": high,
                "low": low,
                "high_weight": float(item.get("high_weight", 1.0)),
                "low_weight": float(item.get("low_weight", 1.0)),
            }
        )
    return cleaned


def run_video_job(
    api_key: str,
    endpoint_id: str,
    prompt: str,
    image_bytes: bytes = None,
    width: int = 832,
    height: int = 480,
    seed: int = 42,
    timeout_sec: int = 600,
    negative_prompt: str = None,
    length: int = None,
    steps: int = None,
    cfg: float = None,
    lora_pairs: list = None,
    return_meta: bool = False,
):
    """Envía un trabajo de video al endpoint LTX/Wan2.2 y devuelve los bytes del MP4 (y metadatos si se piden)."""
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    base_url = f"https://api.runpod.ai/v2/{endpoint_id}"

    payload = {
        "prompt": prompt,
        "width": width,
        "height": height,
        "seed": seed,
    }
    if negative_prompt and negative_prompt.strip():
        payload["negative_prompt"] = negative_prompt.strip()
    if length is not None:
        payload["length"] = int(length)
    if steps is not None:
        payload["steps"] = int(steps)
    if cfg is not None:
        payload["cfg"] = float(cfg)
    if image_bytes:
        payload["image_base64"] = _to_jpeg_base64(image_bytes, width=width, height=height)
    if lora_pairs:
        payload["lora_pairs"] = _normalize_lora_pairs(lora_pairs)

    resp = requests.post(
        f"{base_url}/run",
        headers=headers,
        json={"input": payload},
        timeout=30,
    )
    resp.raise_for_status()
    job_id = resp.json()["id"]

    data = _poll_job(base_url, job_id, headers, timeout_sec=timeout_sec, interval_sec=5)
    vid_bytes = _decode_video_output(data.get("output"))

    if return_meta:
        debug_payload = {"endpoint_id": endpoint_id, **payload}
        return vid_bytes, _extract_meta(job_id, data, debug_payload)
    return vid_bytes
