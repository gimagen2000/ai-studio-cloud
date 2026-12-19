import time
import base64
import requests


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
    """Envía el trabajo a RunPod Serverless, espera el resultado y devuelve los bytes del archivo."""
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    base_url = f"https://api.runpod.ai/v2/{endpoint_id}"

    # 1. Enviar trabajo a la cola de GPU
    resp = requests.post(
        f"{base_url}/run",
        headers=headers,
        json={"input": {"workflow": workflow}},
        timeout=30,
    )
    resp.raise_for_status()
    job_id = resp.json()["id"]

    # 2. Consultar estado hasta que termine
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
