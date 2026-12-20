def _to_jpeg_base64(image_bytes: bytes) -> str:
    """Convierte cualquier imagen (PNG/JPG/WEBP) a JPEG RGB en base64 puro (sin prefijo data:)."""
    with Image.open(io.BytesIO(image_bytes)) as img:
        img = ImageOps.exif_transpose(img)
        if img.mode != "RGB":
            img = img.convert("RGB")
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=95)
        return base64.b64encode(buf.getvalue()).decode("utf-8")


def run_video_job(
    api_key: str,
    endpoint_id: str,
    prompt: str,
    image_bytes: bytes = None,
    width: int = 832,
    height: int = 480,
    seed: int = 42,
    timeout_sec: int = 600,
) -> bytes:
    """Envía un trabajo de video al endpoint LTX/Wan2.2 usando base64 puro y valores internos del worker."""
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
    if image_bytes:
        payload["image_base64"] = _to_jpeg_base64(image_bytes)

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
