import io
import math
import os
import subprocess
import tempfile
import numpy as np
from imageio_ffmpeg import get_ffmpeg_exe
from PIL import Image, ImageOps

# Evita AttributeError en moviepy==1.0.3 cuando Streamlit Cloud instala Pillow >= 10
if not hasattr(Image, "ANTIALIAS"):
    Image.ANTIALIAS = Image.Resampling.LANCZOS

RESAMPLE_LANCZOS = Image.Resampling.LANCZOS if hasattr(Image, "Resampling") else Image.LANCZOS
RESAMPLE_BICUBIC = Image.Resampling.BICUBIC if hasattr(Image, "Resampling") else Image.BICUBIC

from moviepy.editor import (
    AudioClip,
    AudioFileClip,
    CompositeAudioClip,
    ImageClip,
    VideoClip,
    VideoFileClip,
    afx,
    concatenate_videoclips,
)


def _make_silent_audio(duration: float, fps: int = 44100) -> AudioClip:
    """Crea una pista de silencio estéreo para evitar errores al mezclar fotos con clips con audio."""
    def make_frame(t):
        if np.ndim(t) == 0:
            return np.zeros(2, dtype=np.float32)
        return np.zeros((len(t), 2), dtype=np.float32)

    return AudioClip(make_frame, duration=duration, fps=fps)


def _load_rgb_fitted(image_path: str, target_w: int, target_h: int, scale_margin: float = 1.0) -> Image.Image:
    """Abre una foto respetando rotación EXIF, convierte a RGB y recorta al tamaño exacto."""
    with Image.open(image_path) as raw:
        img = ImageOps.exif_transpose(raw).convert("RGB")
    fit_w = max(target_w, math.ceil(target_w * scale_margin))
    fit_h = max(target_h, math.ceil(target_h * scale_margin))
    return ImageOps.fit(img, (fit_w, fit_h), method=RESAMPLE_LANCZOS)


def _make_ken_burns_clip(
    image_path: str,
    target_w: int,
    target_h: int,
    duration: float,
    zoom_amount: float = 0.08,
) -> VideoClip:
    """Genera un zoom suave (efecto Ken Burns) sobre una foto con costo $0 en GPU."""
    base_img = _load_rgb_fitted(image_path, target_w, target_h, scale_margin=1.0 + zoom_amount + 0.02)
    fit_w, fit_h = base_img.size
    safe_duration = max(duration, 0.001)

    def make_frame(t: float):
        progress = min(1.0, max(0.0, t / safe_duration))
        zoom = 1.0 + zoom_amount * progress
        crop_w = fit_w / zoom
        crop_h = fit_h / zoom
        left = max(0.0, (fit_w - crop_w) / 2.0)
        top = max(0.0, (fit_h - crop_h) / 2.0)
        right = min(float(fit_w), left + crop_w)
        bottom = min(float(fit_h), top + crop_h)
        frame = base_img.resize(
            (target_w, target_h),
            resample=RESAMPLE_BICUBIC,
            box=(left, top, right, bottom),
        )
        return np.asarray(frame, dtype=np.uint8)

    return VideoClip(make_frame, duration=duration)


def _fit_clip(clip, target_w: int, target_h: int):
    """Ajusta un clip de video a la resolución destino manteniendo proporción exacta."""
    if clip.w == target_w and clip.h == target_h:
        return clip

    scale = max(target_w / clip.w, target_h / clip.h)
    new_w = max(target_w, math.ceil(clip.w * scale))
    new_h = max(target_h, math.ceil(clip.h * scale))
    resized = clip.resize(newsize=(new_w, new_h))
    x1 = max(0, (resized.w - target_w) // 2)
    y1 = max(0, (resized.h - target_h) // 2)
    return resized.crop(x1=x1, y1=y1, x2=x1 + target_w, y2=y1 + target_h)


def _normalize_video(src: str, dst: str) -> None:
    """Aplica la rotación del celular y fuerza dimensiones pares antes de que moviepy lea el video."""
    cmd = [
        get_ffmpeg_exe(), "-y", "-i", src,
        "-map", "0:v:0", "-map", "0:a:0?",
        "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p",
        "-c:a", "aac",
        dst,
    ]
    result = subprocess.run(cmd, capture_output=True)
    if result.returncode != 0:
        detail = result.stderr.decode(errors="replace")[-500:]
        raise ValueError(f"No se pudo procesar el video: {detail}")


def extract_last_frame(video_bytes: bytes) -> bytes:
    """Extrae el último fotograma útil de un MP4 como JPEG bytes para encadenar escenas."""
    tmp_path = None
    clip = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as tmp:
            tmp.write(video_bytes)
            tmp_path = tmp.name
        clip = VideoFileClip(tmp_path)
        t = max(0.0, (clip.duration or 0.15) - 0.15)
        frame = clip.get_frame(t)
        buf = io.BytesIO()
        Image.fromarray(frame).convert("RGB").save(buf, format="JPEG", quality=92)
        return buf.getvalue()
    finally:
        if clip is not None:
            clip.close()
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass


def assemble_media(
    uploaded_files: list,
    image_duration: float = 3.0,
    resolution: tuple = (1280, 720),
    fps: int = 24,
    ken_burns: bool = True,
    music_bytes: bytes = None,
    music_ext: str = ".mp3",
    music_volume: float = 0.25,
) -> bytes:
    """Une fotos y videos en un único MP4 compatible con web/redes y devuelve sus bytes."""
    target_w, target_h = resolution
    raw_clips = []
    clips = []
    temp_paths = []
    final_video = None

    try:
        for uf in uploaded_files:
            ext = os.path.splitext(uf.name)[1].lower()
            with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as tmp:
                tmp.write(uf.getvalue())
                tmp_path = tmp.name
                temp_paths.append(tmp_path)

            if ext in (".png", ".jpg", ".jpeg", ".webp"):
                if ken_burns:
                    clips.append(_make_ken_burns_clip(tmp_path, target_w, target_h, image_duration))
                else:
                    img_arr = np.asarray(_load_rgb_fitted(tmp_path, target_w, target_h), dtype=np.uint8)
                    clips.append(ImageClip(img_arr).set_duration(image_duration))
            elif ext in (".mp4", ".mov", ".webm", ".mkv"):
                with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as tmp:
                    fixed_path = tmp.name
                temp_paths.append(fixed_path)
                _normalize_video(tmp_path, fixed_path)
                raw_clip = VideoFileClip(fixed_path)
                raw_clips.append(raw_clip)
                clips.append(_fit_clip(raw_clip, target_w, target_h))
            else:
                raise ValueError(f"Formato no soportado: {uf.name}")

        if not clips:
            raise ValueError("No se encontraron archivos de imagen o video válidos.")

        if any(c.audio is not None for c in clips):
            normalized = []
            for c in clips:
                if c.audio is None:
                    silent = _make_silent_audio(c.duration)
                    raw_clips.append(silent)
                    normalized.append(c.set_audio(silent))
                else:
                    normalized.append(c)
            clips = normalized

        final_video = concatenate_videoclips(clips, method="compose")

        if music_bytes:
            safe_ext = music_ext if music_ext.startswith(".") else f".{music_ext}"
            with tempfile.NamedTemporaryFile(delete=False, suffix=safe_ext) as mtmp:
                mtmp.write(music_bytes)
                music_path = mtmp.name
                temp_paths.append(music_path)

            bg_audio = AudioFileClip(music_path)
            raw_clips.append(bg_audio)
            total_dur = final_video.duration

            if bg_audio.duration < total_dur:
                music_track = afx.audio_loop(bg_audio, duration=total_dur)
            else:
                music_track = bg_audio.subclip(0, total_dur)

            music_track = music_track.volumex(music_volume).set_duration(total_dur)
            music_track = music_track.fx(afx.audio_fadeout, min(2.0, total_dur))
            if final_video.audio is not None:
                final_audio = CompositeAudioClip([final_video.audio, music_track]).set_duration(total_dur)
            else:
                final_audio = music_track
            final_video = final_video.set_audio(final_audio)

        with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as out_tmp:
            out_path = out_tmp.name
            temp_paths.append(out_path)
        temp_paths.append(out_path + ".m4a")

        write_kwargs = {
            "fps": fps,
            "codec": "libx264",
            "ffmpeg_params": ["-pix_fmt", "yuv420p", "-movflags", "+faststart"],
            "logger": None,
        }
        if final_video.audio is not None:
            write_kwargs.update(
                audio=True,
                audio_codec="aac",
                audio_fps=44100,
                temp_audiofile=out_path + ".m4a",
                remove_temp=True,
            )
        else:
            write_kwargs["audio"] = False

        final_video.write_videofile(out_path, **write_kwargs)

        with open(out_path, "rb") as f:
            return f.read()

    finally:
        if final_video is not None:
            final_video.close()
        for c in clips:
            c.close()
        for rc in raw_clips:
            rc.close()
        for p in temp_paths:
            if os.path.exists(p):
                try:
                    os.remove(p)
                except OSError:
                    pass
