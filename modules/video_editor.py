import os
import tempfile
from moviepy.editor import (
    ImageClip,
    VideoFileClip,
    concatenate_videoclips,
)


def _fit_clip(clip, target_w: int, target_h: int):
    """Ajusta un clip a la resolución destino manteniendo proporción (con recorte centrado)."""
    clip_ratio = clip.w / clip.h
    target_ratio = target_w / target_h

    if clip_ratio > target_ratio:
        resized = clip.resize(height=target_h)
    else:
        resized = clip.resize(width=target_w)

    return resized.crop(
        x_center=resized.w / 2,
        y_center=resized.h / 2,
        width=target_w,
        height=target_h,
    )


def assemble_media(
    uploaded_files: list,
    image_duration: float = 3.0,
    resolution: tuple = (1280, 720),
    fps: int = 24,
) -> bytes:
    """Une una lista de fotos y videos subidos en un único archivo MP4 y devuelve sus bytes."""
    target_w, target_h = resolution
    clips = []
    temp_paths = []

    try:
        for uf in uploaded_files:
            ext = os.path.splitext(uf.name)[1].lower()
            with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as tmp:
                tmp.write(uf.getvalue())
                tmp_path = tmp.name
                temp_paths.append(tmp_path)

            if ext in (".png", ".jpg", ".jpeg", ".webp"):
                clip = ImageClip(tmp_path).set_duration(image_duration)
                clips.append(_fit_clip(clip, target_w, target_h))
            elif ext in (".mp4", ".mov", ".webm", ".mkv"):
                clip = VideoFileClip(tmp_path)
                clips.append(_fit_clip(clip, target_w, target_h))

        if not clips:
            raise ValueError("No se encontraron archivos de imagen o video válidos.")

        final_video = concatenate_videoclips(clips, method="compose")

        with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as out_tmp:
            out_path = out_tmp.name
            temp_paths.append(out_path)

        final_video.write_videofile(
            out_path,
            fps=fps,
            codec="libx264",
            audio_codec="aac",
            temp_audiofile=out_path + ".m4a",
            remove_temp=True,
            logger=None,
        )

        final_video.close()
        for c in clips:
            c.close()

        with open(out_path, "rb") as f:
            return f.read()

    finally:
        for p in temp_paths:
            if os.path.exists(p):
                try:
                    os.remove(p)
                except OSError:
                    pass
