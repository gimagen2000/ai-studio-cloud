import os
import re
import subprocess
import tempfile
from imageio_ffmpeg import get_ffmpeg_exe
from PIL import Image, ImageOps

RESAMPLE_LANCZOS = Image.Resampling.LANCZOS if hasattr(Image, "Resampling") else Image.LANCZOS


def _run_ffmpeg(cmd: list, error_prefix: str = "Error de FFmpeg") -> None:
    """Ejecuta un comando FFmpeg y devuelve el detalle del error si falla."""
    result = subprocess.run(cmd, capture_output=True)
    if result.returncode != 0:
        detail = result.stderr.decode(errors="replace")[-600:]
        raise ValueError(f"{error_prefix}: {detail}")


def _probe_media(ffmpeg: str, path: str) -> tuple[bool, float]:
    """Detecta si el archivo tiene pista de audio y su duración en segundos usando solo ffmpeg."""
    result = subprocess.run(
        [ffmpeg, "-hide_banner", "-i", path],
        capture_output=True,
    )
    stderr = result.stderr.decode(errors="replace")
    has_audio = bool(re.search(r"Stream\s+#\d+:\d+.*:\s*Audio:", stderr))

    duration = 0.0
    match = re.search(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)", stderr)
    if match:
        hours, mins, secs = int(match.group(1)), int(match.group(2)), float(match.group(3))
        duration = hours * 3600.0 + mins * 60.0 + secs

    return has_audio, duration


def _prepare_image(src_path: str, dst_path: str, target_w: int, target_h: int) -> None:
    """Corrige rotación EXIF, recorta al aspecto exacto y guarda un JPEG limpio."""
    with Image.open(src_path) as raw:
        img = ImageOps.exif_transpose(raw).convert("RGB")
        fitted = ImageOps.fit(img, (target_w, target_h), method=RESAMPLE_LANCZOS)
        fitted.save(dst_path, format="JPEG", quality=92)


def _safe_remove(path: str) -> None:
    if path and os.path.exists(path):
        try:
            os.remove(path)
        except OSError:
            pass


def _image_to_segment(
    ffmpeg: str,
    src_path: str,
    dst_path: str,
    target_w: int,
    target_h: int,
    duration: float,
    fps: int,
    ken_burns: bool,
) -> None:
    """Convierte una foto en un segmento MP4 estandarizado (con audio silencioso)."""
    frames = max(1, int(round(duration * fps)))
    exact_dur = frames / float(fps)

    prep_path = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as tmp:
            prep_path = tmp.name

        if ken_burns:
            # Imagen 2x para que el zoom en FFmpeg sea fluido sin saltos de píxel
            _prepare_image(src_path, prep_path, target_w * 2, target_h * 2)
            vf = (
                f"zoompan=z='min(1.08,1+0.08*on/{frames})':"
                f"x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':"
                f"d={frames}:s={target_w}x{target_h}:fps={fps},"
                "setsar=1,format=yuv420p"
            )
            cmd = [
                ffmpeg, "-y",
                "-i", prep_path,
                "-f", "lavfi", "-t", f"{exact_dur:.3f}",
                "-i", "anullsrc=channel_layout=stereo:sample_rate=44100",
                "-map", "0:v:0", "-map", "1:a:0",
                "-vf", vf,
                "-t", f"{exact_dur:.3f}",
                "-r", str(fps),
                "-c:v", "libx264", "-profile:v", "main", "-level", "4.0",
                "-preset", "veryfast", "-crf", "23", "-threads", "2",
                "-video_track_timescale", "90000",
                "-c:a", "aac", "-ar", "44100", "-ac", "2", "-b:a", "128k",
                dst_path,
            ]
        else:
            _prepare_image(src_path, prep_path, target_w, target_h)
            cmd = [
                ffmpeg, "-y",
                "-loop", "1", "-framerate", str(fps), "-t", f"{exact_dur:.3f}",
                "-i", prep_path,
                "-f", "lavfi", "-t", f"{exact_dur:.3f}",
                "-i", "anullsrc=channel_layout=stereo:sample_rate=44100",
                "-map", "0:v:0", "-map", "1:a:0",
                "-vf", "setsar=1,format=yuv420p",
                "-t", f"{exact_dur:.3f}",
                "-r", str(fps),
                "-c:v", "libx264", "-profile:v", "main", "-level", "4.0",
                "-preset", "veryfast", "-crf", "23", "-threads", "2",
                "-video_track_timescale", "90000",
                "-c:a", "aac", "-ar", "44100", "-ac", "2", "-b:a", "128k",
                "-shortest",
                dst_path,
            ]

        _run_ffmpeg(cmd, "No se pudo convertir la imagen a clip")
    finally:
        _safe_remove(prep_path)


def _video_to_segment(
    ffmpeg: str,
    src_path: str,
    dst_path: str,
    target_w: int,
    target_h: int,
    fps: int,
) -> bool:
    """Estandariza un clip de video (rotación, recorte, fps y audio) y devuelve si traía audio."""
    has_audio, _ = _probe_media(ffmpeg, src_path)
    vf = (
        f"scale={target_w}:{target_h}:force_original_aspect_ratio=increase,"
        f"crop={target_w}:{target_h}:(iw-{target_w})/2:(ih-{target_h})/2,"
        f"fps={fps},setsar=1,format=yuv420p"
    )

    if has_audio:
        cmd = [
            ffmpeg, "-y",
            "-i", src_path,
            "-map", "0:v:0", "-map", "0:a:0",
            "-vf", vf,
            "-r", str(fps),
            "-c:v", "libx264", "-profile:v", "main", "-level", "4.0",
            "-preset", "veryfast", "-crf", "23", "-threads", "2",
            "-video_track_timescale", "90000",
            "-c:a", "aac", "-ar", "44100", "-ac", "2", "-b:a", "128k",
            dst_path,
        ]
    else:
        cmd = [
            ffmpeg, "-y",
            "-i", src_path,
            "-f", "lavfi", "-i", "anullsrc=channel_layout=stereo:sample_rate=44100",
            "-map", "0:v:0", "-map", "1:a:0",
            "-vf", vf,
            "-r", str(fps),
            "-c:v", "libx264", "-profile:v", "main", "-level", "4.0",
            "-preset", "veryfast", "-crf", "23", "-threads", "2",
            "-video_track_timescale", "90000",
            "-c:a", "aac", "-ar", "44100", "-ac", "2", "-b:a", "128k",
            "-shortest",
            dst_path,
        ]

    _run_ffmpeg(cmd, "No se pudo normalizar el clip de video")
    return has_audio


def _concat_segments(ffmpeg: str, segment_paths: list, out_path: str) -> None:
    """Une segmentos homogéneos sin recodificar (-c copy), usando mínima RAM."""
    list_path = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", delete=False, suffix=".txt", encoding="utf-8") as f:
            list_path = f.name
            for p in segment_paths:
                escaped = p.replace("\\", "/").replace("'", "'\\''")
                f.write(f"file '{escaped}'\n")

        cmd = [
            ffmpeg, "-y",
            "-f", "concat", "-safe", "0",
            "-i", list_path,
            "-c", "copy",
            "-movflags", "+faststart",
            out_path,
        ]
        _run_ffmpeg(cmd, "No se pudieron unir los clips")
    finally:
        _safe_remove(list_path)


def _mix_background_music(
    ffmpeg: str,
    video_path: str,
    music_path: str,
    out_path: str,
    music_volume: float,
    keep_original_audio: bool,
) -> None:
    """Agrega música de fondo con bucle y fade-out copiando el video sin recodificar."""
    _, total_dur = _probe_media(ffmpeg, video_path)
    total_dur = max(0.5, total_dur)
    fade_dur = min(2.0, total_dur)
    fade_start = max(0.0, total_dur - fade_dur)

    if keep_original_audio:
        filter_complex = (
            f"[1:a]volume={music_volume:.3f},atrim=0:{total_dur:.3f},asetpts=PTS-STARTPTS,"
            f"afade=t=out:st={fade_start:.3f}:d={fade_dur:.3f}[bg];"
            f"[0:a][bg]amix=inputs=2:duration=first:dropout_transition=0,volume=1.8[aout]"
        )
    else:
        filter_complex = (
            f"[1:a]volume={music_volume:.3f},atrim=0:{total_dur:.3f},asetpts=PTS-STARTPTS,"
            f"afade=t=out:st={fade_start:.3f}:d={fade_dur:.3f}[aout]"
        )

    cmd = [
        ffmpeg, "-y",
        "-i", video_path,
        "-stream_loop", "-1", "-i", music_path,
        "-filter_complex", filter_complex,
        "-map", "0:v:0", "-map", "[aout]",
        "-c:v", "copy",
        "-c:a", "aac", "-ar", "44100", "-ac", "2", "-b:a", "128k",
        "-shortest",
        "-movflags", "+faststart",
        out_path,
    ]
    _run_ffmpeg(cmd, "No se pudo mezclar la música de fondo")


def extract_last_frame(video_bytes: bytes) -> bytes:
    """Extrae el último fotograma útil de un MP4 usando FFmpeg directo (baja RAM)."""
    ffmpeg = get_ffmpeg_exe()
    tmp_vid = None
    tmp_jpg = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as f:
            f.write(video_bytes)
            tmp_vid = f.name
        with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as f:
            tmp_jpg = f.name

        # Salta directo cerca del final sin decodificar todo el video
        cmd_tail = [
            ffmpeg, "-y",
            "-sseof", "-0.2",
            "-i", tmp_vid,
            "-frames:v", "1",
            "-q:v", "2",
            tmp_jpg,
        ]
        res = subprocess.run(cmd_tail, capture_output=True)

        if res.returncode != 0 or not os.path.exists(tmp_jpg) or os.path.getsize(tmp_jpg) == 0:
            # Respaldo para clips ultracortos (< 0.2 s)
            cmd_fallback = [
                ffmpeg, "-y",
                "-i", tmp_vid,
                "-frames:v", "1",
                "-q:v", "2",
                tmp_jpg,
            ]
            _run_ffmpeg(cmd_fallback, "No se pudo extraer el fotograma del video")

        with open(tmp_jpg, "rb") as f:
            return f.read()
    finally:
        _safe_remove(tmp_vid)
        _safe_remove(tmp_jpg)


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
    """Une fotos y videos en un único MP4 compatible con web/redes usando FFmpeg puro."""
    ffmpeg = get_ffmpeg_exe()
    target_w, target_h = resolution
    segment_paths = []
    temp_paths = []
    any_clip_had_audio = False

    try:
        for uf in uploaded_files:
            ext = os.path.splitext(uf.name)[1].lower()
            src_path = None
            with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as tmp:
                tmp.write(uf.getvalue())
                src_path = tmp.name
                temp_paths.append(src_path)

            with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as seg_tmp:
                seg_path = seg_tmp.name
                temp_paths.append(seg_path)

            if ext in (".png", ".jpg", ".jpeg", ".webp"):
                _image_to_segment(
                    ffmpeg=ffmpeg,
                    src_path=src_path,
                    dst_path=seg_path,
                    target_w=target_w,
                    target_h=target_h,
                    duration=image_duration,
                    fps=fps,
                    ken_burns=ken_burns,
                )
            elif ext in (".mp4", ".mov", ".webm", ".mkv"):
                had_audio = _video_to_segment(
                    ffmpeg=ffmpeg,
                    src_path=src_path,
                    dst_path=seg_path,
                    target_w=target_w,
                    target_h=target_h,
                    fps=fps,
                )
                if had_audio:
                    any_clip_had_audio = True
            else:
                raise ValueError(f"Formato no soportado: {uf.name}")

            segment_paths.append(seg_path)
            # Libera disco inmediatamente tras convertir cada entrada
            _safe_remove(src_path)

        if not segment_paths:
            raise ValueError("No se encontraron archivos de imagen o video válidos.")

        with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as joined_tmp:
            joined_path = joined_tmp.name
            temp_paths.append(joined_path)

        _concat_segments(ffmpeg, segment_paths, joined_path)

        # Libera los segmentos individuales antes de mezclar audio o leer el final
        for p in segment_paths:
            _safe_remove(p)

        final_path = joined_path
        if music_bytes:
            safe_ext = music_ext if music_ext.startswith(".") else f".{music_ext}"
            with tempfile.NamedTemporaryFile(delete=False, suffix=safe_ext) as mtmp:
                mtmp.write(music_bytes)
                music_path = mtmp.name
                temp_paths.append(music_path)

            with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as out_tmp:
                final_path = out_tmp.name
                temp_paths.append(final_path)

            _mix_background_music(
                ffmpeg=ffmpeg,
                video_path=joined_path,
                music_path=music_path,
                out_path=final_path,
                music_volume=music_volume,
                keep_original_audio=any_clip_had_audio,
            )
            _safe_remove(joined_path)
            _safe_remove(music_path)

        with open(final_path, "rb") as f:
            return f.read()
    finally:
        for p in temp_paths:
            _safe_remove(p)
