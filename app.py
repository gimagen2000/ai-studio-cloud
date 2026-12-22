import os
import random
import re
from datetime import datetime
import streamlit as st
from modules.prompt_expander import (
    build_local_prompt,
    NO_CAMERA_MOTION,
    PROFILE_PRESETS,
    STYLE_MAP,
    LIGHTING_MAP,
    SHOT_MAP,
    LENS_MAP,
)
from modules.drive_manager import (
    get_drive_service,
    test_connection,
    upload_bytes,
    list_gallery,
)
from modules.runpod_client import (
    build_flux_workflow,
    run_comfyui_job,
    run_video_job,
)
from modules.video_editor import assemble_media, extract_last_frame

st.set_page_config(
    page_title="AI Studio Cloud",
    page_icon="🎬",
    layout="wide",
)

for key, default in {
    "editable_prompt": "",
    "last_built_idea": "",
    "last_image": None,
    "last_drive_link": "",
    "last_video": None,
    "last_video_link": "",
    "last_seed": None,
    "last_run_info": "",
    "assembled_video": None,
    "assembled_link": "",
    "gallery_files": None,
    "profile_select": "Personalizado (usar barra lateral)",
    "auto_save_drive": True,
}.items():
    if key not in st.session_state:
        st.session_state[key] = default

ASPECT_DIMENSIONS = {
    "16:9 (Horizontal)": (1344, 768),
    "9:16 (Vertical / Reels)": (768, 1344),
    "1:1 (Cuadrado)": (1024, 1024),
    "4:5 (Retrato)": (896, 1152),
}

VIDEO_DIMENSIONS = {
    "16:9 (Horizontal)": (832, 480),
    "9:16 (Vertical / Reels)": (480, 832),
    "1:1 (Cuadrado)": (640, 640),
    "4:5 (Retrato)": (576, 704),
}


@st.cache_resource(ttl=3000)
def init_drive():
    """Carga y cachea el servicio de Drive usando Streamlit Secrets."""
    return get_drive_service(
        client_id=st.secrets["GDRIVE_CLIENT_ID"],
        client_secret=st.secrets["GDRIVE_CLIENT_SECRET"],
        refresh_token=st.secrets["GDRIVE_REFRESH_TOKEN"],
    )


def _on_profile_change():
    """Sincroniza el guardado automático en Drive al cambiar el perfil."""
    selected = st.session_state.profile_select
    st.session_state.auto_save_drive = PROFILE_PRESETS[selected]["auto_save_drive"]


# --- BARRA LATERAL ---
with st.sidebar:
    st.title("⚙️ Parámetros")

    profile = st.selectbox(
        "Perfil de contenido",
        list(PROFILE_PRESETS.keys()),
        key="profile_select",
        on_change=_on_profile_change,
    )
    auto_save_drive = st.checkbox(
        "Guardar automáticamente en Google Drive",
        key="auto_save_drive",
    )
    if not auto_save_drive:
        st.caption("Modo local: no se subirá nada a Google Drive; solo descarga directa.")

    st.divider()

    media_type = st.radio("Formato de salida", ["Imagen", "Video"], horizontal=True)
    aspect_ratio = st.selectbox("Relación de aspecto", list(ASPECT_DIMENSIONS.keys()))

    use_sidebar_styles = PROFILE_PRESETS[profile]["use_sidebar"]
    style = st.selectbox("Estilo visual", list(STYLE_MAP.keys()), disabled=not use_sidebar_styles)
    lighting = st.selectbox("Iluminación", list(LIGHTING_MAP.keys()), disabled=not use_sidebar_styles)
    shot = st.selectbox("Plano / Encuadre", list(SHOT_MAP.keys()), disabled=not use_sidebar_styles)
    lens = st.selectbox("Lente / Cámara", list(LENS_MAP.keys()), disabled=not use_sidebar_styles)

    camera_motion = NO_CAMERA_MOTION
    use_custom_vid_params = False
    vid_steps = vid_cfg = vid_length = vid_neg = None
    use_lora = False
    lora_high = lora_low = ""
    lora_high_w = lora_low_w = 1.0

    if media_type == "Video":
        camera_motion = st.selectbox(
            "Movimiento de cámara",
            [
                NO_CAMERA_MOTION,
                "Static locked-off shot",
                "Smooth cinematic tracking shot",
                "Slow dolly zoom in",
                "Handheld dynamic camera",
                "Orbit 360 around subject",
                "Drone aerial sweep",
            ],
        )
        with st.expander("Ajustes avanzados de video (opcional)"):
            use_custom_vid_params = st.checkbox("Enviar parámetros manuales al worker", value=False)
            if use_custom_vid_params:
                vid_steps = st.slider("Pasos (steps)", 3, 25, 10)
                vid_cfg = st.slider("CFG", 1.0, 7.0, 2.0, 0.5)
                vid_length = st.selectbox("Frames (length)", [49, 65, 81, 97], index=2)
                vid_neg = st.text_input(
                    "Prompt negativo",
                    value=PROFILE_PRESETS[profile]["default_neg"],
                    key=f"vid_neg_{profile}",
                )

            st.divider()
            use_lora = st.checkbox("Usar par LoRA (solo endpoints Wan2.2)", value=False)
            if use_lora:
                st.caption("Requiere un worker Wan2.2 con esos archivos .safetensors ya cargados.")
                lora_high = st.text_input("LoRA high (.safetensors)", placeholder="mi_estilo_high.safetensors")
                lora_low = st.text_input("LoRA low (.safetensors)", placeholder="mi_estilo_low.safetensors")
                c_lw1, c_lw2 = st.columns(2)
                with c_lw1:
                    lora_high_w = st.slider("Peso high", 0.0, 2.0, 1.0, 0.05)
                with c_lw2:
                    lora_low_w = st.slider("Peso low", 0.0, 2.0, 1.0, 0.05)

    seed_input = st.number_input(
        "Semilla (0 = aleatoria única)",
        min_value=0,
        value=0,
        step=1,
    )

    st.divider()
    st.caption("Estado de módulos")
    st.success("Fase 1: Constructor local ($0)")
    st.success("Fase 2: Google Drive opcional")
    st.success("Fase 3: GPU Imagen + Video")
    st.success("Fase 4: Editor / Ensamblador ($0)")

# --- ÁREA PRINCIPAL ---
st.title("🎬 AI Studio Cloud")
st.caption("Motor creativo sin restricciones — Desarrollo propio en la nube")

tab_gen, tab_editor, tab_drive = st.tabs(
    ["✨ Generador", "🎞️ Editor / Ensamblador ($0)", "☁️ Galería Google Drive"]
)

# --- PESTAÑA 1: GENERADOR ---
with tab_gen:
    col1, col2 = st.columns([1, 1], gap="large")

    with col1:
        st.subheader("1. Tu escena base")
        raw_idea = st.text_area(
            "Describe el sujeto y la acción (en inglés para mejores resultados en GPU):",
            height=160,
            placeholder="Ej: The parked sand-colored sedan turns on its bright headlights, white exhaust smoke puffs out...",
        )

        ref_image_bytes = None
        if media_type == "Video":
            st.markdown("**Imagen base para animar (opcional / Imagen → Video):**")
            uploaded_ref = st.file_uploader(
                "Sube una foto para darle movimiento",
                type=["png", "jpg", "jpeg", "webp"],
                key="video_ref_upload",
            )
            if uploaded_ref is not None:
                ref_image_bytes = uploaded_ref.getvalue()
                st.image(ref_image_bytes, width=220, caption="Imagen base cargada")
            elif st.session_state.last_video is not None and st.checkbox(
                "Continuar desde el último fotograma del último video (encadenar escena)"
            ):
                try:
                    ref_image_bytes = extract_last_frame(st.session_state.last_video)
                    st.image(ref_image_bytes, width=220, caption="Último fotograma del video anterior")
                except Exception as e:
                    st.warning(f"No se pudo extraer el último fotograma: {e}")
            elif st.session_state.last_image is not None and st.checkbox(
                "Usar la última imagen generada con FLUX como base"
            ):
                ref_image_bytes = st.session_state.last_image
                st.image(ref_image_bytes, width=220, caption="Última imagen FLUX")

            if ref_image_bytes is not None and use_sidebar_styles:
                st.caption("En Imagen → Video se conservan el encuadre, lente e iluminación de tu foto original.")

        if st.button("🛠️ Armar guion técnico ($0)", type="primary", use_container_width=True):
            if not raw_idea.strip():
                st.warning("Escribe primero la escena base.")
            else:
                st.session_state.editable_prompt = build_local_prompt(
                    idea=raw_idea,
                    media_type=media_type,
                    style=style,
                    lighting=lighting,
                    shot=shot,
                    lens=lens,
                    camera_motion=camera_motion,
                    is_i2v=(ref_image_bytes is not None),
                    profile=profile,
                )
                st.session_state.last_built_idea = raw_idea.strip()

    with col2:
        st.subheader("2. Prompt maestro (editable)")
        final_prompt = st.text_area(
            "Este es el prompt final que recibirá la GPU:",
            height=180,
            key="editable_prompt",
        )

        if (
            raw_idea.strip()
            and st.session_state.editable_prompt.strip()
            and st.session_state.last_built_idea != raw_idea.strip()
        ):
            st.info(
                "Editaste 'Tu escena base'. Pulsa **Armar guion técnico ($0)** si quieres actualizar el prompt maestro antes de generar."
            )

        if final_prompt and re.search(r"[áéíóúÁÉÍÓÚñÑ¿¡]", final_prompt):
            st.warning("El prompt contiene caracteres en español. Tradúcelo a inglés antes de gastar GPU.")

        if st.button(
            f"🚀 Generar {media_type} en GPU",
            type="primary",
            use_container_width=True,
        ):
            if not final_prompt.strip():
                st.warning("Primero arma o escribe un prompt en el cuadro de arriba.")
            elif media_type == "Video" and use_lora and (not lora_high.strip() or not lora_low.strip()):
                st.warning("Completa ambos archivos LoRA ('high' y 'low') o desactiva la casilla.")
            elif media_type == "Imagen":
                try:
                    st.session_state.last_drive_link = ""
                    width, height = ASPECT_DIMENSIONS[aspect_ratio]
                    seed = random.randint(1, 999_999_999) if seed_input == 0 else int(seed_input)
                    st.session_state.last_seed = seed
                    workflow = build_flux_workflow(
                        prompt=final_prompt,
                        width=width,
                        height=height,
                        seed=seed,
                    )

                    with st.spinner("Encendiendo GPU en RunPod y generando imagen..."):
                        img_bytes = run_comfyui_job(
                            api_key=st.secrets["RUNPOD_API_KEY"],
                            endpoint_id=st.secrets["RUNPOD_ENDPOINT_ID"],
                            workflow=workflow,
                        )

                    st.session_state.last_image = img_bytes
                    st.session_state.last_run_info = (
                        f"Imagen | Perfil: {profile} | {width}x{height} | Semilla: {seed}"
                    )

                    if auto_save_drive:
                        with st.spinner("Guardando automáticamente en Google Drive..."):
                            service = init_drive()
                            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                            res = upload_bytes(
                                service=service,
                                folder_id=st.secrets["GDRIVE_FOLDER_ID"],
                                file_bytes=img_bytes,
                                filename=f"ai_studio_img_{stamp}.png",
                                mime_type="image/png",
                            )
                            st.session_state.last_drive_link = res.get("webViewLink", "")
                            st.session_state.gallery_files = None
                        st.success(f"¡Imagen generada y guardada en tu Google Drive! (Semilla: {seed})")
                    else:
                        st.success(
                            f"¡Imagen lista solo en esta sesión! (Semilla: {seed}) — "
                            "Descárgala abajo; no se subió a Google Drive."
                        )
                except KeyError as e:
                    st.error(f"Falta una credencial en Streamlit Secrets: {e}")
                except Exception as e:
                    st.error(f"Error durante la generación de imagen: {e}")
            else:
                try:
                    st.session_state.last_video_link = ""
                    width, height = VIDEO_DIMENSIONS[aspect_ratio]
                    seed = random.randint(1, 999_999_999) if seed_input == 0 else int(seed_input)
                    st.session_state.last_seed = seed
                    lora_pairs = None
                    if use_lora:
                        lora_pairs = [
                            {
                                "high": lora_high.strip(),
                                "low": lora_low.strip(),
                                "high_weight": lora_high_w,
                                "low_weight": lora_low_w,
                            }
                        ]

                    with st.spinner(
                        "Encendiendo GPU de video en RunPod (LTX / Wan2.2)... "
                        "Esto puede tardar entre 1 y 3 minutos."
                    ):
                        vid_bytes = run_video_job(
                            api_key=st.secrets["RUNPOD_API_KEY"],
                            endpoint_id=st.secrets["RUNPOD_VIDEO_ENDPOINT_ID"],
                            prompt=final_prompt,
                            image_bytes=ref_image_bytes,
                            width=width,
                            height=height,
                            seed=seed,
                            negative_prompt=vid_neg if use_custom_vid_params else None,
                            length=vid_length if use_custom_vid_params else None,
                            steps=vid_steps if use_custom_vid_params else None,
                            cfg=vid_cfg if use_custom_vid_params else None,
                            lora_pairs=lora_pairs,
                        )

                    st.session_state.last_video = vid_bytes
                    mode_label = "I2V (con imagen base)" if ref_image_bytes else "T2V (solo texto)"
                    params_label = (
                        f"Manual (steps={vid_steps}, cfg={vid_cfg}, length={vid_length})"
                        if use_custom_vid_params
                        else "Defaults del worker"
                    )
                    st.session_state.last_run_info = (
                        f"Video {mode_label} | Perfil: {profile} | {width}x{height} | "
                        f"Cámara: {camera_motion} | {params_label} | Semilla: {seed}"
                    )

                    if auto_save_drive:
                        with st.spinner("Guardando video automáticamente en Google Drive..."):
                            service = init_drive()
                            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                            res = upload_bytes(
                                service=service,
                                folder_id=st.secrets["GDRIVE_FOLDER_ID"],
                                file_bytes=vid_bytes,
                                filename=f"ai_studio_vid_{stamp}.mp4",
                                mime_type="video/mp4",
                            )
                            st.session_state.last_video_link = res.get("webViewLink", "")
                            st.session_state.gallery_files = None
                        st.success(f"¡Video generado y guardado en tu Google Drive! (Semilla: {seed})")
                    else:
                        st.success(
                            f"¡Video listo solo en esta sesión! (Semilla: {seed}) — "
                            "Descárgala abajo; no se subió a Google Drive."
                        )
                except KeyError as e:
                    st.error(f"Falta una credencial en Streamlit Secrets: {e}")
                except Exception as e:
                    st.error(f"Error durante la generación de video: {e}")

        if st.session_state.last_run_info:
            st.caption(f"Última ejecución: {st.session_state.last_run_info}")

    if st.session_state.last_image:
        st.divider()
        st.subheader("🖼️ Última imagen generada")
        st.image(st.session_state.last_image, use_container_width=True)
        c_dl, c_link = st.columns(2)
        with c_dl:
            st.download_button(
                "⬇️ Descargar PNG",
                data=st.session_state.last_image,
                file_name="ai_studio_result.png",
                mime="image/png",
                use_container_width=True,
            )
        with c_link:
            if st.session_state.last_drive_link:
                st.link_button(
                    "☁️ Abrir en Google Drive",
                    url=st.session_state.last_drive_link,
                    use_container_width=True,
                )

    if st.session_state.last_video:
        st.divider()
        st.subheader("🎥 Último video generado")
        st.video(st.session_state.last_video)
        c_dlv, c_linkv = st.columns(2)
        with c_dlv:
            st.download_button(
                "⬇️ Descargar MP4",
                data=st.session_state.last_video,
                file_name="ai_studio_video.mp4",
                mime="video/mp4",
                use_container_width=True,
            )
        with c_linkv:
            if st.session_state.last_video_link:
                st.link_button(
                    "☁️ Abrir video en Google Drive",
                    url=st.session_state.last_video_link,
                    use_container_width=True,
                )

# --- PESTAÑA 2: EDITOR / ENSAMBLADOR ($0) ---
with tab_editor:
    st.subheader("🎞️ Armar contenido nuevo desde tus fotos y videos ($0 en GPU)")
    st.caption(
        "Sube varias imágenes y/o clips de video en el orden que prefieras. "
        "El sistema los ajustará al mismo formato y los unirá en un solo MP4."
    )

    uploaded_media = st.file_uploader(
        "Selecciona tus fotos y videos (puedes elegir varios a la vez):",
        type=["png", "jpg", "jpeg", "webp", "mp4", "mov", "webm"],
        accept_multiple_files=True,
    )

    c_ed1, c_ed2, c_ed3 = st.columns([2, 2, 1])
    with c_ed1:
        out_format = st.selectbox(
            "Formato del video final",
            ["16:9 Horizontal (1280x720)", "9:16 Vertical / Reels (720x1280)", "1:1 Cuadrado (720x720)"],
        )
    with c_ed2:
        img_secs = st.slider("Duración de cada foto (segundos)", 1.0, 10.0, 3.0, 0.5)
    with c_ed3:
        enable_ken_burns = st.checkbox("Zoom suave en fotos", value=True)

    c_au1, c_au2 = st.columns([2, 1])
    with c_au1:
        bg_music = st.file_uploader(
            "Música o audio de fondo (opcional):",
            type=["mp3", "wav", "m4a"],
            key="editor_music",
        )
    with c_au2:
        music_vol = st.slider("Volumen de fondo", 0.05, 1.0, 0.25, 0.05) if bg_music else 0.25

    RES_MAP = {
        "16:9 Horizontal (1280x720)": (1280, 720),
        "9:16 Vertical / Reels (720x1280)": (720, 1280),
        "1:1 Cuadrado (720x720)": (720, 720),
    }

    if uploaded_media:
        st.write(f"**Archivos en cola ({len(uploaded_media)}):** " + ", ".join(f.name for f in uploaded_media))

        if st.button("🎬 Ensamblar video final ($0)", type="primary", use_container_width=True):
            try:
                st.session_state.assembled_link = ""
                with st.spinner("Ensamblando fotos y clips en un nuevo MP4..."):
                    mp4_bytes = assemble_media(
                        uploaded_files=uploaded_media,
                        image_duration=img_secs,
                        resolution=RES_MAP[out_format],
                        ken_burns=enable_ken_burns,
                        music_bytes=bg_music.getvalue() if bg_music else None,
                        music_ext=os.path.splitext(bg_music.name)[1].lower() if bg_music else ".mp3",
                        music_volume=music_vol,
                    )
                st.session_state.assembled_video = mp4_bytes

                if auto_save_drive:
                    with st.spinner("Subiendo video ensamblado a Google Drive..."):
                        service = init_drive()
                        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                        res = upload_bytes(
                            service=service,
                            folder_id=st.secrets["GDRIVE_FOLDER_ID"],
                            file_bytes=mp4_bytes,
                            filename=f"ai_studio_ensamblado_{stamp}.mp4",
                            mime_type="video/mp4",
                        )
                        st.session_state.assembled_link = res.get("webViewLink", "")
                        st.session_state.gallery_files = None
                    st.success("¡Video ensamblado y guardado en tu Google Drive!")
                else:
                    st.success("¡Video ensamblado listo para descarga local! (No se subió a Google Drive).")
            except Exception as e:
                st.error(f"Error al ensamblar el video: {e}")

    if st.session_state.assembled_video:
        st.divider()
        st.video(st.session_state.assembled_video)
        c_da, c_la = st.columns(2)
        with c_da:
            st.download_button(
                "⬇️ Descargar MP4 ensamblado",
                data=st.session_state.assembled_video,
                file_name="ai_studio_ensamblado.mp4",
                mime="video/mp4",
                use_container_width=True,
            )
        with c_la:
            if st.session_state.assembled_link:
                st.link_button(
                    "☁️ Abrir en Google Drive",
                    url=st.session_state.assembled_link,
                    use_container_width=True,
                )

# --- PESTAÑA 3: GALERÍA GOOGLE DRIVE ---
with tab_drive:
    st.subheader("Conexión con tus 5 TB de Google Drive")
    c1, c2 = st.columns(2)

    with c1:
        if st.button("🔍 Verificar conexión y espacio", use_container_width=True):
            try:
                service = init_drive()
                info = test_connection(service, st.secrets["GDRIVE_FOLDER_ID"])
                st.success(
                    f"Conectado a carpeta **{info['folder_name']}** — "
                    f"Usado: {info['usage_gb']} GB de {info['limit_gb']} GB"
                )
            except KeyError:
                st.error("Faltan las variables GDRIVE_* en tus Secrets de Streamlit.")
            except Exception as e:
                st.error(f"Error de conexión con Drive: {e}")

    with c2:
        if st.button("📤 Subir archivo de prueba", use_container_width=True):
            try:
                service = init_drive()
                stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                res = upload_bytes(
                    service=service,
                    folder_id=st.secrets["GDRIVE_FOLDER_ID"],
                    file_bytes=f"Prueba exitosa desde AI Studio Cloud - {stamp}".encode("utf-8"),
                    filename=f"prueba_conexion_{stamp}.txt",
                    mime_type="text/plain",
                )
                st.session_state.gallery_files = None
                st.success(f"Subido correctamente: [{res['name']}]({res['webViewLink']})")
            except Exception as e:
                st.error(f"Error al subir archivo: {e}")

    st.divider()
    if st.button("🔄 Actualizar galería"):
        st.session_state.gallery_files = None
        st.rerun()

    try:
        if st.session_state.gallery_files is None:
            service = init_drive()
            st.session_state.gallery_files = list_gallery(service, st.secrets["GDRIVE_FOLDER_ID"])

        files = st.session_state.gallery_files
        if not files:
            st.info("La carpeta está vacía. Genera tu primera imagen o video para verlo aquí.")
        else:
            for f in files:
                size_mb = round(int(f.get("size", 0)) / (1024**2), 2)
                st.markdown(f"- **[{f['name']}]({f['webViewLink']})** (`{f['mimeType']}`, {size_mb} MB)")
    except KeyError:
        st.warning("Configura las 4 claves `GDRIVE_*` en Secrets para activar la galería.")
    except Exception as e:
        st.error(f"No se pudo cargar la galería: {e}")
