import random
from datetime import datetime
import streamlit as st
from modules.prompt_expander import (
    build_local_prompt,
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
from modules.video_editor import assemble_media

st.set_page_config(
    page_title="AI Studio Cloud",
    page_icon="🎬",
    layout="wide",
)

for key, default in {
    "editable_prompt": "",
    "last_image": None,
    "last_drive_link": "",
    "last_video": None,
    "last_video_link": "",
    "assembled_video": None,
    "assembled_link": "",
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
    "4:5 (Retrato)": (576, 720),
}


def init_drive():
    """Carga el servicio de Drive usando Streamlit Secrets."""
    return get_drive_service(
        client_id=st.secrets["GDRIVE_CLIENT_ID"],
        client_secret=st.secrets["GDRIVE_CLIENT_SECRET"],
        refresh_token=st.secrets["GDRIVE_REFRESH_TOKEN"],
    )


# --- BARRA LATERAL ---
with st.sidebar:
    st.title("⚙️ Parámetros")

    media_type = st.radio("Formato de salida", ["Imagen", "Video"], horizontal=True)
    aspect_ratio = st.selectbox("Relación de aspecto", list(ASPECT_DIMENSIONS.keys()))
    style = st.selectbox("Estilo visual", list(STYLE_MAP.keys()))
    lighting = st.selectbox("Iluminación", list(LIGHTING_MAP.keys()))
    shot = st.selectbox("Plano / Encuadre", list(SHOT_MAP.keys()))
    lens = st.selectbox("Lente / Cámara", list(LENS_MAP.keys()))

    camera_motion = "Static"
    if media_type == "Video":
        camera_motion = st.selectbox(
            "Movimiento de cámara",
            [
                "Smooth cinematic tracking shot",
                "Slow dolly zoom in",
                "Handheld dynamic camera",
                "Orbit 360 around subject",
                "Drone aerial sweep",
                "Static locked-off shot",
            ],
        )

    st.divider()
    st.caption("Estado de módulos")
    st.success("Fase 1: Constructor local ($0)")
    st.success("Fase 2: Google Drive integrado")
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
            placeholder="Ej: A German shepherd running across a sunny mountain meadow...",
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
            elif st.session_state.last_image is not None:
                if st.checkbox("Usar la última imagen generada con FLUX como base"):
                    ref_image_bytes = st.session_state.last_image
                    st.image(ref_image_bytes, width=220, caption="Última imagen FLUX")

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
                )

    with col2:
        st.subheader("2. Prompt maestro (editable)")
        final_prompt = st.text_area(
            "Este es el prompt final que recibirá la GPU:",
            height=180,
            key="editable_prompt",
        )

        if st.button(
            f"🚀 Generar {media_type} en GPU",
            type="primary",
            use_container_width=True,
        ):
            if not final_prompt.strip():
                st.warning("Primero arma o escribe un prompt en el cuadro de arriba.")
            elif media_type == "Imagen":
                try:
                    width, height = ASPECT_DIMENSIONS[aspect_ratio]
                    seed = random.randint(1, 999_999_999)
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

                    st.success("¡Imagen generada y guardada en tu Google Drive!")
                except KeyError as e:
                    st.error(f"Falta una credencial en Streamlit Secrets: {e}")
                except Exception as e:
                    st.error(f"Error durante la generación de imagen: {e}")
            else:
                try:
                    width, height = VIDEO_DIMENSIONS[aspect_ratio]
                    seed = random.randint(1, 999_999_999)

                    with st.spinner(
                        "Encendiendo GPU de video en RunPod (Wan2.2)... "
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
                        )

                    st.session_state.last_video = vid_bytes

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

                    st.success("¡Video generado y guardado en tu Google Drive!")
                except KeyError as e:
                    st.error(f"Falta una credencial en Streamlit Secrets: {e}")
                except Exception as e:
                    st.error(f"Error durante la generación de video: {e}")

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

    c_ed1, c_ed2 = st.columns(2)
    with c_ed1:
        out_format = st.selectbox(
            "Formato del video final",
            ["16:9 Horizontal (1280x720)", "9:16 Vertical / Reels (720x1280)", "1:1 Cuadrado (720x720)"],
        )
    with c_ed2:
        img_secs = st.slider("Duración de cada foto (segundos)", 1.0, 10.0, 3.0, 0.5)

    RES_MAP = {
        "16:9 Horizontal (1280x720)": (1280, 720),
        "9:16 Vertical / Reels (720x1280)": (720, 1280),
        "1:1 Cuadrado (720x720)": (720, 720),
    }

    if uploaded_media:
        st.write(f"**Archivos en cola ({len(uploaded_media)}):** " + ", ".join(f.name for f in uploaded_media))

        if st.button("🎬 Ensamblar video final ($0)", type="primary", use_container_width=True):
            try:
                with st.spinner("Ensamblando fotos y clips en un nuevo MP4..."):
                    mp4_bytes = assemble_media(
                        uploaded_files=uploaded_media,
                        image_duration=img_secs,
                        resolution=RES_MAP[out_format],
                    )
                st.session_state.assembled_video = mp4_bytes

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

                st.success("¡Video ensamblado y guardado en tu Google Drive!")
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
                st.success(f"Subido correctamente: [{res['name']}]({res['webViewLink']})")
            except Exception as e:
                st.error(f"Error al subir archivo: {e}")

    st.divider()
    if st.button("🔄 Actualizar galería"):
        st.rerun()

    try:
        service = init_drive()
        files = list_gallery(service, st.secrets["GDRIVE_FOLDER_ID"])
        if not files:
            st.info("La carpeta está vacía. Genera tu primera imagen o video para verlo aquí.")
        else:
            for f in files:
                st.markdown(f"- **[{f['name']}]({f['webViewLink']})** (`{f['mimeType']}`)")
    except KeyError:
        st.warning("Configura las 4 claves `GDRIVE_*` en Secrets para activar la galería.")
    except Exception as e:
        st.error(f"No se pudo cargar la galería: {e}")
