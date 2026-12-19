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
from modules.runpod_client import build_flux_workflow, run_comfyui_job

st.set_page_config(
    page_title="AI Studio Cloud",
    page_icon="🎬",
    layout="wide",
)

if "editable_prompt" not in st.session_state:
    st.session_state.editable_prompt = ""
if "last_image" not in st.session_state:
    st.session_state.last_image = None
if "last_drive_link" not in st.session_state:
    st.session_state.last_drive_link = ""

ASPECT_DIMENSIONS = {
    "16:9 (Horizontal)": (1344, 768),
    "9:16 (Vertical / Reels)": (768, 1344),
    "1:1 (Cuadrado)": (1024, 1024),
    "4:5 (Retrato)": (896, 1152),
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

    aspect_ratio = st.selectbox(
        "Relación de aspecto",
        list(ASPECT_DIMENSIONS.keys()),
    )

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
    st.success("Fase 3: GPU RunPod conectada")

# --- ÁREA PRINCIPAL ---
st.title("🎬 AI Studio Cloud")
st.caption("Motor creativo sin restricciones — Desarrollo propio en la nube")

tab_gen, tab_drive = st.tabs(["✨ Generador", "☁️ Galería Google Drive"])

with tab_gen:
    col1, col2 = st.columns([1, 1], gap="large")

    with col1:
        st.subheader("1. Tu escena base")
        raw_idea = st.text_area(
            "Describe el sujeto y la acción (en inglés para mejores resultados en GPU):",
            height=180,
            placeholder="Ej: A classic 1997 sedan driving on a coastal highway during a thunderstorm at night...",
        )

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
            elif media_type == "Video":
                st.info(
                    "El endpoint actual está configurado con FLUX para imágenes. "
                    "Cambia el formato a 'Imagen' en la barra lateral para probarlo ahora."
                )
            else:
                try:
                    width, height = ASPECT_DIMENSIONS[aspect_ratio]
                    seed = random.randint(1, 999_999_999)
                    workflow = build_flux_workflow(
                        prompt=final_prompt,
                        width=width,
                        height=height,
                        seed=seed,
                    )

                    with st.spinner(
                        "Encendiendo GPU en RunPod y generando imagen... "
                        "(el primer arranque en frío puede tardar 30–60 s)"
                    ):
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
                            filename=f"ai_studio_{stamp}.png",
                            mime_type="image/png",
                        )
                        st.session_state.last_drive_link = res.get("webViewLink", "")

                    st.success("¡Imagen generada y guardada en tu Google Drive!")
                except KeyError as e:
                    st.error(f"Falta una credencial en Streamlit Secrets: {e}")
                except Exception as e:
                    st.error(f"Error durante la generación: {e}")

    if st.session_state.last_image:
        st.divider()
        st.subheader("🖼️ Último resultado")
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
            st.info("La carpeta está vacía. Genera tu primera imagen para verla aquí.")
        else:
            for f in files:
                st.markdown(f"- **[{f['name']}]({f['webViewLink']})** (`{f['mimeType']}`)")
    except KeyError:
        st.warning("Configura las 4 claves `GDRIVE_*` en Secrets para activar la galería.")
    except Exception as e:
        st.error(f"No se pudo cargar la galería: {e}")
