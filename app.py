import streamlit as st
from datetime import datetime
from modules.prompt_expander import expand_prompt
from modules.drive_manager import get_drive_service, test_connection, upload_bytes, list_gallery

st.set_page_config(
    page_title="AI Studio Cloud",
    page_icon="🎬",
    layout="wide",
)

if "expanded_prompt" not in st.session_state:
    st.session_state.expanded_prompt = ""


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
        ["16:9 (Horizontal)", "9:16 (Vertical / Reels)", "1:1 (Cuadrado)", "4:5 (Retrato)"],
    )

    style = st.selectbox(
        "Estilo visual",
        [
            "Fotorrealista / Cine 35mm",
            "Hiperrealista / Raw Photo",
            "Oscuro / Neo-Noir",
            "Ciencia Ficción / Cyberpunk",
            "Animación 3D / Unreal Engine 5",
            "Estilo libre (seguir solo mi descripción)",
        ],
    )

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
    st.success("Fase 1: Expansor LLM listo")
    st.success("Fase 2: Google Drive integrado")
    st.info("Fase 3: GPU RunPod (pendiente)")

# --- ÁREA PRINCIPAL ---
st.title("🎬 AI Studio Cloud")
st.caption("Motor creativo sin restricciones — Desarrollo propio en la nube")

tab_gen, tab_drive = st.tabs(["✨ Generador", "☁️ Galería Google Drive"])

with tab_gen:
    col1, col2 = st.columns([1, 1], gap="large")

    with col1:
        st.subheader("1. Tu idea (sin filtros)")
        raw_idea = st.text_area(
            "Describe exactamente lo que quieres crear (en español o inglés):",
            height=180,
            placeholder="Ej: Un auto clásico recorriendo una carretera costera bajo tormenta eléctrica de noche...",
        )

        if st.button("✨ Desarrollar descripción con IA", type="primary", use_container_width=True):
            if not raw_idea.strip():
                st.warning("Escribe primero una idea para expandir.")
            else:
                try:
                    with st.spinner("Redactando dirección de arte y detalles técnicos..."):
                        st.session_state.expanded_prompt = expand_prompt(
                            idea=raw_idea,
                            media_type=media_type,
                            style=style,
                            camera_motion=camera_motion,
                            api_key=st.secrets["LLM_API_KEY"],
                            base_url=st.secrets["LLM_BASE_URL"],
                            model=st.secrets["LLM_MODEL"],
                        )
                except KeyError:
                    st.error("Faltan las credenciales LLM en Secrets.")
                except Exception as e:
                    st.error(f"Error al conectar con el LLM: {e}")

    with col2:
        st.subheader("2. Prompt maestro (editable)")
        final_prompt = st.text_area(
            "Este es el prompt técnico en inglés que recibirá la GPU:",
            value=st.session_state.expanded_prompt,
            height=180,
            key="editable_prompt",
        )

        st.button(
            f"🚀 Generar {media_type} en GPU (Conectar en Fase 3)",
            disabled=True,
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
            st.info("La carpeta está vacía. Usa 'Subir archivo de prueba' para verificar la escritura.")
        else:
            for f in files:
                st.markdown(f"- **[{f['name']}]({f['webViewLink']})** (`{f['mimeType']}`)")
    except KeyError:
        st.warning("Configura las 4 claves `GDRIVE_*` en Secrets para activar la galería.")
    except Exception as e:
        st.error(f"No se pudo cargar la galería: {e}")
