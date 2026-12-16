import streamlit as st
from modules.prompt_expander import expand_prompt

st.set_page_config(
    page_title="AI Studio Cloud",
    page_icon="🎬",
    layout="wide",
)

# Inicializar estado de sesión
if "expanded_prompt" not in st.session_state:
    st.session_state.expanded_prompt = ""

# --- BARRA LATERAL: CONFIGURACIÓN ---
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
    st.info("Fase 2: Google Drive (pendiente)")
    st.info("Fase 3: GPU RunPod (pendiente)")

# --- ÁREA PRINCIPAL ---
st.title("🎬 AI Studio Cloud")
st.caption("Motor creativo sin restricciones — Desarrollo propio en la nube")

col1, col2 = st.columns([1, 1], gap="large")

with col1:
    st.subheader("1. Tu idea (sin filtros)")
    raw_idea = st.text_area(
        "Describe exactamente lo que quieres crear (en español o inglés):",
        height=180,
        placeholder="Ej: Un auto clásico recorriendo una carretera costera bajo tormenta eléctrica de noche, reflejos de neón en el asfalto mojado...",
    )

    if st.button("✨ Desarrollar descripción con IA", type="primary", use_container_width=True):
        if not raw_idea.strip():
            st.warning("Escribe primero una idea para expandir.")
        else:
            try:
                api_key = st.secrets["LLM_API_KEY"]
                base_url = st.secrets["LLM_BASE_URL"]
                model = st.secrets["LLM_MODEL"]

                with st.spinner("Redactando dirección de arte y detalles técnicos..."):
                    st.session_state.expanded_prompt = expand_prompt(
                        idea=raw_idea,
                        media_type=media_type,
                        style=style,
                        camera_motion=camera_motion,
                        api_key=api_key,
                        base_url=base_url,
                        model=model,
                    )
            except KeyError:
                st.error("Faltan las credenciales LLM en `.streamlit/secrets.toml`.")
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
