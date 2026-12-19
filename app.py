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
