import io
from google.oauth2.credentials import Credentials
from google.auth.transport.requests import Request
from googleapiclient.discovery import build
from googleapiclient.http import MediaIoBaseUpload


def get_drive_service(client_id: str, client_secret: str, refresh_token: str):
    """Inicializa y refresca el cliente autenticado de Google Drive."""
    creds = Credentials(
        token=None,
        refresh_token=refresh_token,
        token_uri="https://oauth2.googleapis.com/token",
        client_id=client_id,
        client_secret=client_secret,
        scopes=["https://www.googleapis.com/auth/drive"],
    )
    creds.refresh(Request())
    return build("drive", "v3", credentials=creds)


def test_connection(service, folder_id: str) -> dict:
    """Verifica el acceso a la carpeta destino y devuelve espacio disponible."""
    folder = service.files().get(fileId=folder_id, fields="id, name").execute()
    about = service.about().get(fields="storageQuota").execute()
    quota = about.get("storageQuota", {})
    limit_gb = int(quota.get("limit", 0)) / (1024**3)
    usage_gb = int(quota.get("usage", 0)) / (1024**3)
    return {
        "folder_name": folder.get("name"),
        "limit_gb": round(limit_gb, 1),
        "usage_gb": round(usage_gb, 1),
    }


def upload_bytes(
    service,
    folder_id: str,
    file_bytes: bytes,
    filename: str,
    mime_type: str,
) -> dict:
    """Sube una imagen o video en memoria directamente a tu carpeta de Drive."""
    file_metadata = {"name": filename, "parents": [folder_id]}
    media = MediaIoBaseUpload(io.BytesIO(file_bytes), mimetype=mime_type, resumable=True)
    uploaded = (
        service.files()
        .create(body=file_metadata, media_body=media, fields="id, name, webViewLink")
        .execute()
    )
    return uploaded


def list_gallery(service, folder_id: str, max_items: int = 20) -> list:
    """Lista los archivos más recientes dentro de tu carpeta de Drive."""
    query = f"'{folder_id}' in parents and trashed = false"
    results = (
        service.files()
        .list(
            q=query,
            pageSize=max_items,
            orderBy="createdTime desc",
            fields="files(id, name, mimeType, size, createdTime, webViewLink)",
        )
        .execute()
    )
    return results.get("files", [])
