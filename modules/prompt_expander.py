PROFILE_PRESETS = {
    "Personalizado (usar barra lateral)": {
        "suffix": "",
        "auto_save_drive": True,
        "use_sidebar": True,
        "default_neg": "static image, frozen frame, blurry, low quality, distorted, watermark",
    },
    "Market Radar (Fintech / SaaS)": {
        "suffix": "clean modern fintech aesthetic, sleek dark studio lighting, high-contrast minimal UI accents, crisp sharp focus, commercial corporate production",
        "i2v_suffix": "clean modern fintech aesthetic, crisp sharp focus, commercial corporate production",
        "auto_save_drive": True,
        "use_sidebar": False,
        "default_neg": "cluttered, blurry, cartoonish, distorted text, low resolution, watermark",
    },
    "Ingeniería mecánica (Taller / Técnico)": {
        "suffix": "authentic automotive workshop lighting, crisp metallic textures, documentary engineering photography, realistic oil and metal details, sharp focus",
        "i2v_suffix": "documentary engineering photography, sharp focus",
        "auto_save_drive": True,
        "use_sidebar": False,
        "default_neg": "cgi look, plastic texture, blurry, warped gears, extra parts, watermark",
    },
    "Libre (solo mi descripción)": {
        "suffix": "",
        "auto_save_drive": False,
        "use_sidebar": False,
        "default_neg": "static image, frozen frame, blurry, low quality, distorted, watermark",
    },
}

STYLE_MAP = {
    "Fotorrealista / Cine 35mm": "35mm film photography, cinematic color grading, natural skin texture, film grain, shot on Arri Alexa",
    "Hiperrealista / Raw Photo": "raw photo, hyperrealistic, 8k UHD, sharp focus, intricate details, DSLR, unedited realistic texture",
    "Oscuro / Neo-Noir": "neo-noir aesthetic, high contrast shadows, moody dark atmosphere, deep blacks, dramatic silhouette",
    "Ciencia Ficción / Cyberpunk": "futuristic sci-fi, cyberpunk atmosphere, neon reflections, volumetric fog, high-tech details",
    "Animación 3D / Unreal Engine 5": "3D render, Unreal Engine 5, Octane render, ray tracing, physically based rendering, ultra detailed",
    "Estilo libre (solo mi descripción)": "",
}

LIGHTING_MAP = {
    "Natural / Hora dorada": "golden hour sunlight, warm natural rim light, soft shadows",
    "Nocturna / Neón": "night scene, neon ambient lighting, wet reflective surfaces",
    "Dramática / Chiaroscuro": "dramatic chiaroscuro lighting, strong directional key light, deep shadows",
    "Estudio / Profesional": "professional studio lighting, softbox key light, clean catchlights",
    "Nublado / Difusa": "overcast diffused daylight, soft even lighting, atmospheric haze",
}

SHOT_MAP = {
    "Plano medio (Medium Shot)": "medium shot, balanced framing",
    "Primer plano (Close-up)": "close-up shot, intense focus on subject details",
    "Plano general (Wide Shot)": "wide angle establishing shot, expansive environment",
    "Ángulo contrapicado (Low Angle)": "low angle shot, imposing perspective",
    "Vista aérea / Dron": "aerial top-down drone perspective",
}

LENS_MAP = {
    "35mm (Cine clásico)": "35mm lens, natural depth of field",
    "50mm f/1.4 (Retrato con bokeh)": "50mm f/1.4 lens, shallow depth of field, creamy bokeh",
    "85mm (Telefoto cinematográfico)": "85mm portrait lens, compressed background, sharp subject",
    "24mm (Gran angular)": "24mm wide-angle lens, deep focus, dynamic perspective",
}

NO_CAMERA_MOTION = "Según mi prompt (no añadir)"


def _format_camera_clause(camera_motion: str, cinematic_tail: bool = True) -> str:
    """Devuelve la instrucción de cámara solo si el usuario eligió una explícitamente."""
    if not camera_motion or camera_motion == NO_CAMERA_MOTION:
        return ""
    if camera_motion.lower().startswith("static"):
        return "static locked-off camera, natural realistic subject motion" + (", 24fps" if cinematic_tail else "")
    return f"camera movement: {camera_motion}, smooth fluid motion" + (", 24fps" if cinematic_tail else "")


def build_local_prompt(
    idea: str,
    media_type: str,
    style: str,
    lighting: str,
    shot: str,
    lens: str,
    camera_motion: str = NO_CAMERA_MOTION,
    is_i2v: bool = False,
    profile: str = "Personalizado (usar barra lateral)",
) -> str:
    """Ensambla un prompt técnico estructurado localmente sin APIs externas."""
    clean_idea = (idea or "").strip().rstrip(" ,.")
    preset = PROFILE_PRESETS.get(profile, PROFILE_PRESETS["Personalizado (usar barra lateral)"])

    if profile == "Libre (solo mi descripción)":
        if media_type == "Video":
            cam_clause = _format_camera_clause(camera_motion, cinematic_tail=False)
            return ", ".join(p for p in (clean_idea, cam_clause) if p)
        return clean_idea

    if not preset["use_sidebar"]:
        parts = [clean_idea]
        # En Imagen -> Video se usa la versión sin iluminación ni texturas nuevas
        suffix = preset.get("i2v_suffix", preset["suffix"]) if is_i2v else preset["suffix"]
        if suffix:
            parts.append(suffix)
        if media_type == "Video":
            cam_clause = _format_camera_clause(camera_motion, cinematic_tail=True)
            if cam_clause:
                parts.append(cam_clause)
        else:
            parts.append("high detail, sharp focus")
        return ", ".join([p for p in parts if p])

    if style == "Estilo libre (solo mi descripción)":
        if media_type == "Video":
            cam_clause = _format_camera_clause(camera_motion, cinematic_tail=False)
            return ", ".join(p for p in (clean_idea, cam_clause) if p)
        return clean_idea

    parts = [clean_idea]

    # En Imagen -> Video evitamos sobreescribir encuadre/lente/luz de la foto original
    if not is_i2v:
        if shot in SHOT_MAP:
            parts.append(SHOT_MAP[shot])
        if lens in LENS_MAP:
            parts.append(LENS_MAP[lens])
        if lighting in LIGHTING_MAP:
            parts.append(LIGHTING_MAP[lighting])

    if style in STYLE_MAP and STYLE_MAP[style]:
        parts.append(STYLE_MAP[style])

    if media_type == "Video":
        cam_clause = _format_camera_clause(camera_motion, cinematic_tail=True)
        if cam_clause:
            parts.append(cam_clause)
    else:
        parts.append("high detail, sharp focus")

    return ", ".join([p for p in parts if p])
