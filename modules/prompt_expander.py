PROFILE_PRESETS = {
    "Personalizado (usar barra lateral)": {
        "img_suffix": "",
        "i2i_suffix": "",
        "vid_t2v_suffix": "",
        "vid_i2v_suffix": "",
        "auto_save_drive": True,
        "use_sidebar": True,
        "default_neg": "static image, frozen frame, blurry, low quality, distorted, watermark",
    },
    "Market Radar (Fintech / SaaS)": {
        "img_suffix": "clean modern fintech aesthetic, sleek dark studio lighting, high-contrast minimal UI accents, crisp sharp focus, commercial corporate production",
        "i2i_suffix": "clean modern fintech aesthetic, crisp sharp focus, commercial corporate styling",
        "vid_t2v_suffix": "Clean modern fintech commercial look with sleek dark studio lighting and sharp focus.",
        "vid_i2v_suffix": "",
        "auto_save_drive": True,
        "use_sidebar": False,
        "default_neg": "cluttered, blurry, cartoonish, distorted text, low resolution, watermark",
    },
    "Ingeniería mecánica (Taller / Técnico)": {
        "img_suffix": "authentic automotive workshop lighting, crisp metallic textures, documentary engineering photography, realistic oil and metal details, sharp focus",
        "i2i_suffix": "authentic mechanical workshop realism, crisp metallic textures, sharp engineering detail",
        "vid_t2v_suffix": "Authentic documentary automotive workshop footage with realistic metallic surfaces and natural lighting.",
        "vid_i2v_suffix": "",
        "auto_save_drive": True,
        "use_sidebar": False,
        "default_neg": "cgi look, plastic texture, blurry, warped gears, extra parts, watermark",
    },
    "Libre (solo mi descripción)": {
        "img_suffix": "",
        "i2i_suffix": "",
        "vid_t2v_suffix": "",
        "vid_i2v_suffix": "",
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

VIDEO_CAMERA_SENTENCES = {
    "Static locked-off shot": "The camera remains completely locked off and stationary on a tripod while the subject performs the action naturally.",
    "Smooth cinematic tracking shot": "The camera smoothly tracks the subject's motion in a continuous cinematic shot.",
    "Slow dolly zoom in": "The camera performs a slow, steady dolly move toward the subject.",
    "Handheld dynamic camera": "Shot on a realistic handheld camera with subtle natural movement following the action.",
    "Orbit 360 around subject": "The camera slowly orbits around the subject in a smooth continuous arc.",
    "Drone aerial sweep": "A sweeping aerial drone shot glides smoothly across the scene.",
}


def _ensure_period(text: str) -> str:
    clean = (text or "").strip().rstrip(" ,")
    if not clean:
        return ""
    return clean if clean.endswith((".", "!", "?")) else f"{clean}."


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
    """Construye prompts con etiquetas para FLUX (Imagen) y prosa limpia para Video (LTXAV / Wan2.2)."""
    clean_idea = (idea or "").strip().rstrip(" ,.")
    if not clean_idea:
        return ""

    preset = PROFILE_PRESETS.get(profile, PROFILE_PRESETS["Personalizado (usar barra lateral)"])

    # --- MODO VIDEO: prosa natural para no bloquear la física ni la obediencia del sujeto ---
    if media_type == "Video":
        sentences = [_ensure_period(clean_idea)]

        if profile != "Libre (solo mi descripción)":
            if not preset["use_sidebar"]:
                extra = preset["vid_i2v_suffix"] if is_i2v else preset["vid_t2v_suffix"]
                if extra:
                    sentences.append(_ensure_period(extra))
            elif not is_i2v and style != "Estilo libre (solo mi descripción)":
                # Solo en T2V personalizado añadimos un contexto breve de ambiente
                style_hint = STYLE_MAP.get(style, "")
                light_hint = LIGHTING_MAP.get(lighting, "")
                env = ", ".join(p for p in (style_hint, light_hint) if p)
                if env:
                    sentences.append(_ensure_period(f"Visual look: {env}"))

        if camera_motion and camera_motion != NO_CAMERA_MOTION:
            cam_sentence = VIDEO_CAMERA_SENTENCES.get(
                camera_motion,
                f"Camera motion: {camera_motion}.",
            )
            sentences.append(cam_sentence)

        return " ".join(s for s in sentences if s)

    # --- MODO IMAGEN (FLUX T2I / Img2Img) ---
    if profile == "Libre (solo mi descripción)":
        return clean_idea

    if not preset["use_sidebar"]:
        parts = [clean_idea]
        suffix = preset["i2i_suffix"] if is_i2v else preset["img_suffix"]
        if suffix:
            parts.append(suffix)
        if not is_i2v:
            parts.append("high detail, sharp focus")
        return ", ".join(p for p in parts if p)

    if style == "Estilo libre (solo mi descripción)":
        return clean_idea

    parts = [clean_idea]
    # En Img2Img respetamos encuadre, lente y luz base salvo que el usuario lo pida en su prompt
    if not is_i2v:
        if shot in SHOT_MAP:
            parts.append(SHOT_MAP[shot])
        if lens in LENS_MAP:
            parts.append(LENS_MAP[lens])
        if lighting in LIGHTING_MAP:
            parts.append(LIGHTING_MAP[lighting])

    if style in STYLE_MAP and STYLE_MAP[style]:
        parts.append(STYLE_MAP[style])

    if not is_i2v:
        parts.append("high detail, sharp focus")

    return ", ".join(p for p in parts if p)
