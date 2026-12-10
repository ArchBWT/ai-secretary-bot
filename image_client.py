"""Watermark-free text-to-image and Nano-Banana-style image-to-image client."""
import base64
import io
import json
import os
import random
import re
import time
import urllib.error
import urllib.parse
import urllib.request

from PIL import Image

import nvidia_client as nv

POLLINATIONS_AUTH_URL = 'https://gen.pollinations.ai/image/'
AI_HORDE_API = 'https://aihorde.net/api/v2'
AI_HORDE_HEADERS = {
    'Client-Agent': 'TalArcAI:1.0:bot',
    'User-Agent': 'TalArcAI/1.0',
}
AI_HORDE_MODELS = [
    'Deliberate',
    'AlbedoBase XL (SDXL)',
    'AlbedoBase XL 3.1',
    'Juggernaut XL',
    'EpicRealism',
    'DreamShaper',
    'Realistic Vision',
    "ICBINP - I Can't Believe It's Not Photography",
]

IMAGE_COMMAND_HINT_RE = re.compile(
    r'(?:'
    r'\b(?:нарисуй|сгенерируй|перерисуй|изобрази)\b'
    r'|(?:\b(?:сделай|создай|сгенерируй|нарисуй|перерисуй|преврати|измени|отредактируй|выдай|покажи)\b'
    r'.{0,45}\b(?:фото|фотограф\w*|картинк\w*|изображен\w*|арт\w*|иллюстрац\w*|портрет\w*|аватар\w*|обложк\w*|похож\w*|стил\w*|на\s+основе)\b)'
    r'|(?:\b(?:draw|generate|create|make|render|restyle|transform)\b'
    r'.{0,35}\b(?:image|photo|picture|art|portrait|illustration|style)\b)'
    r')',
    re.IGNORECASE | re.DOTALL,
)

PHOTO_EDIT_HINT_RE = re.compile(
    r'(?:'
    r'\b(?:сделай|создай|сгенерируй|нарисуй|перерисуй|преврати|измени|поменяй|замени|добавь|убери|пририсуй|оформи|стилизуй|переодень|перенеси|помести)\b'
    r'|\b(?:в\s+стил\w*|в\s+образе|на\s+основе|на\s+фоне|зимой|летом|ночью|под\s+дожд|киберпанк|аниме|пиксар|мульт|реалист|3d|gta|гта)\b'
    r'|\b(?:make|edit|change|replace|add|remove|restyle|transform|turn\s+into|in\s+the\s+style|draw|generate)\b'
    r')',
    re.IGNORECASE,
)

PHOTO_QA_ONLY_RE = re.compile(
    r'^\s*(?:что|кто|где|когда|почему|зачем|сколько|какой|какая|какие|опиши|расскажи|прочитай|переведи|реши|посчитай|проверь|найди|объясни|what|who|where|describe|read|translate|explain|solve)\b',
    re.IGNORECASE,
)

ANALYZE_AND_PLAN_SYSTEM = (
    'You prepare prompts for an AI image generator and image-to-image editor. '
    'Decide whether the user wants to generate/edit an image (action="generate_image") or just wants a text answer (action="chat").\n'
    'Rules:\n'
    '1. If the user asks a factual question about an image (what is this, read/translate text, solve a problem, describe), set action="chat".\n'
    '2. If the user asks to generate a picture OR sends a photo with an editing/restyling/transformation instruction '
    '(e.g. change background/outfit/weather/lighting, restyle as anime/cyberpunk/3D, add/replace elements, recreate based on the photo), '
    'set action="generate_image".\n'
    '3. When an input photo is attached, carefully analyze its visible subject, pose, framing, objects, and composition, '
    'and write a concise, vivid English `image_prompt` (max 380 chars, single line, no quotes) describing the desired final image '
    '(preserving the key subject/composition from the photo while applying the user\'s requested edits).\n'
    '4. Also set `strength` (float 0.45..0.78) for image-to-image: 0.50 for minor tweaks/lighting/background tweaks, '
    '0.62 for outfits/weather/moderate restyle, 0.72 for heavy style transfer (anime/cartoon/painting).\n'
    '5. Output STRICT JSON only, no markdown fences:\n'
    '{"action":"generate_image","analysis_ru":"краткий разбор исходного фото на русском (или пусто без фото)","image_prompt":"detailed English prompt","caption_ru":"короткая подпись к результату на русском","strength":0.62}'
)


class ImageError(Exception):
    """Sanitized image generation error with fixed error code."""

    def __init__(self, code, retry_after=0):
        self.code = code
        self.retry_after = int(retry_after or 0)
        super().__init__(code)


def looks_like_image_request(text, *, has_photo=False):
    text = (text or '').strip()
    if not text:
        return False
    if has_photo:
        if IMAGE_COMMAND_HINT_RE.search(text) or PHOTO_EDIT_HINT_RE.search(text):
            return True
        if not PHOTO_QA_ONLY_RE.search(text) and '?' not in text and len(text) <= 200:
            return True
        return False
    return bool(IMAGE_COMMAND_HINT_RE.search(text))


def _parse_json_object(raw):
    cleaned = re.sub(r'^```(?:json)?\s*|\s*```$', '', (raw or '').strip(), flags=re.IGNORECASE)
    match = re.search(r'\{.*\}', cleaned, re.DOTALL)
    if not match:
        raise ValueError('no json')
    data = json.loads(match.group(0))
    if not isinstance(data, dict):
        raise ValueError('not object')
    return data


def _clean_prompt(prompt):
    compact = re.sub(r'\s+', ' ', (prompt or '')).strip().strip('"\'')
    return compact[:380]


def _clamp_strength(val, default=0.62):
    try:
        num = float(val)
    except (TypeError, ValueError):
        return default
    return max(0.45, min(0.78, num))


def plan_image_generation(
    user_text,
    *,
    image_b64=None,
    image_mime='image/jpeg',
    history=None,
    force=False,
    llm_fn=None,
):
    """Analyze user text (and optional photo) via TalArc Vision to decide & build an img2img/t2i plan."""
    prompt_text = (user_text or '').strip() or 'Сделай новое фото на основе загруженного изображения в улучшенном художественном стиле.'
    instruction = ANALYZE_AND_PLAN_SYSTEM
    if force:
        instruction += '\nThe user explicitly triggered image generation mode, so action MUST be "generate_image".'

    if image_b64:
        user_content = [
            {'type': 'text', 'text': prompt_text},
            {'type': 'image_url', 'image_url': {'url': f'data:{image_mime};base64,{image_b64}'}},
        ]
    else:
        user_content = prompt_text

    messages = [{'role': 'system', 'content': instruction}]
    if history:
        messages.extend(history[-6:])
    messages.append({'role': 'user', 'content': user_content})

    fn = llm_fn or nv.chat_completion
    try:
        raw_reply, _ = fn(messages, 'super_vl')
        parsed = _parse_json_object(raw_reply)
    except (nv.NvidiaError, ValueError, TypeError):
        if not force:
            return {'action': 'chat'}
        return {
            'action': 'generate_image',
            'analysis_ru': '',
            'image_prompt': _clean_prompt(prompt_text),
            'caption_ru': prompt_text[:120],
            'strength': 0.62,
        }

    if not force and parsed.get('action') != 'generate_image':
        return {'action': 'chat'}

    img_prompt = _clean_prompt(parsed.get('image_prompt') or prompt_text) or _clean_prompt(prompt_text)
    return {
        'action': 'generate_image',
        'analysis_ru': str(parsed.get('analysis_ru') or '').strip()[:300],
        'image_prompt': img_prompt,
        'caption_ru': str(parsed.get('caption_ru') or prompt_text).strip()[:200],
        'strength': _clamp_strength(parsed.get('strength')),
    }


def _detect_image_mime(data, content_type=''):
    ct = (content_type or '').split(';', 1)[0].strip().lower()
    if ct in ('image/jpeg', 'image/png', 'image/webp'):
        return ct
    if data.startswith(b'\x89PNG\r\n\x1a\n'):
        return 'image/png'
    if data[:4] == b'RIFF' and data[8:12] == b'WEBP':
        return 'image/webp'
    if data.startswith(b'\xff\xd8\xff'):
        return 'image/jpeg'
    return ''


def prepare_source_image(source_bytes, *, max_dim=640):
    """Resize an uploaded photo to multiples of 64 and encode as WebP base64 for img2img."""
    with Image.open(io.BytesIO(source_bytes)) as im:
        im = im.convert('RGB')
        w, h = im.size
        scale = min(max_dim / max(w, h), 1.0)
        nw = max(256, int(round(w * scale / 64) * 64))
        nh = max(256, int(round(h * scale / 64) * 64))
        if (nw, nh) != (w, h):
            im = im.resize((nw, nh), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        im.save(buf, format='WEBP', quality=90)
        return base64.b64encode(buf.getvalue()).decode('ascii'), nw, nh


def ensure_telegram_photo_format(data, mime):
    """Convert WebP responses to JPEG so Telegram sendPhoto displays them reliably everywhere."""
    if mime in ('image/jpeg', 'image/png'):
        return data, mime
    if mime == 'image/webp':
        try:
            with Image.open(io.BytesIO(data)) as im:
                rgb = im.convert('RGB')
                buf = io.BytesIO()
                rgb.save(buf, format='JPEG', quality=92)
                return buf.getvalue(), 'image/jpeg'
        except Exception:
            pass
    return data, mime


def _http_call(url, *, payload=None, headers=None, timeout=30, max_bytes=8_000_000):
    req_headers = dict(headers or {})
    body = None
    if payload is not None:
        req_headers['Content-Type'] = 'application/json'
        body = json.dumps(payload, ensure_ascii=False).encode('utf-8')
    req = urllib.request.Request(url, data=body, headers=req_headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read(max_bytes + 1)
            if len(raw) > max_bytes:
                raise ImageError('invalid_output')
            return raw, resp.headers.get('Content-Type', '')
    except urllib.error.HTTPError as exc:
        code = exc.code
        exc.close()
        if code == 429:
            raise ImageError('rate_limit', retry_after=15) from None
        if code in (401, 403):
            raise ImageError('credentials') from None
        raise ImageError('unavailable') from None
    except (urllib.error.URLError, TimeoutError, OSError):
        raise ImageError('network') from None


def _generate_via_gemini(prompt, api_key, *, source_bytes=None, source_mime='image/jpeg', timeout=45, http_fn=None):
    model = os.environ.get('GEMINI_IMAGE_MODEL', '').strip() or 'gemini-2.5-flash-image'
    url = f'https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}'
    parts = [{'text': prompt}]
    if source_bytes:
        parts.append({'inlineData': {'mimeType': source_mime, 'data': base64.b64encode(source_bytes).decode('ascii')}})
    payload = {
        'contents': [{'parts': parts}],
        'generationConfig': {'responseModalities': ['TEXT', 'IMAGE']},
    }
    fn = http_fn or _http_call
    raw, _ = fn(url, payload=payload, headers={'User-Agent': 'TalArcAI/1.0'}, timeout=timeout)
    try:
        data = json.loads(raw.decode('utf-8'))
        resp_parts = data['candidates'][0]['content']['parts']
        for part in resp_parts:
            inline = part.get('inlineData')
            if isinstance(inline, dict) and inline.get('data'):
                img_bytes = base64.b64decode(inline['data'])
                mime = _detect_image_mime(img_bytes, inline.get('mimeType', ''))
                if mime and len(img_bytes) >= 64:
                    return ensure_telegram_photo_format(img_bytes, mime)
    except (ValueError, KeyError, IndexError, TypeError, UnicodeDecodeError):
        pass
    raise ImageError('invalid_output')


def _generate_via_pollinations_key(prompt, api_key, *, width=1024, height=1024, seed=None, timeout=45, http_fn=None):
    seed_val = random.randint(1, 999_999_999) if seed is None else int(seed)
    encoded = urllib.parse.quote(prompt, safe='')
    url = f'{POLLINATIONS_AUTH_URL}{encoded}?model=flux&width={int(width)}&height={int(height)}&seed={seed_val}'
    headers = {'Authorization': 'Bearer ' + api_key, 'User-Agent': 'TalArcAI/1.0'}
    fn = http_fn or _http_call
    data, ctype = fn(url, headers=headers, timeout=timeout)
    mime = _detect_image_mime(data, ctype)
    if not mime or len(data) < 64:
        raise ImageError('invalid_output')
    return ensure_telegram_photo_format(data, mime)


def _submit_and_poll_ai_horde(
    payload,
    *,
    timeout=90,
    poll_interval=3.0,
    http_fn=None,
    sleeper=None,
    progress_cb=None,
):
    fn = http_fn or _http_call
    wait_fn = sleeper or time.sleep
    horde_key = os.environ.get('AI_HORDE_API_KEY', '').strip() or '0000000000'
    headers = dict(AI_HORDE_HEADERS)
    headers['apikey'] = horde_key

    raw_job, _ = fn(f'{AI_HORDE_API}/generate/async', payload=payload, headers=headers, timeout=20)
    try:
        job = json.loads(raw_job.decode('utf-8'))
        job_id = job['id']
    except (ValueError, KeyError, TypeError, UnicodeDecodeError):
        raise ImageError('invalid_output') from None

    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if progress_cb:
            progress_cb()
        wait_fn(poll_interval)
        raw_chk, _ = fn(f'{AI_HORDE_API}/generate/check/{job_id}', headers=AI_HORDE_HEADERS, timeout=15)
        try:
            chk = json.loads(raw_chk.decode('utf-8'))
        except (ValueError, UnicodeDecodeError):
            continue
        if chk.get('faulted'):
            raise ImageError('unavailable')
        if chk.get('done'):
            break
    else:
        raise ImageError('unavailable')

    raw_status, _ = fn(f'{AI_HORDE_API}/generate/status/{job_id}', headers=AI_HORDE_HEADERS, timeout=20)
    try:
        status = json.loads(raw_status.decode('utf-8'))
        gen = status['generations'][0]
    except (ValueError, KeyError, IndexError, TypeError, UnicodeDecodeError):
        raise ImageError('invalid_output') from None

    if gen.get('censored'):
        return None, 'censored'

    img_ref = gen.get('img')
    if isinstance(img_ref, str) and img_ref.startswith(('http://', 'https://')):
        data, ctype = fn(img_ref, headers={'User-Agent': 'TalArcAI/1.0'}, timeout=25)
        mime = _detect_image_mime(data, ctype)
    elif isinstance(img_ref, str) and img_ref:
        try:
            data = base64.b64decode(img_ref)
        except Exception:
            raise ImageError('invalid_output') from None
        mime = _detect_image_mime(data)
    else:
        raise ImageError('invalid_output')

    if not mime or len(data) < 64:
        raise ImageError('invalid_output')
    return ensure_telegram_photo_format(data, mime)


def _generate_via_ai_horde(
    prompt,
    *,
    source_bytes=None,
    strength=0.62,
    width=640,
    height=640,
    timeout=90,
    poll_interval=3.0,
    http_fn=None,
    sleeper=None,
    progress_cb=None,
):
    req_w, req_h = int(width), int(height)
    source_b64 = None
    if source_bytes:
        try:
            source_b64, req_w, req_h = prepare_source_image(source_bytes, max_dim=max(width, height))
        except Exception:
            source_b64 = None

    base_params = {
        'width': req_w,
        'height': req_h,
        'steps': 24 if source_b64 else 22,
        'n': 1,
        'sampler_name': 'k_euler_a',
        'cfg_scale': 7.5 if source_b64 else 7.0,
    }
    full_prompt = f'{prompt}, high quality, detailed ### blurry, distorted, watermark, text, signature, low quality, nsfw, nude'

    if source_b64:
        params = dict(base_params, denoising_strength=_clamp_strength(strength))
        payload = {
            'prompt': full_prompt,
            'source_image': source_b64,
            'source_processing': 'img2img',
            'params': params,
            'models': AI_HORDE_MODELS,
            'nsfw': False,
            'censor_nsfw': True,
            'r2': True,
        }
        data, mime = _submit_and_poll_ai_horde(
            payload,
            timeout=timeout,
            poll_interval=poll_interval,
            http_fn=http_fn,
            sleeper=sleeper,
            progress_cb=progress_cb,
        )
        if data is not None:
            return data, mime

    # Text-to-image (or fallback if an img2img worker falsely triggered censor_nsfw)
    payload = {
        'prompt': full_prompt,
        'params': base_params,
        'models': AI_HORDE_MODELS,
        'nsfw': False,
        'censor_nsfw': True,
        'r2': True,
    }
    data, mime = _submit_and_poll_ai_horde(
        payload,
        timeout=timeout,
        poll_interval=poll_interval,
        http_fn=http_fn,
        sleeper=sleeper,
        progress_cb=progress_cb,
    )
    if data is None:
        raise ImageError('unavailable')
    return data, mime


def generate_image(
    prompt,
    *,
    source_bytes=None,
    source_mime='image/jpeg',
    strength=0.62,
    width=640,
    height=640,
    seed=None,
    timeout=90,
    poll_interval=3.0,
    http_fn=None,
    sleeper=None,
    progress_cb=None,
):
    """Generate a clean, watermark-free image (with optional img2img conditioning on source_bytes)."""
    cleaned = _clean_prompt(prompt)
    if not cleaned:
        raise ImageError('invalid_prompt')

    gemini_key = os.environ.get('GEMINI_IMAGE_KEY', '').strip()
    if gemini_key:
        return _generate_via_gemini(
            cleaned,
            gemini_key,
            source_bytes=source_bytes,
            source_mime=source_mime,
            timeout=min(60, timeout),
            http_fn=http_fn,
        )

    pollinations_key = os.environ.get('POLLINATIONS_API_KEY', '').strip()
    if pollinations_key and not source_bytes:
        return _generate_via_pollinations_key(
            cleaned,
            pollinations_key,
            width=1024,
            height=1024,
            seed=seed,
            timeout=min(45, timeout),
            http_fn=http_fn,
        )

    return _generate_via_ai_horde(
        cleaned,
        source_bytes=source_bytes,
        strength=strength,
        width=width,
        height=height,
        timeout=timeout,
        poll_interval=poll_interval,
        http_fn=http_fn,
        sleeper=sleeper,
        progress_cb=progress_cb,
    )


def friendly_error(exc):
    if exc.code == 'rate_limit':
        secs = exc.retry_after or 20
        return f'Генератор изображений сейчас занят - повторите запрос через ~{secs} сек.'
    return {
        'invalid_prompt': 'Опишите текстом, какое изображение нужно создать.',
        'credentials': 'Не удалось авторизоваться в сервисе генерации изображений.',
        'network': 'Не удалось связаться с сервисом генерации изображений. Попробуйте ещё раз.',
        'unavailable': 'Очередь генерации изображений сейчас перегружена. Попробуйте ещё раз через минуту.',
        'invalid_output': 'Сервис вернул некорректный файл изображения. Попробуйте изменить запрос.',
    }.get(exc.code, 'Не удалось сгенерировать изображение.')
