"""NVIDIA Integrate API client for chat and vision completions."""
from dataclasses import dataclass
import json
import os
import re
import urllib.error
import urllib.request

NVIDIA_API = 'https://integrate.api.nvidia.com/v1'
THINK_RE = re.compile(r'<think>.*?</think>', re.DOTALL | re.IGNORECASE)


@dataclass(frozen=True)
class ModelSpec:
    key: str
    label: str
    model_id: str
    public_id: str
    params_info: str
    description: str
    vision: bool = False
    temperature: float = 0.6
    max_tokens: int = 2048


MODELS = {
    'super_vl': ModelSpec(
        key='super_vl',
        label='TalArc 1.0 Ultra SI',
        model_id='nvidia/nemotron-3.5-super-vl-120b-a12b',
        public_id='talarc/superintelegents-1.0',
        params_info='120 млрд параметров (MoE, 12 млрд активных)',
        description='Быстрая мультимодальная модель (120B параметров, понимает текст и фото)',
        vision=True,
        temperature=0.6,
        max_tokens=2048,
    ),
    'ultra': ModelSpec(
        key='ultra',
        label='TalArc 1.0 Pro',
        model_id='nvidia/nemotron-3-ultra-550b-a55b',
        public_id='talarc/pro-1.0',
        params_info='550 млрд параметров (MoE, 55 млрд активных)',
        description='Флагманская модель (550B параметров) для сложных задач и развёрнутых ответов',
        vision=False,
        temperature=0.6,
        max_tokens=3072,
    ),
    'lightning': ModelSpec(
        key='lightning',
        label='TalArc 1.0 Light',
        model_id='nvidia/nemotron-3.5-lightning-30b-a3b',
        public_id='talarc/light-1.0',
        params_info='30 млрд параметров (MoE, 3 млрд активных)',
        description='Сверхбыстрая лёгкая модель (30B параметров) для мгновенных ответов секретаря',
        vision=False,
        temperature=0.6,
        max_tokens=1536,
    ),
}
DEFAULT_MODEL_KEY = 'super_vl'


class NvidiaError(Exception):
    """Sanitized NVIDIA API error with a fixed machine-readable code."""

    def __init__(self, code):
        self.code = code
        super().__init__(code)


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def _api_request(path, payload=None, *, timeout=75):
    api_key = os.environ.get('NVIDIA_API_KEY', '').strip()
    if not api_key:
        raise NvidiaError('credentials')
    url = NVIDIA_API + path
    headers = {
        'Authorization': 'Bearer ' + api_key,
        'User-Agent': 'AISecretaryBot/1.0',
    }
    body = None
    if payload is not None:
        headers['Content-Type'] = 'application/json'
        body = json.dumps(payload, ensure_ascii=False).encode('utf-8')
    req = urllib.request.Request(url, data=body, headers=headers)
    opener = urllib.request.build_opener(_NoRedirect())
    try:
        with opener.open(req, timeout=timeout) as resp:
            raw = resp.read(4_000_001)
            if len(raw) > 4_000_000:
                raise NvidiaError('invalid_output')
            return json.loads(raw.decode('utf-8'))
    except urllib.error.HTTPError as exc:
        code = {
            400: 'invalid_request',
            401: 'credentials',
            402: 'account_restricted',
            403: 'access_denied',
            404: 'model_unavailable',
            422: 'invalid_request',
            429: 'rate_limit',
        }.get(exc.code, 'model_unavailable')
        exc.close()
        raise NvidiaError(code) from None
    except (urllib.error.URLError, TimeoutError, OSError):
        raise NvidiaError('network') from None
    except (ValueError, UnicodeDecodeError):
        raise NvidiaError('invalid_output') from None


def _has_images(messages):
    for msg in messages:
        content = msg.get('content')
        if isinstance(content, list):
            for part in content:
                if isinstance(part, dict) and part.get('type') == 'image_url':
                    return True
    return False


def _strip_images(messages):
    cleaned = []
    for msg in messages:
        content = msg.get('content')
        if isinstance(content, list):
            texts = [p.get('text', '') for p in content if isinstance(p, dict) and p.get('type') == 'text']
            joined = '\n'.join(t for t in texts if t).strip() or '[Изображение]'
            cleaned.append({'role': msg['role'], 'content': joined})
        else:
            cleaned.append(msg)
    return cleaned


def resolve_model(model_key):
    return MODELS.get(model_key) or MODELS[DEFAULT_MODEL_KEY]


def clean_reply(text):
    if not isinstance(text, str):
        return ''
    stripped = THINK_RE.sub('', text).replace('\u2014', '-').replace('\u2013', '-').strip()
    return stripped


def chat_completion_step(
    messages,
    model_key=DEFAULT_MODEL_KEY,
    *,
    tools=None,
    enable_thinking=False,
    timeout=75,
    requester=None,
):
    """Run one chat completion turn supporting native tool calling and optional deep thinking."""
    spec = resolve_model(model_key)
    has_img = _has_images(messages)
    used_spec = spec
    send_messages = messages
    if has_img and not spec.vision:
        # Automatically route multimodal turns to the vision-capable Nemotron model.
        vl_spec = next((m for m in MODELS.values() if m.vision), None)
        if vl_spec is not None:
            used_spec = vl_spec
        else:
            send_messages = _strip_images(messages)

    thinking_active = bool(enable_thinking and used_spec.key in ('super_vl', 'ultra'))
    max_tokens = max(used_spec.max_tokens, 4096) if thinking_active else used_spec.max_tokens

    def run_once(use_thinking):
        payload = {
            'model': used_spec.model_id,
            'messages': send_messages,
            'stream': False,
            'max_tokens': max_tokens,
            'temperature': used_spec.temperature,
            'chat_template_kwargs': {'enable_thinking': bool(use_thinking)},
        }
        if tools:
            payload['tools'] = tools
            payload['tool_choice'] = 'auto'
        fn = requester or _api_request
        data = fn('/chat/completions', payload, timeout=timeout)
        if not isinstance(data, dict) or data.get('error'):
            raise NvidiaError('model_unavailable')
        try:
            msg = data['choices'][0]['message']
        except (KeyError, IndexError, TypeError):
            raise NvidiaError('invalid_output') from None
        raw_content = msg.get('content')
        content = clean_reply(raw_content) if isinstance(raw_content, str) else ''
        raw_calls = msg.get('tool_calls')
        tool_calls = list(raw_calls) if isinstance(raw_calls, list) else []
        return {'content': content, 'tool_calls': tool_calls}

    result = run_once(thinking_active)
    if thinking_active and not result['content'] and not result['tool_calls']:
        result = run_once(False)
    if not result['content'] and not result['tool_calls']:
        raise NvidiaError('invalid_output')
    return result, used_spec


def chat_completion(messages, model_key=DEFAULT_MODEL_KEY, *, timeout=75, requester=None):
    """Send chat messages to NVIDIA API and return the assistant reply text."""
    result, used_spec = chat_completion_step(
        messages,
        model_key,
        tools=None,
        enable_thinking=False,
        timeout=timeout,
        requester=requester,
    )
    if not result['content']:
        raise NvidiaError('invalid_output')
    return result['content'], used_spec


def check_health(*, requester=None, timeout=15):
    """Check NVIDIA API connectivity and verify default model presence."""
    fn = requester or _api_request
    data = fn('/models', None, timeout=timeout)
    ids = {m.get('id') for m in data.get('data', []) if isinstance(m, dict)}
    default_id = MODELS[DEFAULT_MODEL_KEY].model_id
    return {'total_models': len(ids), 'default_available': default_id in ids}


def friendly_error(code):
    return {
        'credentials': 'Не настроен или недействителен ключ API.',
        'account_restricted': 'Доступ к API модели ограничен.',
        'access_denied': 'Сервер API отклонил запрос (нет доступа).',
        'rate_limit': 'Сервер временно ограничил частоту запросов. Попробуй через несколько секунд.',
        'model_unavailable': 'Выбранная модель временно недоступна.',
        'invalid_request': 'Некорректный запрос к модели (возможно, слишком длинная история - попробуй /reset).',
        'network': 'Не удалось связаться с сервером модели. Проверь сеть и повтори.',
        'invalid_output': 'Модель вернула пустой или некорректный ответ. Повтори запрос.',
    }.get(code, 'Не удалось получить ответ от модели ИИ.')
