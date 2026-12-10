"""Modular assistant & secretary skills with SSRF-safe HTTP, AST math, memory, and reminders."""
import ast
import datetime as dt
import html
import ipaddress
import json
import math
import operator
import os
import re
import socket
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET

MSK = dt.timezone(dt.timedelta(hours=3))

SKILL_SPECS = {
    'web_search': ('🌐 Поиск и новости', 'Живой поиск свежих новостей, событий и фактов в сети'),
    'webpage': ('🔗 Чтение ссылок', 'Чтение содержимого веб-страниц по URL из сообщений'),
    'weather_rates': ('🌤 Погода и курсы', 'Актуальная погода по городам, курсы валют и криптовалют'),
    'memory': ('🧠 Долгая память', 'Запоминание фактов о пользователе, контактах и базы знаний FAQ'),
    'reminders': ('⏰ Напоминания и задачи', 'Создание напоминаний и задач владельцу со сроками'),
    'calculator': ('🧮 Калькулятор', 'Точные математические и процентные вычисления'),
}

SECRETARY_STYLES = {
    'natural': (
        'Живой (по умолчанию)',
        'Стиль общения: живой, естественный и гибкий. Подстраивайся под манеру собеседника без сухого канцелярита.',
    ),
    'business': (
        'Деловой',
        'Стиль общения: сдержанный, чёткий и деловой, на "вы", ориентированный на факты, сроки и договорённости.',
    ),
    'casual': (
        'Свой / неформальный',
        'Стиль общения: тёплый, дружелюбный и простой, как близкий помощник, без официальных оборотов.',
    ),
}

ALLOWED_TEXT_EXTENSIONS = {
    '.txt', '.md', '.py', '.js', '.ts', '.tsx', '.jsx', '.json', '.yaml', '.yml',
    '.csv', '.log', '.html', '.css', '.sql', '.sh', '.xml', '.ini', '.toml', '.cfg', '.conf',
}

CRYPTO_COINGECKO_IDS = {
    'BTC': 'bitcoin',
    'ETH': 'ethereum',
    'TON': 'the-open-network',
    'SOL': 'solana',
    'USDT': 'tether',
    'BNB': 'binancecoin',
    'XRP': 'ripple',
    'DOGE': 'dogecoin',
}

WMO_WEATHER_RU = {
    0: 'ясно',
    1: 'преимущественно ясно',
    2: 'переменная облачность',
    3: 'пасмурно',
    45: 'туман',
    48: 'изморозь',
    51: 'лёгкая морось',
    53: 'морось',
    55: 'плотная морось',
    61: 'небольшой дождь',
    63: 'дождь',
    65: 'сильный дождь',
    66: 'ледяной дождь',
    67: 'сильный ледяной дождь',
    71: 'небольшой снег',
    73: 'снег',
    75: 'сильный снег',
    77: 'снежные зёрна',
    80: 'ливень',
    81: 'сильный ливень',
    82: 'очень сильный ливень',
    85: 'снегопад',
    86: 'сильный снегопад',
    95: 'гроза',
    96: 'гроза с градом',
    99: 'сильная гроза с градом',
}

_SAFE_BINOPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
}
_SAFE_UNARY = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}
_SAFE_FUNCS = {
    'sqrt': math.sqrt,
    'abs': abs,
    'round': round,
    'min': min,
    'max': max,
    'sin': math.sin,
    'cos': math.cos,
    'tan': math.tan,
    'log': math.log,
    'log10': math.log10,
    'pow': pow,
}
_SAFE_CONSTS = {
    'pi': math.pi,
    'e': math.e,
}

_TAG_STRIP_BLOCK_RE = re.compile(r'<(script|style|noscript|svg)[^>]*>.*?</\1>', re.DOTALL | re.IGNORECASE)
_TITLE_RE = re.compile(r'<title[^>]*>(.*?)</title>', re.DOTALL | re.IGNORECASE)
_ALL_TAGS_RE = re.compile(r'<[^>]+>')


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def _is_forbidden_ip(ip_obj):
    return (
        ip_obj.is_private
        or ip_obj.is_loopback
        or ip_obj.is_link_local
        or ip_obj.is_multicast
        or ip_obj.is_reserved
        or ip_obj.is_unspecified
    )


def _validate_public_url(url):
    parsed = urllib.parse.urlsplit((url or '').strip())
    if parsed.scheme not in ('http', 'https'):
        raise ValueError('Поддерживаются только http:// и https:// ссылки.')
    if not parsed.hostname:
        raise ValueError('Некорректный адрес ссылки.')
    if parsed.username or parsed.password:
        raise ValueError('Ссылки с логином или паролем не допускаются.')
    host = parsed.hostname.strip('[]').lower()
    if host in ('localhost', 'localhost.localdomain') or host.endswith('.local'):
        raise ValueError('Доступ к локальным адресам запрещён.')
    try:
        ip_literal = ipaddress.ip_address(host)
    except ValueError:
        ip_literal = None
    if ip_literal is not None:
        if _is_forbidden_ip(ip_literal):
            raise ValueError('Доступ к частным и локальным IP запрещён.')
        return parsed.geturl()

    port = parsed.port or (443 if parsed.scheme == 'https' else 80)
    try:
        infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except socket.gaierror as exc:
        raise ValueError('Не удалось разрешить доменное имя.') from exc
    if not infos:
        raise ValueError('Домен не вернул IP-адрес.')
    for _fam, _type, _proto, _canon, sockaddr in infos:
        ip_str = sockaddr[0].split('%', 1)[0]
        ip_obj = ipaddress.ip_address(ip_str)
        if _is_forbidden_ip(ip_obj):
            raise ValueError('Доступ к частным и локальным сетям запрещён.')
    return parsed.geturl()


def _default_http(url, *, timeout=12, max_bytes=512_000, headers=None, validate_ssrf=False):
    target = _validate_public_url(url) if validate_ssrf else url
    req_headers = {'User-Agent': 'TalArcAI/1.0 (+assistant)'}
    if headers:
        req_headers.update(headers)
    req = urllib.request.Request(target, headers=req_headers)
    opener = urllib.request.build_opener(_NoRedirect()) if validate_ssrf else urllib.request.build_opener()
    with opener.open(req, timeout=timeout) as resp:
        data = resp.read(max_bytes + 1)
        if len(data) > max_bytes:
            data = data[:max_bytes]
        return data, resp.headers.get('Content-Type', '')


def web_search(query, *, http_fn=None):
    """Search Google News RSS, Wikipedia RU, and DuckDuckGo Instant Answer."""
    q = ' '.join(str(query or '').split()).strip()
    if not q:
        return {'error': 'Пустой поисковый запрос.'}
    fetch = http_fn or _default_http
    results = {'query': q, 'news': [], 'wikipedia': [], 'instant': ''}

    # 1. Google News RSS (RU)
    try:
        gurl = f'https://news.google.com/rss/search?q={urllib.parse.quote(q)}&hl=ru&gl=RU&ceid=RU:ru'
        raw, _ = fetch(gurl, timeout=10, max_bytes=256_000)
        root = ET.fromstring(raw.decode('utf-8', errors='replace'))
        for item in root.findall('./channel/item')[:5]:
            title = (item.findtext('title') or '').strip()
            pub = (item.findtext('pubDate') or '').strip()
            link = (item.findtext('link') or '').strip()
            if title:
                results['news'].append({'title': title[:220], 'published': pub[:40], 'url': link[:300]})
    except Exception:
        pass

    # 2. Wikipedia RU search
    try:
        wurl = (
            'https://ru.wikipedia.org/w/api.php?action=query&list=search'
            f'&srsearch={urllib.parse.quote(q)}&format=json&srlimit=3'
        )
        raw, _ = fetch(wurl, timeout=10, max_bytes=128_000)
        wdata = json.loads(raw.decode('utf-8', errors='replace'))
        for item in wdata.get('query', {}).get('search', [])[:3]:
            snippet = html.unescape(_ALL_TAGS_RE.sub('', item.get('snippet', '')))
            results['wikipedia'].append({
                'title': str(item.get('title', ''))[:120],
                'snippet': ' '.join(snippet.split())[:280],
            })
    except Exception:
        pass

    # 3. DuckDuckGo Instant Answer
    try:
        durl = f'https://api.duckduckgo.com/?q={urllib.parse.quote(q)}&format=json&no_html=1&skip_disambig=1'
        raw, _ = fetch(durl, timeout=10, max_bytes=128_000)
        ddata = json.loads(raw.decode('utf-8', errors='replace'))
        abstract = str(ddata.get('AbstractText') or ddata.get('Answer') or '').strip()
        if abstract:
            results['instant'] = abstract[:500]
    except Exception:
        pass

    if not results['news'] and not results['wikipedia'] and not results['instant']:
        results['note'] = 'Свежих результатов не найдено.'
    return results


def fetch_webpage(url, *, http_fn=None):
    """Fetch and clean text content from a public web URL with SSRF protection."""
    safe_url = _validate_public_url(url)
    fetch = http_fn or _default_http
    if http_fn is None:
        raw, ctype = fetch(safe_url, timeout=12, max_bytes=500_000, validate_ssrf=True)
    else:
        raw, ctype = fetch(safe_url, timeout=12, max_bytes=500_000)
    text_raw = raw.decode('utf-8', errors='replace')
    title_m = _TITLE_RE.search(text_raw)
    title = html.unescape(' '.join(_ALL_TAGS_RE.sub('', title_m.group(1)).split()))[:200] if title_m else ''
    cleaned = _TAG_STRIP_BLOCK_RE.sub(' ', text_raw)
    cleaned = re.sub(r'</?(?:p|div|br|li|tr|h[1-6]|article|section)[^>]*>', '\n', cleaned, flags=re.IGNORECASE)
    cleaned = _ALL_TAGS_RE.sub(' ', cleaned)
    cleaned = html.unescape(cleaned)
    lines = [' '.join(line.split()) for line in cleaned.splitlines()]
    body = '\n'.join(line for line in lines if line)[:6000]
    return {'url': safe_url, 'content_type': str(ctype or '')[:80], 'title': title, 'text': body}


def get_weather(city, *, http_fn=None):
    """Fetch current weather and today's forecast for a city via Open-Meteo."""
    name = ' '.join(str(city or '').split()).strip()
    if not name:
        return {'error': 'Не указан город.'}
    fetch = http_fn or _default_http
    geo_url = f'https://geocoding-api.open-meteo.com/v1/search?name={urllib.parse.quote(name)}&count=1&language=ru'
    raw_geo, _ = fetch(geo_url, timeout=10, max_bytes=64_000)
    geo = json.loads(raw_geo.decode('utf-8', errors='replace'))
    places = geo.get('results') or []
    if not places:
        return {'error': f'Город "{name}" не найден.'}
    place = places[0]
    lat, lon = place['latitude'], place['longitude']
    fc_url = (
        f'https://api.open-meteo.com/v1/forecast?latitude={lat}&longitude={lon}'
        '&current=temperature_2m,apparent_temperature,relative_humidity_2m,weather_code,wind_speed_10m'
        '&daily=temperature_2m_max,temperature_2m_min,precipitation_probability_max&forecast_days=1&timezone=auto'
    )
    raw_fc, _ = fetch(fc_url, timeout=10, max_bytes=64_000)
    fc = json.loads(raw_fc.decode('utf-8', errors='replace'))
    cur = fc.get('current') or {}
    daily = fc.get('daily') or {}
    wcode = cur.get('weather_code')
    return {
        'city': place.get('name') or name,
        'country': place.get('country') or '',
        'temp_c': cur.get('temperature_2m'),
        'feels_like_c': cur.get('apparent_temperature'),
        'humidity_pct': cur.get('relative_humidity_2m'),
        'wind_kmh': cur.get('wind_speed_10m'),
        'condition': WMO_WEATHER_RU.get(wcode, f'код {wcode}'),
        'today_min_c': (daily.get('temperature_2m_min') or [None])[0],
        'today_max_c': (daily.get('temperature_2m_max') or [None])[0],
        'precip_prob_pct': (daily.get('precipitation_probability_max') or [None])[0],
    }


def get_rates(amount=1.0, base='USD', target='RUB', *, http_fn=None):
    """Convert fiat or crypto currencies using live exchange rates."""
    try:
        amt = float(amount if amount is not None else 1.0)
    except (TypeError, ValueError):
        amt = 1.0
    src = str(base or 'USD').strip().upper()
    dst = str(target or 'RUB').strip().upper()
    fetch = http_fn or _default_http

    if src in CRYPTO_COINGECKO_IDS:
        cg_id = CRYPTO_COINGECKO_IDS[src]
        vs = dst.lower() if dst in ('USD', 'RUB', 'EUR') else 'usd'
        url = f'https://api.coingecko.com/api/v3/simple/price?ids={cg_id}&vs_currencies={vs},usd,rub'
        raw, _ = fetch(url, timeout=10, max_bytes=64_000)
        data = json.loads(raw.decode('utf-8', errors='replace')).get(cg_id) or {}
        if vs in data:
            unit_rate = float(data[vs])
            return {'amount': amt, 'base': src, 'target': dst, 'rate': unit_rate, 'converted': round(amt * unit_rate, 4)}
        if 'usd' in data:
            usd_val = amt * float(data['usd'])
            if dst == 'USD':
                return {'amount': amt, 'base': src, 'target': 'USD', 'rate': float(data['usd']), 'converted': round(usd_val, 4)}
            fiat_res = get_rates(usd_val, 'USD', dst, http_fn=fetch)
            fiat_res.update({'amount': amt, 'base': src})
            return fiat_res
        return {'error': f'Не удалось получить курс {src}.'}

    if dst in CRYPTO_COINGECKO_IDS:
        rev = get_rates(1.0, dst, src, http_fn=fetch)
        if rev.get('rate'):
            unit_rate = 1.0 / float(rev['rate'])
            return {'amount': amt, 'base': src, 'target': dst, 'rate': unit_rate, 'converted': round(amt * unit_rate, 8)}
        return rev

    url = f'https://open.er-api.com/v6/latest/{urllib.parse.quote(src)}'
    raw, _ = fetch(url, timeout=10, max_bytes=128_000)
    data = json.loads(raw.decode('utf-8', errors='replace'))
    rates = data.get('rates') or {}
    if dst not in rates:
        return {'error': f'Валюта "{dst}" не найдена для базы "{src}".'}
    unit_rate = float(rates[dst])
    return {'amount': amt, 'base': src, 'target': dst, 'rate': unit_rate, 'converted': round(amt * unit_rate, 4)}


def _eval_ast(node):
    if isinstance(node, ast.Expression):
        return _eval_ast(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return float(node.value)
    if isinstance(node, ast.Name):
        if node.id in _SAFE_CONSTS:
            return _SAFE_CONSTS[node.id]
        raise ValueError(f'Неизвестная переменная: {node.id}')
    if isinstance(node, ast.UnaryOp) and type(node.op) in _SAFE_UNARY:
        return _SAFE_UNARY[type(node.op)](_eval_ast(node.operand))
    if isinstance(node, ast.BinOp):
        left = _eval_ast(node.left)
        right = _eval_ast(node.right)
        if isinstance(node.op, ast.Pow):
            if abs(right) > 1000:
                raise ValueError('Слишком большая степень.')
            return pow(left, right)
        if type(node.op) in _SAFE_BINOPS:
            return _SAFE_BINOPS[type(node.op)](left, right)
        raise ValueError('Неподдерживаемая операция.')
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _SAFE_FUNCS:
        if node.keywords:
            raise ValueError('Именованные аргументы не поддерживаются.')
        args = [_eval_ast(arg) for arg in node.args]
        return float(_SAFE_FUNCS[node.func.id](*args))
    raise ValueError('Выражение не поддерживается калькулятором.')


def safe_calculate(expression):
    """Evaluate a mathematical expression safely using an AST whitelist (never eval)."""
    raw = str(expression or '').strip()
    if not raw or len(raw) > 250:
        return {'error': 'Пустое или слишком длинное выражение.'}
    normalized = raw.replace('^', '**').replace(',', '.')
    try:
        tree = ast.parse(normalized, mode='eval')
        val = _eval_ast(tree)
        if math.isnan(val) or math.isinf(val):
            return {'error': 'Результат не является конечным числом.'}
        if abs(val - round(val)) < 1e-12:
            out = int(round(val))
        else:
            out = round(val, 10)
        return {'expression': raw, 'result': out}
    except Exception as exc:
        return {'error': str(exc)}


def extract_document_text(raw_bytes, filename, *, max_chars=12000):
    """Extract UTF-8 text from allowed text, code, or structured data files."""
    _, ext = os.path.splitext((filename or '').strip().lower())
    if ext not in ALLOWED_TEXT_EXTENSIONS:
        raise ValueError(f'Формат "{ext or "без расширения"}" не поддерживается. Поддерживаются текстовые файлы, код, JSON, CSV и логи.')
    if b'\x00' in raw_bytes[:4096]:
        raise ValueError('Файл выглядит как бинарный и не может быть прочитан как текст.')
    text = raw_bytes.decode('utf-8', errors='replace').strip()
    truncated = len(text) > max_chars
    return text[:max_chars], truncated


def _parse_due_timestamp(now, *, delay_minutes=None, due_iso=None):
    if delay_minutes is not None:
        try:
            mins = float(delay_minutes)
            if mins > 0:
                return now + mins * 60.0
        except (TypeError, ValueError):
            pass
    if due_iso:
        raw = str(due_iso).strip().replace(' ', 'T')
        try:
            parsed = dt.datetime.fromisoformat(raw)
            if parsed.tzinfo is None:
                parsed = parsed.replace(tzinfo=MSK)
            return parsed.timestamp()
        except ValueError:
            pass
    return now + 3600.0


def _format_msk(ts):
    return dt.datetime.fromtimestamp(ts, MSK).strftime('%d.%m.%Y %H:%M МСК')


class ToolRuntime:
    """Executes enabled skills for either direct chat or Telegram Business secretary mode."""

    def __init__(
        self,
        *,
        mode,
        storage,
        owner_id,
        uid=None,
        contact_chat_id=None,
        contact_label='',
        clock=None,
        enabled_skills=None,
        http_fn=None,
    ):
        self.mode = mode
        self.storage = storage
        self.owner_id = int(owner_id)
        self.uid = int(uid) if uid is not None else self.owner_id
        self.contact_chat_id = int(contact_chat_id) if contact_chat_id is not None else 0
        self.contact_label = contact_label or ''
        self.clock = clock or time.time
        self.enabled_skills = set(enabled_skills or ())
        self.http_fn = http_fn
        self.side_effects = {'urgency': 'normal', 'short_summary': '', 'task_created': None}

    def schemas(self):
        tools = []
        if 'web_search' in self.enabled_skills:
            tools.append({
                'type': 'function',
                'function': {
                    'name': 'web_search',
                    'description': 'Поиск свежих новостей, событий и фактов в интернете.',
                    'parameters': {
                        'type': 'object',
                        'properties': {'query': {'type': 'string', 'description': 'Поисковый запрос'}},
                        'required': ['query'],
                    },
                },
            })
        if self.mode == 'direct' and 'webpage' in self.enabled_skills:
            tools.append({
                'type': 'function',
                'function': {
                    'name': 'fetch_webpage',
                    'description': 'Прочитать содержимое публичной веб-страницы по URL.',
                    'parameters': {
                        'type': 'object',
                        'properties': {'url': {'type': 'string', 'description': 'URL начинающийся с http:// или https://'}},
                        'required': ['url'],
                    },
                },
            })
        if 'weather_rates' in self.enabled_skills:
            tools.extend([
                {
                    'type': 'function',
                    'function': {
                        'name': 'get_weather',
                        'description': 'Узнать текущую погоду и прогноз на сегодня по названию города.',
                        'parameters': {
                            'type': 'object',
                            'properties': {'city': {'type': 'string', 'description': 'Город, например Москва'}},
                            'required': ['city'],
                        },
                    },
                },
                {
                    'type': 'function',
                    'function': {
                        'name': 'get_rates',
                        'description': 'Узнать актуальный курс валют или криптовалют (USD, EUR, RUB, BTC, ETH, TON и т.д.).',
                        'parameters': {
                            'type': 'object',
                            'properties': {
                                'amount': {'type': 'number', 'description': 'Сумма (по умолчанию 1)'},
                                'base': {'type': 'string', 'description': 'Исходная валюта, например USD или BTC'},
                                'target': {'type': 'string', 'description': 'Целевая валюта, например RUB'},
                            },
                            'required': ['base', 'target'],
                        },
                    },
                },
            ])
        if 'calculator' in self.enabled_skills:
            tools.append({
                'type': 'function',
                'function': {
                    'name': 'calculate',
                    'description': 'Точное вычисление математических выражений, процентов и формул.',
                    'parameters': {
                        'type': 'object',
                        'properties': {'expression': {'type': 'string', 'description': 'Выражение, например (1500 * 1.2) / 3'}},
                        'required': ['expression'],
                    },
                },
            })

        if self.mode == 'direct':
            if 'memory' in self.enabled_skills:
                cat_desc = "'fact' (факт о пользователе) или 'faq' (факт для базы знаний секретаря)" if self.uid == self.owner_id else "'fact' (факт о пользователе)"
                tools.extend([
                    {
                        'type': 'function',
                        'function': {
                            'name': 'save_memory',
                            'description': 'Сохранить важный факт в долговременную память.',
                            'parameters': {
                                'type': 'object',
                                'properties': {
                                    'content': {'type': 'string', 'description': 'Короткая формулировка факта'},
                                    'category': {'type': 'string', 'description': cat_desc},
                                },
                                'required': ['content'],
                            },
                        },
                    },
                    {
                        'type': 'function',
                        'function': {
                            'name': 'delete_memory',
                            'description': 'Удалить факт из долговременной памяти по его ID.',
                            'parameters': {
                                'type': 'object',
                                'properties': {'memory_id': {'type': 'integer'}},
                                'required': ['memory_id'],
                            },
                        },
                    },
                ])
            if 'reminders' in self.enabled_skills:
                tools.extend([
                    {
                        'type': 'function',
                        'function': {
                            'name': 'create_reminder',
                            'description': 'Создать напоминание пользователю через N минут или к указанному времени МСК.',
                            'parameters': {
                                'type': 'object',
                                'properties': {
                                    'text': {'type': 'string', 'description': 'Текст напоминания'},
                                    'delay_minutes': {'type': 'number', 'description': 'Через сколько минут напомнить'},
                                    'due_iso': {'type': 'string', 'description': 'Время ISO (например 2026-12-10T18:00:00+03:00)'},
                                },
                                'required': ['text'],
                            },
                        },
                    },
                    {
                        'type': 'function',
                        'function': {
                            'name': 'list_reminders',
                            'description': 'Показать активные напоминания пользователя.',
                            'parameters': {'type': 'object', 'properties': {}},
                        },
                    },
                    {
                        'type': 'function',
                        'function': {
                            'name': 'cancel_reminder',
                            'description': 'Отменить напоминание по его ID.',
                            'parameters': {
                                'type': 'object',
                                'properties': {'reminder_id': {'type': 'integer'}},
                                'required': ['reminder_id'],
                            },
                        },
                    },
                ])
        elif self.mode == 'secretary':
            if 'memory' in self.enabled_skills:
                tools.append({
                    'type': 'function',
                    'function': {
                        'name': 'save_contact_note',
                        'description': 'Сохранить полезный факт о собеседнике (имя, компания, предпочтения, контекст).',
                        'parameters': {
                            'type': 'object',
                            'properties': {'content': {'type': 'string'}},
                            'required': ['content'],
                        },
                    },
                })
            if 'reminders' in self.enabled_skills:
                tools.append({
                    'type': 'function',
                    'function': {
                        'name': 'create_owner_task',
                        'description': 'Создать задачу/напоминание для владельца по просьбе собеседника (звонок, встреча, вопрос).',
                        'parameters': {
                            'type': 'object',
                            'properties': {
                                'text': {'type': 'string', 'description': 'Суть задачи с деталями'},
                                'delay_minutes': {'type': 'number', 'description': 'Через сколько минут напомнить (по умолчанию 60)'},
                                'due_iso': {'type': 'string', 'description': 'Точное время ISO МСК, если названо'},
                            },
                            'required': ['text'],
                        },
                    },
                })
            tools.append({
                'type': 'function',
                'function': {
                    'name': 'set_urgency',
                    'description': 'Пометить важность входящего обращения для владельца.',
                    'parameters': {
                        'type': 'object',
                        'properties': {
                            'level': {'type': 'string', 'enum': ['normal', 'important', 'urgent']},
                            'short_summary': {'type': 'string', 'description': 'Краткая суть обращения в 1 фразе'},
                        },
                        'required': ['level'],
                    },
                },
            })
        return tools

    def execute(self, name, raw_args):
        try:
            args = json.loads(raw_args) if isinstance(raw_args, str) and raw_args.strip() else (raw_args or {})
            if not isinstance(args, dict):
                args = {}
        except ValueError:
            args = {}

        try:
            res = self._dispatch(name, args)
        except Exception as exc:
            res = {'error': str(exc)[:200] or type(exc).__name__}
        encoded = json.dumps(res, ensure_ascii=False)
        return encoded[:6000]

    def _dispatch(self, name, args):
        now = self.clock()
        if name == 'web_search' and 'web_search' in self.enabled_skills:
            return web_search(args.get('query', ''), http_fn=self.http_fn)
        if name == 'fetch_webpage' and self.mode == 'direct' and 'webpage' in self.enabled_skills:
            return fetch_webpage(args.get('url', ''), http_fn=self.http_fn)
        if name == 'get_weather' and 'weather_rates' in self.enabled_skills:
            return get_weather(args.get('city', ''), http_fn=self.http_fn)
        if name == 'get_rates' and 'weather_rates' in self.enabled_skills:
            return get_rates(args.get('amount', 1.0), args.get('base', 'USD'), args.get('target', 'RUB'), http_fn=self.http_fn)
        if name == 'calculate' and 'calculator' in self.enabled_skills:
            return safe_calculate(args.get('expression', ''))

        if self.mode == 'direct':
            if name == 'save_memory' and 'memory' in self.enabled_skills:
                cat = str(args.get('category') or 'fact').strip().lower()
                if cat == 'faq' and self.uid == self.owner_id:
                    mid = self.storage.add_memory('faq', self.owner_id, args.get('content', ''), category='faq', now=now)
                    return {'saved': bool(mid), 'id': mid, 'scope': 'faq'}
                mid = self.storage.add_memory('user', self.uid, args.get('content', ''), category='fact', now=now)
                return {'saved': bool(mid), 'id': mid, 'scope': 'user'}
            if name == 'delete_memory' and 'memory' in self.enabled_skills:
                ok = self.storage.delete_memory(int(args.get('memory_id', 0)), subject_id=self.uid)
                return {'deleted': ok}
            if name == 'create_reminder' and 'reminders' in self.enabled_skills:
                due = _parse_due_timestamp(now, delay_minutes=args.get('delay_minutes'), due_iso=args.get('due_iso'))
                rid = self.storage.create_reminder(self.uid, args.get('text', ''), due, now=now)
                return {'created': bool(rid), 'id': rid, 'due_msk': _format_msk(due)}
            if name == 'list_reminders' and 'reminders' in self.enabled_skills:
                items = [
                    {'id': r['id'], 'text': r['text'], 'due_msk': _format_msk(r['due_at'])}
                    for r in self.storage.list_reminders(self.uid, status='pending')
                ]
                return {'reminders': items}
            if name == 'cancel_reminder' and 'reminders' in self.enabled_skills:
                ok = self.storage.update_reminder(int(args.get('reminder_id', 0)), self.uid, status='cancelled')
                return {'cancelled': ok}

        elif self.mode == 'secretary':
            if name == 'save_contact_note' and 'memory' in self.enabled_skills:
                mid = self.storage.add_memory('contact', self.contact_chat_id, args.get('content', ''), category='contact', max_items=20, now=now)
                return {'saved': bool(mid), 'id': mid}
            if name == 'create_owner_task' and 'reminders' in self.enabled_skills:
                due = _parse_due_timestamp(now, delay_minutes=args.get('delay_minutes'), due_iso=args.get('due_iso'))
                task_text = args.get('text', '')
                rid = self.storage.create_reminder(self.owner_id, task_text, due, source_label=self.contact_label, now=now)
                self.side_effects['task_created'] = {'id': rid, 'text': task_text, 'due_msk': _format_msk(due)}
                return {'created': bool(rid), 'id': rid, 'due_msk': _format_msk(due)}
            if name == 'set_urgency':
                lvl = str(args.get('level') or 'normal').lower()
                if lvl not in ('normal', 'important', 'urgent'):
                    lvl = 'normal'
                self.side_effects['urgency'] = lvl
                if args.get('short_summary'):
                    self.side_effects['short_summary'] = str(args['short_summary']).strip()[:240]
                return {'urgency': lvl}

        return {'error': f'Инструмент "{name}" недоступен.'}
