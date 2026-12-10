"""Lightweight Telegram Bot API client and safe LLM-Markdown-to-HTML formatter."""
import html
import json
import os
import re
import secrets
import urllib.error
import urllib.request

TELEGRAM_API = 'https://api.telegram.org'
FENCE_RE = re.compile(r'```(?:[a-zA-Z0-9_+-]*)\n?(.*?)```', re.DOTALL)
INLINE_CODE_RE = re.compile(r'`([^`\n]+)`')
BOLD_RE = re.compile(r'\*\*(.+?)\*\*', re.DOTALL)
STRIKE_RE = re.compile(r'~~(.+?)~~', re.DOTALL)
HEADING_RE = re.compile(r'^(#{1,6})\s+(.+)$', re.MULTILINE)
LINK_RE = re.compile(r'\[([^\]\n]+)\]\((https?://[^\s)]+)\)')


class TelegramError(Exception):
    """Sanitized Telegram API error that never exposes the bot token."""

    def __init__(self, code, status=0, description=''):
        self.code = code
        self.status = status
        self.description = description
        super().__init__(code)


def _guess_image_mime(file_path, data):
    low = (file_path or '').lower()
    if low.endswith('.png') or data.startswith(b'\x89PNG\r\n\x1a\n'):
        return 'image/png'
    if low.endswith('.webp') or (data[:4] == b'RIFF' and data[8:12] == b'WEBP'):
        return 'image/webp'
    return 'image/jpeg'


def build_multipart(fields, attachment, *, field='photo'):
    """Build a multipart/form-data payload for Telegram Bot API file uploads."""
    data_bytes, mime, filename = attachment
    boundary = '----TalArcBoundary' + secrets.token_hex(12)
    parts = []
    for key, value in (fields or {}).items():
        if value is None:
            continue
        encoded_val = json.dumps(value, ensure_ascii=False) if isinstance(value, (dict, list)) else str(value)
        parts.append(
            f'--{boundary}\r\n'
            f'Content-Disposition: form-data; name="{key}"\r\n\r\n'
            f'{encoded_val}\r\n'.encode('utf-8')
        )
    safe_name = re.sub(r'[^A-Za-z0-9._-]', '_', filename or 'image.jpg')
    parts.append(
        f'--{boundary}\r\n'
        f'Content-Disposition: form-data; name="{field}"; filename="{safe_name}"\r\n'
        f'Content-Type: {mime or "image/jpeg"}\r\n\r\n'.encode('utf-8')
    )
    parts.append(data_bytes)
    parts.append(f'\r\n--{boundary}--\r\n'.encode('utf-8'))
    return b''.join(parts), f'multipart/form-data; boundary={boundary}'


def split_text(text, limit=3500):
    """Split text cleanly at paragraph, line, or space boundaries."""
    text = (text or '').strip()
    if not text:
        return ['']
    if len(text) <= limit:
        return [text]
    chunks = []
    remaining = text
    while len(remaining) > limit:
        window = remaining[:limit]
        cut = max(window.rfind('\n\n'), window.rfind('\n'), window.rfind(' '))
        if cut < limit // 3:
            cut = limit
        part = remaining[:cut].rstrip()
        if part:
            chunks.append(part)
        remaining = remaining[cut:].lstrip()
    if remaining:
        chunks.append(remaining)
    return chunks


def markdown_to_telegram_html(text):
    """Convert common LLM Markdown into safe Telegram HTML without raw HTML injection."""
    text = (text or '').replace('\x00', '')
    placeholders = []

    def stash(html_fragment):
        token = f'\x00TGPH{len(placeholders)}\x00'
        placeholders.append(html_fragment)
        return token

    def replace_fence(match):
        code = match.group(1).strip('\n')
        return stash('<pre><code>' + html.escape(code, quote=False) + '</code></pre>')

    def replace_inline_code(match):
        return stash('<code>' + html.escape(match.group(1), quote=False) + '</code>')

    def replace_link(match):
        label = html.escape(match.group(1), quote=False)
        url = html.escape(match.group(2), quote=True)
        return stash(f'<a href="{url}">{label}</a>')

    work = FENCE_RE.sub(replace_fence, text)
    work = INLINE_CODE_RE.sub(replace_inline_code, work)
    work = LINK_RE.sub(replace_link, work)
    work = html.escape(work, quote=False)
    work = HEADING_RE.sub(lambda m: f'<b>{m.group(2)}</b>', work)
    work = BOLD_RE.sub(lambda m: f'<b>{m.group(1)}</b>', work)
    work = STRIKE_RE.sub(lambda m: f'<s>{m.group(1)}</s>', work)
    for idx, fragment in enumerate(placeholders):
        work = work.replace(f'\x00TGPH{idx}\x00', fragment)
    return work


class TelegramClient:
    """Thread-safe HTTP client for Telegram Bot API."""

    def __init__(self, token=None):
        self._token = token

    @property
    def token(self):
        value = (self._token if self._token is not None else os.environ.get('TELEGRAM_BOT_TOKEN', '')).strip()
        if not value:
            raise TelegramError('missing_token')
        return value

    def call(self, method, payload=None, *, photo=None, timeout=35):
        url = f'{TELEGRAM_API}/bot{self.token}/{method}'
        headers = {'User-Agent': 'AISecretaryBot/1.0'}
        body = None
        if photo is not None:
            body, content_type = build_multipart(payload, photo, field='photo')
            headers['Content-Type'] = content_type
        elif payload is not None:
            headers['Content-Type'] = 'application/json'
            body = json.dumps(payload, ensure_ascii=False).encode('utf-8')
        req = urllib.request.Request(url, data=body, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw = resp.read(4_000_001)
                if len(raw) > 4_000_000:
                    raise TelegramError('response_too_large')
                data = json.loads(raw.decode('utf-8'))
        except urllib.error.HTTPError as exc:
            status = exc.code
            desc = ''
            try:
                err_raw = exc.read(2048)
                err_data = json.loads(err_raw.decode('utf-8'))
                if isinstance(err_data, dict):
                    desc = str(err_data.get('description') or '')[:200]
            except Exception:
                pass
            exc.close()
            raise TelegramError(f'HTTP {status}', status=status, description=desc) from None
        except (urllib.error.URLError, TimeoutError, OSError):
            raise TelegramError('network') from None
        except (ValueError, UnicodeDecodeError):
            raise TelegramError('invalid_json') from None
        if not isinstance(data, dict) or not data.get('ok'):
            raise TelegramError('rejected')
        return data['result']

    def download_file(self, file_id, *, max_bytes=3_000_000, timeout=30):
        info = self.call('getFile', {'file_id': file_id}, timeout=timeout)
        file_path = info.get('file_path')
        if not file_path:
            raise TelegramError('missing_file_path')
        url = f'{TELEGRAM_API}/file/bot{self.token}/{file_path}'
        req = urllib.request.Request(url, headers={'User-Agent': 'AISecretaryBot/1.0'})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = resp.read(max_bytes + 1)
        except urllib.error.HTTPError as exc:
            status = exc.code
            desc = ''
            try:
                err_raw = exc.read(2048)
                err_data = json.loads(err_raw.decode('utf-8'))
                if isinstance(err_data, dict):
                    desc = str(err_data.get('description') or '')[:200]
            except Exception:
                pass
            exc.close()
            raise TelegramError(f'HTTP {status}', status=status, description=desc) from None
        except (urllib.error.URLError, TimeoutError, OSError):
            raise TelegramError('network') from None
        if len(data) > max_bytes:
            raise TelegramError('file_too_large')
        return data, _guess_image_mime(file_path, data)

    def send_text_many(
        self,
        chat_id,
        text,
        *,
        reply_markup=None,
        business_connection_id=None,
        reply_to_message_id=None,
        format_markdown=True,
        raw_html=False,
        disable_preview=True,
    ):
        chunks = split_text(text)
        results = []
        for idx, chunk in enumerate(chunks):
            is_last = idx == len(chunks) - 1
            payload = {
                'chat_id': chat_id,
                'link_preview_options': {'is_disabled': disable_preview},
            }
            if business_connection_id:
                payload['business_connection_id'] = business_connection_id
            if reply_to_message_id and idx == 0:
                payload['reply_parameters'] = {'message_id': reply_to_message_id, 'allow_sending_without_reply': True}
            if reply_markup is not None and is_last:
                payload['reply_markup'] = reply_markup

            if raw_html:
                payload['text'] = chunk
                payload['parse_mode'] = 'HTML'
            elif format_markdown:
                payload['text'] = markdown_to_telegram_html(chunk)
                payload['parse_mode'] = 'HTML'
            else:
                payload['text'] = chunk

            try:
                results.append(self.call('sendMessage', payload))
            except TelegramError as exc:
                if exc.status == 400 and payload.get('parse_mode') == 'HTML':
                    fallback = dict(payload)
                    fallback['text'] = chunk
                    fallback.pop('parse_mode', None)
                    results.append(self.call('sendMessage', fallback))
                else:
                    raise
        return results

    def send_text(
        self,
        chat_id,
        text,
        *,
        reply_markup=None,
        business_connection_id=None,
        reply_to_message_id=None,
        format_markdown=True,
        raw_html=False,
        disable_preview=True,
    ):
        results = self.send_text_many(
            chat_id,
            text,
            reply_markup=reply_markup,
            business_connection_id=business_connection_id,
            reply_to_message_id=reply_to_message_id,
            format_markdown=format_markdown,
            raw_html=raw_html,
            disable_preview=disable_preview,
        )
        return results[-1] if results else None

    def send_photo(
        self,
        chat_id,
        image_bytes,
        *,
        mime='image/jpeg',
        filename=None,
        caption=None,
        reply_markup=None,
        business_connection_id=None,
        format_markdown=True,
        raw_html=False,
    ):
        ext = {'image/png': 'png', 'image/webp': 'webp'}.get(mime, 'jpg')
        fname = filename or f'image.{ext}'
        payload = {'chat_id': chat_id}
        if business_connection_id:
            payload['business_connection_id'] = business_connection_id
        if reply_markup is not None:
            payload['reply_markup'] = reply_markup

        raw_caption = (caption or '').strip()
        if raw_caption:
            if len(raw_caption) > 950:
                raw_caption = raw_caption[:949].rstrip() + '…'
            if raw_html:
                payload['caption'] = raw_caption
                payload['parse_mode'] = 'HTML'
            elif format_markdown:
                payload['caption'] = markdown_to_telegram_html(raw_caption)
                payload['parse_mode'] = 'HTML'
            else:
                payload['caption'] = raw_caption

        attachment = (image_bytes, mime, fname)
        try:
            return self.call('sendPhoto', payload, photo=attachment, timeout=60)
        except TelegramError as exc:
            if exc.status == 400 and payload.get('parse_mode') == 'HTML':
                fallback = dict(payload)
                fallback['caption'] = raw_caption
                fallback.pop('parse_mode', None)
                return self.call('sendPhoto', fallback, photo=attachment, timeout=60)
            raise

    def edit_text(
        self,
        chat_id,
        message_id,
        text,
        *,
        reply_markup=None,
        raw_html=False,
        format_markdown=True,
        disable_preview=True,
    ):
        chunks = split_text(text)
        if len(chunks) > 1:
            raise TelegramError('too_long_to_edit', status=400, description='multi-chunk text')
        chunk = chunks[0]
        payload = {
            'chat_id': chat_id,
            'message_id': int(message_id),
            'link_preview_options': {'is_disabled': disable_preview},
        }
        if reply_markup is not None:
            payload['reply_markup'] = reply_markup
        if raw_html:
            payload['text'] = chunk
            payload['parse_mode'] = 'HTML'
        elif format_markdown:
            payload['text'] = markdown_to_telegram_html(chunk)
            payload['parse_mode'] = 'HTML'
        else:
            payload['text'] = chunk

        try:
            return self.call('editMessageText', payload)
        except TelegramError as exc:
            desc = (exc.description or '').lower()
            if exc.status == 400 and 'message is not modified' in desc:
                return {'message_id': int(message_id), 'not_modified': True}
            if exc.status == 400 and payload.get('parse_mode') == 'HTML' and 'parse' in desc:
                fallback = dict(payload)
                fallback['text'] = chunk
                fallback.pop('parse_mode', None)
                return self.call('editMessageText', fallback)
            raise

    def delete_message(self, chat_id, message_id):
        try:
            self.call('deleteMessage', {'chat_id': chat_id, 'message_id': int(message_id)})
            return True
        except TelegramError:
            return False

    def delete_messages(self, chat_id, message_ids):
        unique = []
        seen = set()
        for mid in message_ids or []:
            if mid is None:
                continue
            imid = int(mid)
            if imid not in seen:
                seen.add(imid)
                unique.append(imid)
        if not unique:
            return
        for i in range(0, len(unique), 100):
            batch = unique[i:i + 100]
            if len(batch) == 1:
                self.delete_message(chat_id, batch[0])
                continue
            try:
                self.call('deleteMessages', {'chat_id': chat_id, 'message_ids': batch})
            except TelegramError:
                for mid in batch:
                    self.delete_message(chat_id, mid)
