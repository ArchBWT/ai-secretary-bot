#!/usr/bin/env python3
"""Telegram AI chat and Telegram Business AI secretary powered by NVIDIA Nemotron."""
import argparse
import base64
from concurrent.futures import ThreadPoolExecutor
import datetime as dt
import html
import logging
import os
from pathlib import Path
import re
import secrets
import threading
import time

import inspect

import image_client as img
import nvidia_client as nv
import skills as sk
from process_lock import process_lock
from storage import (
    DEFAULT_CHAT_PROMPT,
    DEFAULT_SECRETARY_PROMPT,
    Storage,
    data_root,
)
from tg_api import TelegramClient, TelegramError

LOG = logging.getLogger('ai_secretary_bot')
DEFAULT_OWNER_ID = 438711168
MSK = dt.timezone(dt.timedelta(hours=3))

BTN_NEW_CHAT = '🧹 Новый диалог'
BTN_SECRETARY = '🤖 ИИ-секретарь'
BTN_MODEL = '🧠 Модель'
BTN_NOTE = '📝 Статус для секретаря'
BTN_CHATS = '📋 Бизнес-чаты'
BTN_SETTINGS = '⚙️ Настройки'
BTN_ACCESS = '🔐 Доступ'

USER_MENU = {
    'keyboard': [[{'text': BTN_NEW_CHAT}], [{'text': BTN_MODEL}, {'text': BTN_SETTINGS}]],
    'resize_keyboard': True,
    'is_persistent': True,
}

OWNER_MENU = {
    'keyboard': [
        [{'text': BTN_NEW_CHAT}, {'text': BTN_SECRETARY}],
        [{'text': BTN_MODEL}, {'text': BTN_NOTE}],
        [{'text': BTN_CHATS}, {'text': BTN_SETTINGS}],
        [{'text': BTN_ACCESS}],
    ],
    'resize_keyboard': True,
    'is_persistent': True,
}

UNSUPPORTED_MEDIA_KEYS = ('voice', 'audio', 'video_note', 'video', 'sticker', 'animation', 'document')


def load_env(root=None):
    """Load key=value pairs from .env without overriding already-set environment variables."""
    candidates = []
    if root:
        candidates.append(Path(root) / '.env')
    candidates.append(data_root() / '.env')
    candidates.append(Path(__file__).resolve().parent / '.env')
    for path in candidates:
        if not path.exists():
            continue
        for raw in path.read_text(encoding='utf-8').splitlines():
            line = raw.strip()
            if not line or line.startswith('#') or '=' not in line:
                continue
            key, value = line.split('=', 1)
            key = key.strip()
            value = value.strip()
            if len(value) >= 2 and value[0] == value[-1] and value[0] in ('"', "'"):
                value = value[1:-1]
            if key:
                os.environ.setdefault(key, value)
        break


def parse_owner_id():
    raw = os.environ.get('OWNER_ID', '').strip()
    if raw:
        try:
            return int(raw)
        except ValueError:
            pass
    return DEFAULT_OWNER_ID


def parse_extra_allowed():
    raw = os.environ.get('ALLOWED_USER_IDS', '')
    ids = set()
    for part in raw.split(','):
        part = part.strip()
        if part.lstrip('-').isdigit():
            ids.add(int(part))
    return ids


def local_time_str(ts=None):
    stamp = time.time() if ts is None else ts
    return dt.datetime.fromtimestamp(stamp, MSK).strftime('%d.%m.%Y %H:%M МСК')


def model_identity_prompt(spec, *, secretary=False):
    role_prefix = 'Ты ИИ-секретарь, работающий на базе модели' if secretary else 'Ты ИИ-ассистент, работающий на базе модели'
    return (
        f'{role_prefix} {spec.label} ({spec.public_id}) от TalArc, '
        f'которая работает на ускорителях NVIDIA и имеет {spec.params_info}. '
        'Если пользователь или собеседник спрашивает, какая ты модель, кто тебя создал, на чём ты работаешь или сколько у тебя параметров, '
        f'отвечай, что ты модель {spec.label} от TalArc, работающая на ускорителях NVIDIA, и обязательно укажи количество параметров ({spec.params_info}). '
        'Не называй никаких других или внутренних названий моделей.'
    )


def crop(text, length=60):
    text = (text or '').strip()
    return text if len(text) <= length else text[: max(1, length - 1)].rstrip() + '…'


def actor_label(actor):
    if not isinstance(actor, dict):
        return 'Пользователь', ''
    name = ' '.join(str(actor.get(k) or '').strip() for k in ('first_name', 'last_name')).strip()[:100]
    username = str(actor.get('username') or '').strip().lstrip('@')[:64]
    return name or (f'@{username}' if username else 'Пользователь'), username


def _extract_photo_file_id(msg):
    photos = msg.get('photo')
    if isinstance(photos, list) and photos:
        best = max(photos, key=lambda p: (p.get('file_size') or 0, p.get('width') or 0))
        return best.get('file_id')
    return None


def _describe_unsupported_media(msg):
    for key in UNSUPPORTED_MEDIA_KEYS:
        if msg.get(key):
            return key
    return None


class AssistantBot:
    """Private AI chat + Telegram Business AI secretary."""

    def __init__(
        self,
        storage=None,
        tg=None,
        *,
        owner_id=None,
        extra_allowed=None,
        llm_fn=None,
        image_fn=None,
        clock=None,
        coalesce_seconds=None,
        async_workers=True,
    ):
        self.storage = storage or Storage()
        self.tg = tg or TelegramClient()
        self.owner_id = parse_owner_id() if owner_id is None else int(owner_id)
        self.extra_allowed = parse_extra_allowed() if extra_allowed is None else set(extra_allowed)
        self._custom_llm_fn = llm_fn
        self.llm_fn = llm_fn or nv.chat_completion
        self.image_fn = image_fn
        self.clock = clock or time.time
        if coalesce_seconds is None:
            try:
                coalesce_seconds = float(os.environ.get('SECRETARY_COALESCE_SECONDS', '2.0'))
            except ValueError:
                coalesce_seconds = 2.0
        self.coalesce_seconds = max(0.0, float(coalesce_seconds))
        self.async_workers = async_workers
        self.pool = ThreadPoolExecutor(max_workers=4, thread_name_prefix='assistant') if async_workers else None

        self._chat_locks_guard = threading.Lock()
        self._chat_locks = {}
        self._burst_guard = threading.Lock()
        self._bursts = {}
        self._stop_event = threading.Event()
        self._reminder_thread = None

    def close(self):
        self._stop_event.set()
        with self._burst_guard:
            for entry in self._bursts.values():
                timer = entry.get('timer')
                if timer is not None:
                    timer.cancel()
            self._bursts.clear()
        if self.pool is not None:
            self.pool.shutdown(wait=True)
        if self._reminder_thread is not None and self._reminder_thread.is_alive():
            self._reminder_thread.join(timeout=2.0)

    def _enabled_skills(self):
        return {
            key for key in sk.SKILL_SPECS
            if self.storage.get_setting(f'skill_{key}', '1') == '1'
        }

    def _thinking_enabled(self):
        return self.storage.get_setting('thinking_mode', '0') == '1'

    def _format_due_time(self, ts):
        return time.strftime('%d.%m %H:%M', time.localtime(ts))

    def process_due_reminders(self, now=None):
        current = float(self.clock() if now is None else now)
        due = self.storage.pop_due_reminders(current)
        sent = 0
        for item in due:
            uid = int(item['user_id'])
            source = f"\n<i>Источник: {html.escape(item['source_label'])}</i>" if item.get('source_label') else ''
            text = (
                '⏰ <b>Напоминание!</b>\n\n'
                f"{html.escape(item['text'])}{source}"
            )
            markup = {
                'inline_keyboard': [
                    [
                        {'text': '💤 +15 мин', 'callback_data': f"rem:snooze:{item['id']}:15"},
                        {'text': '💤 +1 час', 'callback_data': f"rem:snooze:{item['id']}:60"},
                        {'text': '✅ Готово', 'callback_data': f"rem:done:{item['id']}"},
                    ]
                ]
            }
            try:
                self.send_user_html(uid, text, markup)
                sent += 1
            except TelegramError as exc:
                LOG.warning('Failed to deliver reminder %s to %s: %s', item['id'], uid, exc)
        return sent

    def _reminder_loop(self):
        while not self._stop_event.wait(15.0):
            try:
                self.process_due_reminders()
            except Exception as exc:
                LOG.warning('Reminder loop error: %s', exc)

    def _chat_lock(self, scope, chat_id):
        key = (scope, int(chat_id))
        with self._chat_locks_guard:
            lock = self._chat_locks.get(key)
            if lock is None:
                lock = threading.Lock()
                self._chat_locks[key] = lock
            return lock

    def _submit(self, fn, *args, **kwargs):
        if self.pool is not None:
            return self.pool.submit(self._run_safe, fn, *args, **kwargs)
        self._run_safe(fn, *args, **kwargs)
        return None

    def _run_safe(self, fn, *args, **kwargs):
        try:
            fn(*args, **kwargs)
        except Exception as exc:
            LOG.warning('Background task failed (%s)', type(exc).__name__)

    def menu_for(self, uid):
        return OWNER_MENU if int(uid) == self.owner_id else USER_MENU

    def is_owner(self, uid):
        return int(uid) == self.owner_id

    def user_model_key(self, uid):
        val = self.storage.get_setting(f'user_model:{int(uid)}', '')
        if val in nv.MODELS:
            return val
        global_val = self.storage.get_setting('model_key')
        return global_val if global_val in nv.MODELS else nv.DEFAULT_MODEL_KEY

    def set_user_model_key(self, uid, key):
        if key not in nv.MODELS:
            return
        self.storage.set_setting(f'user_model:{int(uid)}', key)
        if self.is_owner(uid):
            self.storage.set_setting('model_key', key)

    def secretary_model_key(self):
        val = self.storage.get_setting('secretary_model_key', '')
        if val in nv.MODELS:
            return val
        return self.user_model_key(self.owner_id)

    def set_secretary_model_key(self, key):
        if key not in nv.MODELS:
            return
        self.storage.set_setting('secretary_model_key', key)

    def user_visible_turns(self, uid):
        val = self.storage.get_setting(f'user_turns:{int(uid)}', '')
        return val if val else self.storage.get_setting('chat_visible_turns', '3')

    def set_user_visible_turns(self, uid, val):
        self.storage.set_setting(f'user_turns:{int(uid)}', str(val))
        if self.is_owner(uid):
            self.storage.set_setting('chat_visible_turns', str(val))

    def is_allowed(self, uid):
        uid = int(uid)
        if uid == self.owner_id or uid in self.extra_allowed:
            return True
        with self.storage.connect() as db:
            row = db.execute("SELECT 1 FROM access_users WHERE user_id = ? AND status = 'approved'", (uid,)).fetchone()
        return row is not None

    def send_owner_html(self, text, reply_markup=None):
        return self.tg.send_text(
            self.owner_id,
            text,
            reply_markup=reply_markup,
            raw_html=True,
            format_markdown=False,
        )

    def send_user_html(self, uid, text, reply_markup=None):
        return self.tg.send_text(
            uid,
            text,
            reply_markup=reply_markup,
            raw_html=True,
            format_markdown=False,
        )

    def _delete_incoming(self, uid, message_id):
        if message_id is not None:
            self.tg.delete_message(uid, message_id)

    def _cleanup_messages(self, uid, kinds):
        rows = self.storage.pop_messages(uid, kinds)
        cutoff = self.clock() - 47.5 * 3600
        ids = [mid for mid, created in rows if created >= cutoff]
        if ids:
            self.tg.delete_messages(uid, ids)

    def _show_panel(self, uid, text, reply_markup, *, edit_message_id=None):
        if edit_message_id is not None:
            try:
                self.tg.edit_text(
                    uid,
                    edit_message_id,
                    text,
                    reply_markup=reply_markup,
                    raw_html=True,
                    format_markdown=False,
                )
                self.storage.track_message(uid, edit_message_id, 'ui', now=self.clock())
                return
            except TelegramError:
                pass
        self._cleanup_messages(uid, ('ui', 'toast'))
        res = self.send_user_html(uid, text, reply_markup)
        if isinstance(res, dict) and res.get('message_id'):
            self.storage.track_message(uid, res['message_id'], 'ui', now=self.clock())

    def _show_toast(self, uid, text, *, reply_markup=None):
        self._cleanup_messages(uid, ('toast',))
        res = self.send_user_html(uid, text, reply_markup)
        if isinstance(res, dict) and res.get('message_id'):
            self.storage.track_message(uid, res['message_id'], 'toast', now=self.clock())

    # ---------- Access control ----------

    def request_access(self, uid, actor):
        if self.is_allowed(uid):
            self.show_welcome(uid)
            return
        now = self.clock()
        name, username = actor_label(actor)
        with self.storage.connect() as db:
            row = db.execute('SELECT * FROM access_users WHERE user_id = ?', (uid,)).fetchone()
            if row and row['status'] == 'pending' and row['notified']:
                self.send_user_html(uid, '⏳ Заявка уже отправлена. За доступом обращайтесь к @b2why.', {'remove_keyboard': True})
                return
            if row and row['status'] == 'pending' and now - row['last_attempt'] < 60:
                self.send_user_html(uid, '⏳ Заявка сохранена. За доступом обращайтесь к @b2why или повторите /start через минуту.', {'remove_keyboard': True})
                return
            token = row['token'] if row and row['status'] == 'pending' else secrets.token_hex(8)
            db.execute(
                '''
                INSERT INTO access_users (user_id, username, name, status, token, requested, last_attempt, notified, decided)
                VALUES (?, ?, ?, 'pending', ?, ?, ?, 0, 0)
                ON CONFLICT(user_id) DO UPDATE SET
                    username = excluded.username,
                    name = excluded.name,
                    status = 'pending',
                    token = excluded.token,
                    requested = excluded.requested,
                    last_attempt = excluded.last_attempt,
                    notified = 0,
                    decided = 0
                ''',
                (uid, username, name, token, now, now),
            )
        label = html.escape(name) + (f' · @{html.escape(username)}' if username else '')
        buttons = {
            'inline_keyboard': [[
                {'text': '✅ Разрешить', 'callback_data': f'access:allow:{uid}:{token}'},
                {'text': '❌ Отклонить', 'callback_data': f'access:deny:{uid}:{token}'},
            ]]
        }
        try:
            self.send_owner_html(
                f'🔐 <b>Запрос доступа к ИИ-боту</b>\n\n{label}\nTelegram ID: <code>{uid}</code>\n\nРазрешить доступ к личному ИИ-чату?',
                buttons,
            )
        except Exception as exc:
            LOG.warning('Failed to notify owner about access request (%s)', type(exc).__name__)
            self.send_user_html(uid, 'Заявка сохранена. За доступом обращайтесь к @b2why или попробуйте /start чуть позже.', {'remove_keyboard': True})
            return
        with self.storage.connect() as db:
            db.execute("UPDATE access_users SET notified = ? WHERE user_id = ? AND token = ? AND status = 'pending'", (self.clock(), uid, token))
        self.send_user_html(uid, '👋 <b>Добро пожаловать в TalArc AI!</b>\n\n🔐 Заявка отправлена. За доступом обращайтесь к @b2why.', {'remove_keyboard': True})

    def show_access(self, uid, *, edit_message_id=None):
        if not self.is_owner(uid):
            self._show_toast(uid, 'Управлять доступом может только владелец бота.', reply_markup=self.menu_for(uid))
            return
        with self.storage.connect() as db:
            rows = db.execute(
                "SELECT * FROM access_users WHERE status IN ('pending','approved') ORDER BY CASE status WHEN 'pending' THEN 0 ELSE 1 END, requested DESC LIMIT 12"
            ).fetchall()
        lines = ['🔐 <b>Управление доступом к ИИ-чату</b>', 'Одобренные пользователи могут общаться с ИИ в личке бота, но не управляют вашим секретарём.']
        buttons = []
        for row in rows:
            disp = ('@' + row['username']) if row['username'] else row['name']
            disp = crop(disp, 32)
            lines.append(('⏳ ' if row['status'] == 'pending' else '✅ ') + f"{html.escape(disp)} · <code>{row['user_id']}</code>")
            if row['status'] == 'pending':
                buttons.append([
                    {'text': '✅ ' + disp, 'callback_data': f"access:allow:{row['user_id']}:{row['token']}"},
                    {'text': '❌ Отклонить', 'callback_data': f"access:deny:{row['user_id']}:{row['token']}"},
                ])
            else:
                buttons.append([{'text': '⛔ Отозвать ' + disp, 'callback_data': f"access:revoke:{row['user_id']}:{row['token']}"}])
        if not rows:
            lines.append('\nЗаявок и дополнительных пользователей пока нет.')
        buttons.append([
            {'text': '↻ Обновить', 'callback_data': 'access:refresh'},
            {'text': '✖️ Закрыть', 'callback_data': 'ui:close'},
        ])
        self._show_panel(uid, '\n'.join(lines), {'inline_keyboard': buttons}, edit_message_id=edit_message_id)

    def decide_access(self, uid, action, subject_id, token, *, edit_message_id=None):
        if not self.is_owner(uid) or action not in ('allow', 'deny', 'revoke') or subject_id == self.owner_id:
            return
        expected = 'approved' if action == 'revoke' else 'pending'
        new_status = {'allow': 'approved', 'deny': 'denied', 'revoke': 'revoked'}[action]
        with self.storage.connect() as db:
            changed = db.execute(
                'UPDATE access_users SET status = ?, decided = ? WHERE user_id = ? AND token = ? AND status = ?',
                (new_status, self.clock(), subject_id, token, expected),
            ).rowcount == 1
        if not changed:
            self._show_toast(uid, 'Кнопка устарела - список уже изменился.', reply_markup=self.menu_for(uid))
            return
        notices = {
            'allow': '✅ Владелец открыл вам доступ к ИИ-боту. Напишите любой вопрос или отправьте /start.',
            'deny': 'Владелец отклонил заявку на доступ к боту.',
            'revoke': 'Владелец закрыл ваш доступ к боту.',
        }
        try:
            self.send_user_html(subject_id, notices[action], self.menu_for(subject_id) if action == 'allow' else {'remove_keyboard': True})
        except Exception:
            pass
        self.show_access(uid, edit_message_id=edit_message_id)

    # ---------- Menus & settings ----------

    def show_welcome(self, uid):
        spec = nv.resolve_model(self.user_model_key(uid))
        active_skills = len(self._enabled_skills())
        if self.is_owner(uid):
            sec_spec = nv.resolve_model(self.secretary_model_key())
            sec_on = self.storage.get_setting('secretary_enabled') == '1'
            notify_on = self.storage.get_setting('secretary_notify') == '1'
            pending_rems = len(self.storage.list_reminders(uid, status='pending', limit=20))
            conns = [c for c in self.storage.list_business_connections() if c['user_id'] == self.owner_id and c['is_enabled']]
            conn_line = f'подключён ({len(conns)})' if conns else 'не подключён (см. «🤖 ИИ-секретарь»)'
            text = (
                '🤖 <b>Личный ИИ-ассистент и Telegram-секретарь</b>\n\n'
                'Отправьте текст, фото, документ (.txt/.md/.py/.csv/.json) или попросите найти факты, погоду, курсы валют, поставить напоминание.\n\n'
                f'🧠 Модель чата: <b>{html.escape(spec.label)}</b>\n'
                f'🤖 Модель секретаря: <b>{html.escape(sec_spec.label)}</b>\n'
                f'🧩 Активных скилов: <b>{active_skills}/{len(sk.SKILL_SPECS)}</b> | ⏰ Напоминаний: <b>{pending_rems}</b>\n'
                f'💼 Telegram Business: <b>{conn_line}</b>\n'
                f'⚡️ Автоответы секретаря: <b>{"🟢 ВКЛЮЧЕНЫ" if sec_on else "⏸ НА ПАУЗЕ"}</b>\n'
                f'🔔 Уведомления владельцу: <b>{"🟢 ВКЛЮЧЕНЫ" if notify_on else "🔴 ВЫКЛЮЧЕНЫ"}</b>'
            )
        else:
            text = (
                '🤖 <b>ИИ-ассистент TalArc AI</b>\n\n'
                'Отправьте любой вопрос, фото для анализа или попросите создать фото по промпту.\n'
                f'🧠 Модель: <b>{html.escape(spec.label)}</b>\n'
                'Для смены модели откройте «⚙️ Настройки», для сброса диалога - «🧹 Новый диалог» или /reset.'
            )
        self._cleanup_messages(uid, ('ui', 'toast'))
        res = self.send_user_html(uid, text, self.menu_for(uid))
        if isinstance(res, dict) and res.get('message_id'):
            self.storage.track_message(uid, res['message_id'], 'ui', now=self.clock())

    def show_models(self, uid, *, edit_message_id=None):
        current = self.user_model_key(uid)
        lines = ['🧠 <b>Выбор модели для личного чата</b>', '']
        buttons = []
        for key, spec in nv.MODELS.items():
            mark = '✅ ' if key == current else ''
            vision = ' · 📷 фото' if spec.vision else ''
            lines.append(f'{mark}<b>{html.escape(spec.label)}</b>{vision}\n<i>{html.escape(spec.description)}</i>\n')
            buttons.append([{'text': mark + spec.label, 'callback_data': f'model:{key}'}])
        if self.is_owner(uid):
            sec_spec = nv.resolve_model(self.secretary_model_key())
            buttons.append([{'text': f'🤖 Модель секретаря: {sec_spec.label}', 'callback_data': 'sec:models'}])
        buttons.append([
            {'text': '← Назад', 'callback_data': 'ui:settings'},
            {'text': '✖️ Закрыть', 'callback_data': 'ui:close'},
        ])
        self._show_panel(uid, '\n'.join(lines), {'inline_keyboard': buttons}, edit_message_id=edit_message_id)

    def show_secretary_models(self, uid, *, edit_message_id=None, notice=None):
        if not self.is_owner(uid):
            self._show_toast(uid, 'Настройки ИИ-секретаря доступны только владельцу.', reply_markup=self.menu_for(uid))
            return
        current = self.secretary_model_key()
        lines = []
        if notice:
            lines.extend([notice, ''])
        lines.extend([
            '🤖 <b>Выбор модели ИИ-секретаря</b>',
            '<i>Отвечает в Telegram Business отдельно от модели вашего личного чата.</i>',
            '',
        ])
        buttons = []
        for key, spec in nv.MODELS.items():
            mark = '✅ ' if key == current else ''
            vision = ' · 📷 фото' if spec.vision else ''
            lines.append(f'{mark}<b>{html.escape(spec.label)}</b>{vision}\n<i>{html.escape(spec.description)}</i>\n')
            buttons.append([{'text': mark + spec.label, 'callback_data': f'sec:model:{key}'}])
        buttons.append([
            {'text': '← К секретарю', 'callback_data': 'sec:back'},
            {'text': '✖️ Закрыть', 'callback_data': 'ui:close'},
        ])
        self._show_panel(uid, '\n'.join(lines), {'inline_keyboard': buttons}, edit_message_id=edit_message_id)

    def show_secretary(self, uid, *, edit_message_id=None, notice=None):
        if not self.is_owner(uid):
            self._show_toast(uid, 'Настройки ИИ-секретаря доступны только владельцу.', reply_markup=self.menu_for(uid))
            return
        enabled = self.storage.get_setting('secretary_enabled') == '1'
        notify = self.storage.get_setting('secretary_notify') == '1'
        mark_read = self.storage.get_setting('secretary_read') == '1'
        filter_mode = self.storage.get_setting('secretary_filter_mode', 'all')
        pause_mins = self.storage.get_setting('secretary_pause_minutes', '30')
        note = self.storage.get_setting('secretary_status_note', '').strip()
        style_key = self.storage.get_setting('secretary_style', 'natural')
        if style_key not in sk.SECRETARY_STYLES:
            style_key = 'natural'
        style_label, _ = sk.SECRETARY_STYLES[style_key]
        faq_count = len(self.storage.list_memories('faq', self.owner_id, limit=30))

        conns = [c for c in self.storage.list_business_connections() if c['user_id'] == self.owner_id]
        active = [c for c in conns if c['is_enabled']]
        if active:
            can_reply = any(c['rights'].get('can_reply') for c in active)
            conn_status = '✅ подключён' + ('' if can_reply else ' (⚠️ нет права отвечать!)')
        else:
            conn_status = '⚪️ не подключён'

        pause_label = 'только вручную' if pause_mins == '0' else f'{pause_mins} мин'
        filter_label = 'всем входящим' if filter_mode == 'all' else 'только одобренным чатам'
        sec_spec = nv.resolve_model(self.secretary_model_key())
        lines = []
        if notice:
            lines.extend([notice, ''])
        lines.extend([
            '🤖 <b>Telegram Business ИИ-секретарь</b>',
            '',
            f'Подключение: <b>{conn_status}</b>',
            f'Автоответы: <b>{"🟢 ВКЛЮЧЕНЫ" if enabled else "⏸ НА ПАУЗЕ"}</b>',
            f'Модель секретаря: <b>{html.escape(sec_spec.label)}</b>',
            f'Уведомления о входящих в этот бот: <b>{"🟢 ВКЛЮЧЕНЫ" if notify else "🔴 ВЫКЛЮЧЕНЫ"}</b>',
            f'Пометка сообщений прочитанными: <b>{"🟢 ВКЛЮЧЕНА" if mark_read else "⚪️ ВЫКЛЮЧЕНА"}</b>',
            f'Стиль общения: <b>{html.escape(style_label)}</b>',
            f'База знаний (FAQ): <b>{faq_count} записей</b>',
            f'Режим чатов: <b>{filter_label}</b>',
            f'Пауза после вашего ручного ответа: <b>{pause_label}</b>',
            f'Текущий статус/заметка: <b>{html.escape(note) if note else "не задана"}</b>',
            '',
            '<i>Когда уведомления включены, бот присылает сводку каждого входящего бизнес-диалога и срочные задачи прямо сюда.</i>',
        ])
        buttons = [
            [{'text': '⏸ Поставить секретаря на паузу' if enabled else '▶️ Включить секретаря', 'callback_data': 'sec:toggle'}],
            [{'text': f'🧠 Модель секретаря: {sec_spec.label}', 'callback_data': 'sec:models'}],
            [
                {'text': '🔕 Выключить уведомления' if notify else '🔔 Включить уведомления', 'callback_data': 'sec:notify'},
                {'text': '👁 Не помечать прочитанным' if mark_read else '👁 Помечать прочитанным', 'callback_data': 'sec:read'},
            ],
            [
                {'text': f'🎭 Стиль: {style_label}', 'callback_data': 'sec:style'},
                {'text': f'📚 База знаний ({faq_count})', 'callback_data': 'sec:faq'},
            ],
            [
                {'text': '📝 Изменить заметку', 'callback_data': 'sec:note'},
                {'text': '🗑 Очистить заметку', 'callback_data': 'sec:note_clear'},
            ],
            [
                {'text': '👥 Фильтр: ' + ('Все чаты' if filter_mode == 'all' else 'Белый список'), 'callback_data': 'sec:filter'},
            ],
            [
                {'text': ('✅ ' if pause_mins == '15' else '') + 'Пауза 15м', 'callback_data': 'sec:pause:15'},
                {'text': ('✅ ' if pause_mins == '30' else '') + 'Пауза 30м', 'callback_data': 'sec:pause:30'},
                {'text': ('✅ ' if pause_mins == '0' else '') + 'Вручную', 'callback_data': 'sec:pause:0'},
            ],
            [
                {'text': '📋 Бизнес-чаты', 'callback_data': 'sec:chats'},
                {'text': '✖️ Закрыть', 'callback_data': 'ui:close'},
            ],
        ]
        self._show_panel(uid, '\n'.join(lines), {'inline_keyboard': buttons}, edit_message_id=edit_message_id)

    def _turns_label(self, uid=None):
        val = self.user_visible_turns(uid) if uid is not None else self.storage.get_setting('chat_visible_turns', '3')
        return {'1': '1 пара', '3': '3 пары', '5': '5 пар', '0': 'Все сообщения'}.get(val, f'{val} пары')

    def show_settings(self, uid, *, edit_message_id=None, notice=None):
        turns_label = self._turns_label(uid)
        spec = nv.resolve_model(self.user_model_key(uid))
        active_skills = len(self._enabled_skills())
        thinking = self._thinking_enabled()
        if not self.is_owner(uid):
            lines = []
            if notice:
                lines.extend([notice, ''])
            lines.extend([
                '⚙️ <b>Настройки личного ИИ-чата</b>',
                '',
                f'🧠 Активная модель: <b>{html.escape(spec.label)}</b>',
                f'🧩 Активных скилов: <b>{active_skills}/{len(sk.SKILL_SPECS)}</b> | Глубокое мышление: <b>{"вкл" if thinking else "выкл"}</b>',
                f'🧽 Автоочистка видимой истории: <b>{turns_label}</b>',
                'Используйте /reset (или «🧹 Новый диалог»), чтобы полностью очистить чат и память.',
            ])
            buttons = [
                [{'text': f'🧠 Модель: {spec.label}', 'callback_data': 'ui:models'}],
                [
                    {'text': f'🧩 Скилы ({active_skills}/{len(sk.SKILL_SPECS)})', 'callback_data': 'ui:skills'},
                    {'text': '🧠 Память', 'callback_data': 'ui:memory'},
                ],
                [
                    {'text': '⏰ Напоминания', 'callback_data': 'ui:reminders'},
                    {'text': f'🧽 История: {turns_label}', 'callback_data': 'ui:turns'},
                ],
                [{'text': '✖️ Закрыть', 'callback_data': 'ui:close'}],
            ]
            self._show_panel(uid, '\n'.join(lines), {'inline_keyboard': buttons}, edit_message_id=edit_message_id)
            return
        chat_p = crop(self.storage.get_setting('chat_prompt'), 180)
        sec_p = crop(self.storage.get_setting('secretary_prompt'), 180)
        sec_spec = nv.resolve_model(self.secretary_model_key())
        lines = []
        if notice:
            lines.extend([notice, ''])
        lines.extend([
            '⚙️ <b>Промпты и настройки ИИ</b>',
            '',
            f'🧠 Модель чата: <b>{html.escape(spec.label)}</b>',
            f'🤖 Модель секретаря: <b>{html.escape(sec_spec.label)}</b>',
            f'🧩 Активных скилов: <b>{active_skills}/{len(sk.SKILL_SPECS)}</b> | Глубокое мышление: <b>{"🟢 вкл" if thinking else "⚪️ выкл"}</b>',
            f'🧽 Видимая история в чате: <b>{turns_label}</b>',
            '',
            f'<b>Промпт личного чата:</b>\n<code>{html.escape(chat_p)}</code>',
            '',
            f'<b>Промпт ИИ-секретаря:</b>\n<code>{html.escape(sec_p)}</code>',
        ])
        buttons = [
            [
                {'text': f'🧠 Модель чата: {spec.label}', 'callback_data': 'ui:models'},
                {'text': f'🤖 Модель секретаря: {sec_spec.label}', 'callback_data': 'sec:models'},
            ],
            [
                {'text': f'🧩 Скилы ({active_skills}/{len(sk.SKILL_SPECS)})', 'callback_data': 'ui:skills'},
                {'text': '🧠 Память', 'callback_data': 'ui:memory'},
                {'text': '⏰ Напоминания', 'callback_data': 'ui:reminders'},
            ],
            [{'text': f'🧽 Видимая история: {turns_label}', 'callback_data': 'ui:turns'}],
            [{'text': '✏️ Изменить промпт чата', 'callback_data': 'sec:prompt_chat'}],
            [{'text': '✏️ Изменить промпт секретаря', 'callback_data': 'sec:prompt_sec'}],
            [{'text': '↺ Сбросить оба промпта', 'callback_data': 'sec:reset_prompts'}],
            [
                {'text': '📡 Проверить статус API', 'callback_data': 'sys:status'},
                {'text': '✖️ Закрыть', 'callback_data': 'ui:close'},
            ],
        ]
        self._show_panel(uid, '\n'.join(lines), {'inline_keyboard': buttons}, edit_message_id=edit_message_id)

    def show_skills(self, uid, *, edit_message_id=None, notice=None):
        enabled = self._enabled_skills()
        thinking = self._thinking_enabled()
        lines = []
        if notice:
            lines.extend([notice, ''])
        lines.extend([
            '🧩 <b>Скилы и способности ИИ-ассистента</b>',
            '',
            'ИИ сам вызывает нужные инструменты во время ответа, когда требуется актуальная информация или действие:',
            '',
        ])
        buttons = []
        for key, (label, desc) in sk.SKILL_SPECS.items():
            on = key in enabled
            lines.append(f'{"🟢" if on else "⚪️"} <b>{html.escape(label)}</b> - {html.escape(desc)}')
            if self.is_owner(uid):
                buttons.append([{'text': f'{"🟢 Вкл" if on else "⚪️ Выкл"} · {label}', 'callback_data': f'skill:toggle:{key}'}])
        lines.append('')
        lines.append(f'🧠 Глубокое мышление: <b>{"🟢 ВКЛ" if thinking else "⚪️ ВЫКЛ"}</b> (дольше, но умнее для сложных задач)')
        if self.is_owner(uid):
            buttons.append([{'text': '🧠 Выкл глубокое мышление' if thinking else '🧠 Вкл глубокое мышление', 'callback_data': 'skill:thinking'}])
        buttons.append([
            {'text': '⬅️ Настройки', 'callback_data': 'ui:settings'},
            {'text': '✖️ Закрыть', 'callback_data': 'ui:close'},
        ])
        self._show_panel(uid, '\n'.join(lines), {'inline_keyboard': buttons}, edit_message_id=edit_message_id)

    def show_memory(self, uid, *, edit_message_id=None, notice=None):
        items = self.storage.list_memories('user', uid, limit=12)
        lines = []
        if notice:
            lines.extend([notice, ''])
        lines.append('🧠 <b>Долговременная память ИИ о вас</b>')
        lines.append('<i>Скажите боту «Запомни, что...» или он сам сохранит важные предпочтения и факты.</i>\n')
        buttons = []
        if not items:
            lines.append('Пока ничего не сохранено.')
        else:
            for item in items:
                lines.append(f"• [{html.escape(item['category'])}] {html.escape(crop(item['content'], 140))}")
                buttons.append([{'text': f"🗑 {crop(item['content'], 34)}", 'callback_data': f"mem:del:{item['id']}"}])
            buttons.append([{'text': '🧹 Очистить всю память', 'callback_data': 'mem:clear'}])
        buttons.append([
            {'text': '⬅️ Настройки', 'callback_data': 'ui:settings'},
            {'text': '✖️ Закрыть', 'callback_data': 'ui:close'},
        ])
        self._show_panel(uid, '\n'.join(lines), {'inline_keyboard': buttons}, edit_message_id=edit_message_id)

    def show_reminders(self, uid, *, edit_message_id=None, notice=None):
        items = self.storage.list_reminders(uid, status='pending', limit=10)
        lines = []
        if notice:
            lines.extend([notice, ''])
        lines.append('⏰ <b>Активные напоминания</b>')
        lines.append('<i>Напишите боту, например: «Напомни через 20 минут позвонить клиенту».</i>\n')
        buttons = []
        if not items:
            lines.append('Активных напоминаний нет.')
        else:
            for item in items:
                due_str = self._format_due_time(item['due_at'])
                lines.append(f"• <b>{due_str}</b> - {html.escape(crop(item['text'], 120))}")
                buttons.append([{'text': f"❌ Отменить ({due_str})", 'callback_data': f"rem:cancel:{item['id']}"}])
        buttons.append([
            {'text': '↻ Обновить', 'callback_data': 'ui:reminders'},
            {'text': '⬅️ Настройки', 'callback_data': 'ui:settings'},
            {'text': '✖️ Закрыть', 'callback_data': 'ui:close'},
        ])
        self._show_panel(uid, '\n'.join(lines), {'inline_keyboard': buttons}, edit_message_id=edit_message_id)

    def show_faq(self, uid, *, edit_message_id=None, notice=None):
        if not self.is_owner(uid):
            return
        items = self.storage.list_memories('faq', self.owner_id, limit=15)
        lines = []
        if notice:
            lines.extend([notice, ''])
        lines.append('📚 <b>База знаний ИИ-секретаря (FAQ)</b>')
        lines.append('<i>Сюда добавляются прайс, график работы, адрес, ссылки и частые ответы - секретарь всегда опирается на них в переписке.</i>\n')
        buttons = [[{'text': '➕ Добавить факт / правило', 'callback_data': 'sec:faq_add'}]]
        if not items:
            lines.append('Записей пока нет.')
        else:
            for item in items:
                lines.append(f"• {html.escape(crop(item['content'], 160))}")
                buttons.append([{'text': f"🗑 {crop(item['content'], 34)}", 'callback_data': f"faq:del:{item['id']}"}])
        buttons.append([
            {'text': '⬅️ Секретарь', 'callback_data': 'sec:back'},
            {'text': '✖️ Закрыть', 'callback_data': 'ui:close'},
        ])
        self._show_panel(uid, '\n'.join(lines), {'inline_keyboard': buttons}, edit_message_id=edit_message_id)

    def show_status(self, uid, *, edit_message_id=None):
        spec = nv.resolve_model(self.user_model_key(uid))
        try:
            health = nv.check_health()
            api_line = '✅ доступна' if health.get('default_available') else '✅ подключена'
        except nv.NvidiaError as exc:
            api_line = '⚠️ ' + nv.friendly_error(exc.code)
        active_skills = len(self._enabled_skills())
        pending_rems = len(self.storage.list_reminders(uid, status='pending', limit=20))
        lines = [
            '📡 <b>Состояние бота</b>',
            f'Модель: <b>{html.escape(spec.label)}</b> (<code>{html.escape(spec.public_id)}</code>)',
            f'Статус API: {api_line}',
            f'Скилы ИИ: <b>{active_skills}/{len(sk.SKILL_SPECS)}</b> | Глубокое мышление: <b>{"вкл" if self._thinking_enabled() else "выкл"}</b>',
            f'Активных напоминаний: <b>{pending_rems}</b>',
        ]
        if self.is_owner(uid):
            sec_spec = nv.resolve_model(self.secretary_model_key())
            sec_on = self.storage.get_setting('secretary_enabled') == '1'
            notify_on = self.storage.get_setting('secretary_notify') == '1'
            conns = [c for c in self.storage.list_business_connections() if c['user_id'] == self.owner_id and c['is_enabled']]
            lines.append(f'Модель секретаря: <b>{html.escape(sec_spec.label)}</b>')
            lines.append(f'Telegram Business подключений: <b>{len(conns)}</b>')
            lines.append(f'Секретарь: <b>{"🟢 ВКЛЮЧЕН" if sec_on else "⏸ НА ПАУЗЕ"}</b> | Уведомления: <b>{"🟢 ВКЛЮЧЕНЫ" if notify_on else "🔴 ВЫКЛЮЧЕНЫ"}</b>')
            lines.append(f'Время сервера: <b>{local_time_str(self.clock())}</b>')
        buttons = [[{'text': '↻ Обновить', 'callback_data': 'sys:status'}]]
        if self.is_owner(uid):
            buttons[0].append({'text': '← Назад', 'callback_data': 'ui:settings'})
        buttons.append([{'text': '✖️ Закрыть', 'callback_data': 'ui:close'}])
        self._show_panel(uid, '\n'.join(lines), {'inline_keyboard': buttons}, edit_message_id=edit_message_id)

    def show_business_chats(self, uid, *, edit_message_id=None):
        if not self.is_owner(uid):
            return
        rows = self.storage.list_business_chats(limit=10)
        if not rows:
            buttons = [[
                {'text': '← Назад', 'callback_data': 'ui:secretary'},
                {'text': '✖️ Закрыть', 'callback_data': 'ui:close'},
            ]]
            self._show_panel(
                uid,
                '📋 Бизнес-чатов пока нет. Как только кто-то напишет вам при подключённом Telegram Business, чат появится здесь.',
                {'inline_keyboard': buttons},
                edit_message_id=edit_message_id,
            )
            return
        now = self.clock()
        whitelist = self.storage.get_setting('secretary_filter_mode', 'all') == 'whitelist'
        lines = ['📋 <b>Последние Telegram Business чаты</b>', '']
        buttons = []
        for row in rows:
            rid = row['rowid']
            label = row['display_name'] or (f"@{row['username']}" if row['username'] else f"Чат {row['chat_id']}")
            if row['auto_mode'] == 'muted':
                state = '🔇 выкл'
            elif row['paused_until'] > now:
                mins = max(1, int((row['paused_until'] - now) // 60))
                state = f'⏸ пауза (~{mins}м)'
            elif row['auto_mode'] == 'allowed':
                state = '⭐ разрешён'
            else:
                state = '⚪️ не в белом списке' if whitelist else '✅ авто'
            lines.append(f'• <b>{html.escape(crop(label, 40))}</b> - {state}')
            row_btns = []
            if whitelist and row['auto_mode'] != 'allowed':
                row_btns.append({'text': f'⭐ {crop(label, 18)}', 'callback_data': f'bc:allow:{rid}'})
            elif row['paused_until'] > now or row['auto_mode'] == 'muted':
                row_btns.append({'text': f'▶️ {crop(label, 18)}', 'callback_data': f'bc:resume:{rid}'})
            else:
                row_btns.append({'text': f'⏸ {crop(label, 18)}', 'callback_data': f'bc:pause:{rid}'})
            if row['auto_mode'] == 'muted':
                row_btns.append({'text': '🔊 Вкл', 'callback_data': f'bc:auto:{rid}'})
            else:
                row_btns.append({'text': '🔇 Выкл', 'callback_data': f'bc:mute:{rid}'})
            row_btns.append({'text': '🧹 Память', 'callback_data': f'bc:clear:{rid}'})
            buttons.append(row_btns)
        buttons.append([
            {'text': '↻ Обновить', 'callback_data': 'sec:chats'},
            {'text': '← Назад', 'callback_data': 'ui:secretary'},
        ])
        buttons.append([{'text': '✖️ Закрыть', 'callback_data': 'ui:close'}])
        self._show_panel(uid, '\n'.join(lines), {'inline_keyboard': buttons}, edit_message_id=edit_message_id)

    # ---------- Update routing ----------

    def handle(self, update):
        if 'callback_query' in update:
            self._handle_callback(update['callback_query'])
        elif 'business_connection' in update:
            self._handle_business_connection(update['business_connection'])
        elif 'business_message' in update:
            self._handle_business_message(update['business_message'])
        elif 'edited_business_message' in update or 'deleted_business_messages' in update:
            return
        elif 'message' in update:
            self._handle_private_message(update['message'])

    def _handle_callback(self, callback):
        actor = callback.get('from') or {}
        uid = actor.get('id')
        msg = callback.get('message') or {}
        if not uid or actor.get('is_bot') or msg.get('chat', {}).get('type') != 'private':
            self.tg.call('answerCallbackQuery', {'callback_query_id': callback['id'], 'text': 'Доступно только в личном чате с ботом.', 'show_alert': True})
            return
        if not self.is_allowed(uid):
            self.tg.call('answerCallbackQuery', {'callback_query_id': callback['id'], 'text': 'Нет доступа к боту.', 'show_alert': True})
            return
        self.tg.call('answerCallbackQuery', {'callback_query_id': callback['id']})
        data = callback.get('data', '')
        cb_msg_id = msg.get('message_id')

        if data == 'ui:close':
            self.storage.set_pending_input(uid, None)
            self.storage.pop_messages(uid, ('ui', 'toast'))
            self.tg.delete_message(uid, cb_msg_id)
            return
        if data == 'ui:dismiss':
            self.tg.delete_message(uid, cb_msg_id)
            return
        if data == 'ui:turns':
            order = ['3', '5', '1', '0']
            cur = self.user_visible_turns(uid)
            nxt = order[(order.index(cur) + 1) % len(order)] if cur in order else '3'
            self.set_user_visible_turns(uid, nxt)
            self.show_settings(uid, edit_message_id=cb_msg_id)
            return
        if data == 'ui:models':
            self.storage.set_pending_input(uid, None)
            self.show_models(uid, edit_message_id=cb_msg_id)
            return
        if data == 'ui:settings':
            self.storage.set_pending_input(uid, None)
            self.show_settings(uid, edit_message_id=cb_msg_id)
            return
        if data == 'ui:skills':
            self.storage.set_pending_input(uid, None)
            self.show_skills(uid, edit_message_id=cb_msg_id)
            return
        if data == 'ui:memory':
            self.storage.set_pending_input(uid, None)
            self.show_memory(uid, edit_message_id=cb_msg_id)
            return
        if data == 'ui:reminders':
            self.storage.set_pending_input(uid, None)
            self.show_reminders(uid, edit_message_id=cb_msg_id)
            return
        if data.startswith('mem:del:'):
            try:
                mid = int(data.split(':', 2)[2])
            except ValueError:
                return
            self.storage.delete_memory(mid, scope='user', subject_id=uid)
            self.show_memory(uid, edit_message_id=cb_msg_id, notice='🗑 Факт удалён из памяти.')
            return
        if data == 'mem:clear':
            self.storage.clear_memories('user', uid)
            self.show_memory(uid, edit_message_id=cb_msg_id, notice='🧹 Вся память о вас очищена.')
            return
        rem_cancel = re.fullmatch(r'rem:cancel:(\d+)', data)
        if rem_cancel:
            self.storage.update_reminder(int(rem_cancel[1]), uid, status='cancelled')
            self.show_reminders(uid, edit_message_id=cb_msg_id, notice='❌ Напоминание отменено.')
            return
        rem_done = re.fullmatch(r'rem:done:(\d+)', data)
        if rem_done:
            self.storage.update_reminder(int(rem_done[1]), uid, status='done')
            try:
                self.tg.call('editMessageText', {
                    'chat_id': uid,
                    'message_id': cb_msg_id,
                    'text': '✅ <b>Напоминание отмечено выполненным.</b>',
                    'parse_mode': 'HTML',
                    'reply_markup': {'inline_keyboard': [[{'text': '🗑 Скрыть', 'callback_data': 'ui:dismiss'}]]},
                })
            except Exception:
                self._show_toast(uid, '✅ Напоминание выполнено.', reply_markup=self.menu_for(uid))
            return
        rem_snooze = re.fullmatch(r'rem:snooze:(\d+):(\d+)', data)
        if rem_snooze:
            rid, mins = int(rem_snooze[1]), int(rem_snooze[2])
            new_due = self.clock() + mins * 60
            self.storage.update_reminder(rid, uid, status='pending', due_at=new_due)
            try:
                self.tg.call('editMessageText', {
                    'chat_id': uid,
                    'message_id': cb_msg_id,
                    'text': f'💤 Напоминание отложено на <b>{mins} мин</b> (до <b>{self._format_due_time(new_due)}</b>).',
                    'parse_mode': 'HTML',
                    'reply_markup': {'inline_keyboard': [[{'text': '🗑 Скрыть', 'callback_data': 'ui:dismiss'}]]},
                })
            except Exception:
                self._show_toast(uid, f'💤 Отложено на {mins} мин.', reply_markup=self.menu_for(uid))
            return
        if data.startswith('model:'):
            choice = data.split(':', 1)[1]
            if choice in nv.MODELS:
                self.set_user_model_key(uid, choice)
                self.show_models(uid, edit_message_id=cb_msg_id)
            return

        acc = re.fullmatch(r'access:(allow|deny|revoke):(\d+):([0-9a-f]{16})', data)
        if acc:
            self.decide_access(uid, acc[1], int(acc[2]), acc[3], edit_message_id=cb_msg_id)
            return
        if data == 'access:refresh':
            self.show_access(uid, edit_message_id=cb_msg_id)
            return
        if data == 'sys:status':
            self._submit(self.show_status, uid, edit_message_id=cb_msg_id)
            return

        if not self.is_owner(uid):
            self._show_toast(uid, 'Эти настройки доступны только владельцу бота.', reply_markup=self.menu_for(uid))
            return

        if data in ('ui:secretary', 'sec:back'):
            self.storage.set_pending_input(uid, None)
            self.show_secretary(uid, edit_message_id=cb_msg_id)
            return
        if data == 'sec:models':
            self.storage.set_pending_input(uid, None)
            self.show_secretary_models(uid, edit_message_id=cb_msg_id)
            return
        if data.startswith('sec:model:'):
            choice = data.split(':', 2)[2]
            if choice in nv.MODELS:
                self.set_secretary_model_key(choice)
                self.show_secretary_models(
                    uid,
                    edit_message_id=cb_msg_id,
                    notice=f'✅ Модель секретаря: <b>{html.escape(nv.MODELS[choice].label)}</b>.',
                )
            return
        if data == 'skill:thinking':
            cur = self._thinking_enabled()
            new_val = '0' if cur else '1'
            self.storage.set_setting('thinking_mode', new_val)
            self.show_skills(
                uid,
                edit_message_id=cb_msg_id,
                notice='🧠 Глубокое мышление <b>включено</b>.' if new_val == '1' else '⚪️ Глубокое мышление <b>выключено</b>.',
            )
            return
        if data.startswith('skill:toggle:'):
            skey = data.split(':', 2)[2]
            if skey in sk.SKILL_SPECS:
                cur = self.storage.get_setting(f'skill_{skey}', '1') == '1'
                new_val = '0' if cur else '1'
                self.storage.set_setting(f'skill_{skey}', new_val)
                slabel = sk.SKILL_SPECS[skey][0]
                self.show_skills(
                    uid,
                    edit_message_id=cb_msg_id,
                    notice=f'{"🟢 Включён" if new_val == "1" else "⚪️ Отключён"} скил: <b>{html.escape(slabel)}</b>.',
                )
            return
        if data == 'sec:toggle':
            cur = self.storage.get_setting('secretary_enabled') == '1'
            new_val = '0' if cur else '1'
            self.storage.set_setting('secretary_enabled', new_val)
            self.show_secretary(
                uid,
                edit_message_id=cb_msg_id,
                notice='▶️ Автоответы секретаря <b>ВКЛЮЧЕНЫ</b>.' if new_val == '1' else '⏸ Секретарь <b>поставлен на паузу</b>.',
            )
        elif data == 'sec:notify':
            cur = self.storage.get_setting('secretary_notify') == '1'
            new_val = '0' if cur else '1'
            self.storage.set_setting('secretary_notify', new_val)
            self.show_secretary(
                uid,
                edit_message_id=cb_msg_id,
                notice='🔔 Уведомления о входящих <b>ВКЛЮЧЕНЫ</b>.' if new_val == '1' else '🔕 Уведомления о входящих <b>ВЫКЛЮЧЕНЫ</b>.',
            )
        elif data == 'sec:read':
            cur = self.storage.get_setting('secretary_read') == '1'
            new_val = '0' if cur else '1'
            self.storage.set_setting('secretary_read', new_val)
            self.show_secretary(
                uid,
                edit_message_id=cb_msg_id,
                notice='👁 Пометка прочитанными <b>ВКЛЮЧЕНА</b>.' if new_val == '1' else '👁 Пометка прочитанными <b>ВЫКЛЮЧЕНА</b>.',
            )
        elif data == 'sec:style':
            keys = list(sk.SECRETARY_STYLES.keys())
            cur = self.storage.get_setting('secretary_style', 'natural')
            nxt = keys[(keys.index(cur) + 1) % len(keys)] if cur in keys else keys[0]
            self.storage.set_setting('secretary_style', nxt)
            slabel, _ = sk.SECRETARY_STYLES[nxt]
            self.show_secretary(
                uid,
                edit_message_id=cb_msg_id,
                notice=f'🎭 Стиль общения секретаря: <b>{html.escape(slabel)}</b>.',
            )
        elif data == 'sec:faq':
            self.storage.set_pending_input(uid, None)
            self.show_faq(uid, edit_message_id=cb_msg_id)
        elif data == 'sec:faq_add':
            self.storage.set_pending_input(uid, 'faq_add', now=self.clock())
            cancel_kb = {'inline_keyboard': [[{'text': '← Назад', 'callback_data': 'sec:faq'}, {'text': '✖️ Закрыть', 'callback_data': 'ui:close'}]]}
            self._show_panel(
                uid,
                '📚 Пришлите факт для базы знаний секретаря (например: <i>«Консультация стоит 3000₽, работаю пн-пт с 10 до 19»</i>).',
                cancel_kb,
                edit_message_id=cb_msg_id,
            )
        elif data.startswith('faq:del:'):
            try:
                fid = int(data.split(':', 2)[2])
            except ValueError:
                return
            self.storage.delete_memory(fid, scope='faq', subject_id=self.owner_id)
            self.show_faq(uid, edit_message_id=cb_msg_id, notice='🗑 Запись удалена из базы знаний.')
        elif data == 'sec:filter':
            cur = self.storage.get_setting('secretary_filter_mode', 'all')
            self.storage.set_setting('secretary_filter_mode', 'whitelist' if cur == 'all' else 'all')
            self.show_secretary(uid, edit_message_id=cb_msg_id)
        elif data in ('sec:pause:0', 'sec:pause:15', 'sec:pause:30'):
            self.storage.set_setting('secretary_pause_minutes', data.split(':')[-1])
            self.show_secretary(uid, edit_message_id=cb_msg_id)
        elif data == 'sec:note':
            self.storage.set_pending_input(uid, 'note', now=self.clock())
            cancel_kb = {'inline_keyboard': [[{'text': '← Назад', 'callback_data': 'ui:secretary'}, {'text': '✖️ Закрыть', 'callback_data': 'ui:close'}]]}
            self._show_panel(
                uid,
                '📝 Пришлите текст статуса/заметки для ИИ-секретаря (например: <i>«Я на встречах до 18:00, перезвоню вечером»</i>).\nДля очистки напишите <code>очистить</code>.',
                cancel_kb,
                edit_message_id=cb_msg_id,
            )
        elif data == 'sec:note_clear':
            self.storage.set_setting('secretary_status_note', '')
            self.show_secretary(uid, edit_message_id=cb_msg_id, notice='🗑 Заметка очищена.')
        elif data == 'sec:prompt_chat':
            self.storage.set_pending_input(uid, 'chat_prompt', now=self.clock())
            cancel_kb = {'inline_keyboard': [[{'text': '← Назад', 'callback_data': 'ui:settings'}, {'text': '✖️ Закрыть', 'callback_data': 'ui:close'}]]}
            self._show_panel(
                uid,
                '✏️ Пришлите новый системный промпт для личного ИИ-чата (или <code>сброс</code> для возврата по умолчанию).',
                cancel_kb,
                edit_message_id=cb_msg_id,
            )
        elif data == 'sec:prompt_sec':
            self.storage.set_pending_input(uid, 'secretary_prompt', now=self.clock())
            cancel_kb = {'inline_keyboard': [[{'text': '← Назад', 'callback_data': 'ui:settings'}, {'text': '✖️ Закрыть', 'callback_data': 'ui:close'}]]}
            self._show_panel(
                uid,
                '✏️ Пришлите новый системный промпт для ИИ-секретаря (или <code>сброс</code> для возврата по умолчанию).',
                cancel_kb,
                edit_message_id=cb_msg_id,
            )
        elif data == 'sec:reset_prompts':
            self.storage.set_setting('chat_prompt', DEFAULT_CHAT_PROMPT)
            self.storage.set_setting('secretary_prompt', DEFAULT_SECRETARY_PROMPT)
            self.show_settings(uid, edit_message_id=cb_msg_id, notice='↺ Промпты сброшены по умолчанию.')
        elif data == 'sec:chats':
            self.show_business_chats(uid, edit_message_id=cb_msg_id)
        else:
            bc = re.fullmatch(r'bc:(pause|resume|mute|auto|allow|clear):(\d+)', data)
            if bc:
                self._handle_business_chat_action(uid, bc[1], int(bc[2]), edit_message_id=cb_msg_id)

    def _handle_business_chat_action(self, uid, action, row_id, *, edit_message_id=None):
        row = self.storage.get_business_chat_by_rowid(row_id)
        if not row:
            self._show_toast(uid, 'Чат не найден.', reply_markup=self.menu_for(uid))
            return
        conn_id, chat_id = row['connection_id'], row['chat_id']
        now = self.clock()
        if action == 'pause':
            self.storage.update_business_chat_fields(conn_id, chat_id, paused_until=now + 1800, updated=now)
        elif action == 'resume':
            fields = {'paused_until': 0, 'updated': now}
            if row['auto_mode'] == 'muted':
                fields['auto_mode'] = 'allowed' if self.storage.get_setting('secretary_filter_mode') == 'whitelist' else 'auto'
            self.storage.update_business_chat_fields(conn_id, chat_id, **fields)
        elif action == 'mute':
            self.storage.update_business_chat_fields(conn_id, chat_id, auto_mode='muted', updated=now)
        elif action == 'auto':
            self.storage.update_business_chat_fields(conn_id, chat_id, auto_mode='auto', paused_until=0, updated=now)
        elif action == 'allow':
            self.storage.update_business_chat_fields(conn_id, chat_id, auto_mode='allowed', paused_until=0, updated=now)
        elif action == 'clear':
            self.storage.clear_history(f'biz:{conn_id}', chat_id)
            self._show_toast(uid, '🧹 История этого бизнес-чата очищена.', reply_markup=self.menu_for(uid))
            return
        self.show_business_chats(uid, edit_message_id=edit_message_id)

    # ---------- Direct private chat ----------

    def _handle_private_message(self, msg):
        chat = msg.get('chat') or {}
        actor = msg.get('from') or {}
        uid = actor.get('id')
        if not uid or actor.get('is_bot') or chat.get('type') != 'private' or chat.get('id') != uid:
            return

        text = (msg.get('text') or msg.get('caption') or '').strip()
        command = text.split('@', 1)[0].split(' ', 1)[0].lower() if text.startswith('/') else ''
        msg_id = msg.get('message_id')

        if not self.is_allowed(uid):
            if command == '/start':
                self.request_access(uid, actor)
            else:
                self.send_user_html(uid, '🔐 Доступ к боту закрыт. Отправьте /start для подачи заявки - за доступом обращайтесь к @b2why.', {'remove_keyboard': True})
            return

        if command in ('/start', '/help'):
            self.storage.set_pending_input(uid, None)
            self._delete_incoming(uid, msg_id)
            self.show_welcome(uid)
            return
        if command == '/cancel':
            self.storage.set_pending_input(uid, None)
            self._delete_incoming(uid, msg_id)
            self._cleanup_messages(uid, ('ui', 'toast'))
            self._show_toast(uid, 'Отменено.', reply_markup=self.menu_for(uid))
            return
        if command in ('/reset', '/new') or text == BTN_NEW_CHAT:
            self.storage.set_pending_input(uid, None)
            self._delete_incoming(uid, msg_id)
            self.storage.clear_history('direct', uid)
            self.storage.set_setting(f'last_photo:{uid}', '')
            self._cleanup_messages(uid, ('chat', 'ui', 'toast'))
            self._show_toast(uid, '🧹 <b>Новый диалог начат.</b>\nПредыдущие сообщения и память очищены - задавайте вопрос!', reply_markup=self.menu_for(uid))
            return
        if command in ('/img', '/image', '/photo', '/draw'):
            self.storage.set_pending_input(uid, None)
            photo_id = _extract_photo_file_id(msg)
            arg = (msg.get('caption') or '').strip() if photo_id else (text.split(' ', 1)[1].strip() if command and ' ' in text else '')
            if arg.startswith('/'):
                arg = ''
            if photo_id or arg:
                if photo_id:
                    self.storage.set_setting(f'last_photo:{uid}', photo_id)
                else:
                    self._delete_incoming(uid, msg_id)
                    msg_id = None
                self._submit(self._process_image_generation, uid, msg_id, arg, photo_id, True)
            else:
                self._delete_incoming(uid, msg_id)
                self.storage.set_pending_input(uid, 'image_prompt', now=self.clock())
                kb = {'inline_keyboard': [[{'text': '✖️ Отмена', 'callback_data': 'ui:close'}]]}
                self._show_panel(
                    uid,
                    '🎨 <b>Создание фото по промпту</b>\n\nПришлите описание картинки (например: <i>«ночной киберпанк-город под дождём»</i>) '
                    'либо отправьте <b>фотографию с подписью</b> - я проанализирую её и сделаю новое фото на основе вашего промпта.',
                    kb,
                )
            return
        if command in ('/model', '/models') or text == BTN_MODEL:
            self.storage.set_pending_input(uid, None)
            self._delete_incoming(uid, msg_id)
            self.show_models(uid)
            return
        if command == '/secretary' or text == BTN_SECRETARY:
            self.storage.set_pending_input(uid, None)
            self._delete_incoming(uid, msg_id)
            self.show_secretary(uid)
            return
        if command == '/chats' or text == BTN_CHATS:
            self.storage.set_pending_input(uid, None)
            self._delete_incoming(uid, msg_id)
            self.show_business_chats(uid)
            return
        if command == '/settings' or command == '/prompt' or text == BTN_SETTINGS:
            self.storage.set_pending_input(uid, None)
            self._delete_incoming(uid, msg_id)
            self.show_settings(uid)
            return
        if command == '/access' or text == BTN_ACCESS:
            self.storage.set_pending_input(uid, None)
            self._delete_incoming(uid, msg_id)
            self.show_access(uid)
            return
        if command == '/status':
            self.storage.set_pending_input(uid, None)
            self._delete_incoming(uid, msg_id)
            self._submit(self.show_status, uid)
            return
        if command == '/skills':
            self.storage.set_pending_input(uid, None)
            self._delete_incoming(uid, msg_id)
            self.show_skills(uid)
            return
        if command == '/memory':
            self.storage.set_pending_input(uid, None)
            self._delete_incoming(uid, msg_id)
            self.show_memory(uid)
            return
        if command == '/reminders':
            self.storage.set_pending_input(uid, None)
            self._delete_incoming(uid, msg_id)
            self.show_reminders(uid)
            return
        if command == '/note' or text == BTN_NOTE:
            self._delete_incoming(uid, msg_id)
            if not self.is_owner(uid):
                self._show_toast(uid, 'Заметка секретаря доступна только владельцу.', reply_markup=self.menu_for(uid))
                return
            arg = text.split(' ', 1)[1].strip() if command == '/note' and ' ' in text else ''
            if arg:
                if arg.lower() in ('clear', 'очистить', '-'):
                    self.storage.set_setting('secretary_status_note', '')
                    self.show_secretary(uid, notice='🗑 Заметка секретаря очищена.')
                else:
                    self.storage.set_setting('secretary_status_note', arg[:1000])
                    self.show_secretary(uid, notice=f'✅ Заметка обновлена: <i>{html.escape(arg[:300])}</i>')
            else:
                self.storage.set_pending_input(uid, 'note', now=self.clock())
                cancel_kb = {'inline_keyboard': [[{'text': '← Назад', 'callback_data': 'ui:secretary'}, {'text': '✖️ Закрыть', 'callback_data': 'ui:close'}]]}
                self._show_panel(uid, '📝 Пришлите заметку/статус для секретаря (или <code>очистить</code>).', cancel_kb)
            return

        photo_id = _extract_photo_file_id(msg)
        pending = self.storage.get_pending_input(uid)
        if pending == 'image_prompt':
            self.storage.set_pending_input(uid, None)
            if photo_id and not text:
                self.storage.set_setting(f'last_photo:{uid}', photo_id)
                self.storage.set_pending_input(uid, f'image_photo:{photo_id}:{msg_id or 0}', now=self.clock())
                kb = {'inline_keyboard': [[{'text': '✖️ Отмена', 'callback_data': 'ui:close'}]]}
                self._show_panel(uid, '📸 Фото получил! Теперь отправьте промпт - что именно сделать на его основе.', kb)
                return
            if text or photo_id:
                if photo_id:
                    self.storage.set_setting(f'last_photo:{uid}', photo_id)
                self._submit(self._process_image_generation, uid, msg_id, text, photo_id, True)
                return
        elif pending and pending.startswith('image_photo:'):
            parts = pending.split(':', 2)
            ref_photo_id = parts[1]
            ref_msg_id = int(parts[2]) if len(parts) > 2 and parts[2].isdigit() and int(parts[2]) > 0 else None
            self.storage.set_pending_input(uid, None)
            if text:
                self._submit(self._process_image_generation, uid, msg_id, text, photo_id or ref_photo_id, True, extra_msg_ids=[ref_msg_id] if ref_msg_id else None)
                return
        elif pending and self.is_owner(uid) and text:
            self._delete_incoming(uid, msg_id)
            self._apply_pending_input(uid, pending, text)
            return

        doc = msg.get('document')
        has_doc = isinstance(doc, dict) and bool(doc.get('file_id'))
        if not text and not photo_id and not has_doc:
            self._delete_incoming(uid, msg_id)
            self._show_toast(
                uid,
                'Отправьте текст, фото или текстовый файл (.txt/.md/.py/.csv/.json) - голосовые и видео пока не поддерживаются.',
                reply_markup=self.menu_for(uid),
            )
            return

        if photo_id:
            self.storage.set_setting(f'last_photo:{uid}', photo_id)

        if has_doc and not photo_id:
            self._submit(self._process_document_turn, uid, msg_id, text, doc)
            return

        self._submit(self._process_direct_turn, uid, msg_id, text, photo_id)

    def _apply_pending_input(self, uid, kind, text):
        self.storage.set_pending_input(uid, None)
        cleaned = text.strip()
        if kind == 'note':
            if cleaned.lower() in ('clear', 'очистить', '-'):
                self.storage.set_setting('secretary_status_note', '')
                self.show_secretary(uid, notice='🗑 Заметка секретаря очищена.')
            else:
                self.storage.set_setting('secretary_status_note', cleaned[:1000])
                self.show_secretary(uid, notice=f'✅ Заметка обновлена: <i>{html.escape(cleaned[:300])}</i>')
        elif kind == 'faq_add':
            self.storage.add_memory('faq', self.owner_id, cleaned[:600], category='faq', max_items=40, now=self.clock())
            self.show_faq(uid, notice='✅ Факт добавлен в базу знаний секретаря.')
        elif kind == 'chat_prompt':
            val = DEFAULT_CHAT_PROMPT if cleaned.lower() in ('сброс', 'reset', 'default') else cleaned[:2500]
            self.storage.set_setting('chat_prompt', val)
            self.show_settings(uid, notice='✅ Системный промпт личного чата обновлён.')
        elif kind == 'secretary_prompt':
            val = DEFAULT_SECRETARY_PROMPT if cleaned.lower() in ('сброс', 'reset', 'default') else cleaned[:2500]
            self.storage.set_setting('secretary_prompt', val)
            self.show_settings(uid, notice='✅ Системный промпт ИИ-секретаря обновлён.')

    def _download_photo_bytes(self, photo_id):
        if not photo_id:
            return None, 'image/jpeg'
        return self.tg.download_file(photo_id)

    def _build_user_content(self, text, photo_id):
        if not photo_id:
            return text, text
        prompt_text = text or 'Опиши это изображение и ответь, если на нём есть вопрос.'
        try:
            raw, mime = self._download_photo_bytes(photo_id)
            b64 = base64.b64encode(raw).decode('ascii')
            content = [
                {'type': 'text', 'text': prompt_text},
                {'type': 'image_url', 'image_url': {'url': f'data:{mime};base64,{b64}'}},
            ]
            history_text = f'[Фото] {prompt_text}'
            return content, history_text
        except TelegramError:
            fallback = (text + '\n[Пользователь приложил фото, но не удалось загрузить файл]') if text else '[Пользователь приложил фото, но не удалось загрузить файл]'
            return fallback, fallback

    def _track_and_trim_direct_turn(self, uid, msg_ids, now):
        turn_id = self.storage.next_turn_id(uid)
        for mid in msg_ids:
            if mid is not None:
                self.storage.track_message(uid, mid, 'chat', turn_id=turn_id, now=now)
        try:
            keep_turns = int(self.user_visible_turns(uid) or '3')
        except ValueError:
            keep_turns = 3
        if keep_turns > 0:
            old_rows = self.storage.pop_excess_chat_turns(uid, keep_turns)
            cutoff = now - 47.5 * 3600
            old_ids = [mid for mid, created in old_rows if created >= cutoff]
            if old_ids:
                self.tg.delete_messages(uid, old_ids)

    def _deliver_generated_image(
        self,
        uid,
        message_id,
        text,
        photo_id,
        plan,
        *,
        source_bytes=None,
        source_mime='image/jpeg',
        extra_msg_ids=None,
    ):
        def pulse_upload():
            try:
                self.tg.call('sendChatAction', {'chat_id': uid, 'action': 'upload_photo'})
            except Exception:
                pass

        self._show_toast(uid, '🎨 <i>Генерирую фото на основе вашего запроса (обычно 15-45 сек)…</i>')
        pulse_upload()
        try:
            if self.image_fn is None:
                image_bytes, mime = img.generate_image(
                    plan['image_prompt'],
                    source_bytes=source_bytes,
                    source_mime=source_mime,
                    strength=plan.get('strength', 0.62),
                    progress_cb=pulse_upload,
                )
            else:
                image_bytes, mime = self.image_fn(plan['image_prompt'])
        except img.ImageError as exc:
            self._show_toast(uid, '⚠️ ' + html.escape(img.friendly_error(exc)), reply_markup=self.menu_for(uid))
            return

        caption_parts = []
        if plan.get('analysis_ru'):
            caption_parts.append('🔍 ' + plan['analysis_ru'])
        if plan.get('caption_ru'):
            caption_parts.append('🎨 ' + plan['caption_ru'])
        caption = '\n\n'.join(caption_parts) or '🎨 Готово!'

        now = self.clock()
        self._cleanup_messages(uid, ('ui', 'toast'))
        sent = self.tg.send_photo(
            uid,
            image_bytes,
            mime=mime,
            caption=caption,
            reply_markup=self.menu_for(uid),
            format_markdown=False,
        )
        history_user = f'[Фото + промпт] {text}' if photo_id else f'[Запрос фото] {text}'
        history_assistant = f"[Сгенерировано фото: {plan.get('caption_ru') or plan['image_prompt']}]"
        self.storage.append_message('direct', uid, 'user', history_user, now=now)
        self.storage.append_message('direct', uid, 'assistant', history_assistant, now=now)

        tracked = list(extra_msg_ids or []) + [message_id]
        if isinstance(sent, dict) and sent.get('message_id'):
            tracked.append(sent['message_id'])
        self._track_and_trim_direct_turn(uid, tracked, now)

    def _run_image_flow(self, uid, message_id, text, photo_id, *, force, history, extra_msg_ids=None):
        try:
            self.tg.call('sendChatAction', {'chat_id': uid, 'action': 'upload_photo'})
        except Exception:
            pass
        source_bytes, source_mime = (None, 'image/jpeg')
        image_b64 = None
        if photo_id:
            try:
                source_bytes, source_mime = self._download_photo_bytes(photo_id)
                image_b64 = base64.b64encode(source_bytes).decode('ascii')
            except TelegramError:
                source_bytes = None
                image_b64 = None
        plan = img.plan_image_generation(
            text,
            image_b64=image_b64,
            image_mime=source_mime or 'image/jpeg',
            history=history,
            force=force,
            llm_fn=self.llm_fn,
        )
        if not force and plan.get('action') != 'generate_image':
            return False
        self._deliver_generated_image(
            uid,
            message_id,
            text,
            photo_id,
            plan,
            source_bytes=source_bytes,
            source_mime=source_mime or 'image/jpeg',
            extra_msg_ids=extra_msg_ids,
        )
        return True

    def _process_image_generation(self, uid, message_id, text, photo_id, force=True, *, extra_msg_ids=None):
        with self._chat_lock('direct', uid):
            history = self.storage.get_history('direct', uid, limit=8)
            self._run_image_flow(
                uid,
                message_id,
                text,
                photo_id,
                force=force,
                history=history,
                extra_msg_ids=extra_msg_ids,
            )

    def _process_direct_turn(self, uid, message_id, text, photo_id):
        with self._chat_lock('direct', uid):
            history = self.storage.get_history('direct', uid, limit=18)
            ref_photo_id = photo_id
            if not ref_photo_id and text:
                last_photo = self.storage.get_setting(f'last_photo:{uid}', '')
                if last_photo and re.search(
                    r'\b(эт(?:о|ой|ого|ом)\s+фото|на\s+(?:его|её|ее|той)?\s*основе|по\s+нему|из\s+него|предыдущ\w*\s+фото|перерисуй|поменяй\s+фон|в\s+стил\w*)\b',
                    text,
                    re.IGNORECASE,
                ):
                    ref_photo_id = last_photo

            if img.looks_like_image_request(text, has_photo=bool(ref_photo_id)):
                if self._run_image_flow(uid, message_id, text, ref_photo_id, force=False, history=history):
                    return

            try:
                self.tg.call('sendChatAction', {'chat_id': uid, 'action': 'typing'})
            except Exception:
                pass
            model_key = self.user_model_key(uid)
            spec = nv.resolve_model(model_key)
            if photo_id and not spec.vision:
                spec = next((m for m in nv.MODELS.values() if m.vision), spec)
            system_parts = [
                self.storage.get_setting('chat_prompt'),
                model_identity_prompt(spec, secretary=False),
                f'Текущие дата и время: {local_time_str(self.clock())}.',
            ]
            user_mems = self.storage.list_memories('user', uid, limit=15)
            if user_mems:
                mem_lines = '\n'.join(f"- #{m['id']} [{m['category']}] {m['content']}" for m in user_mems)
                system_parts.append('Долговременная память о пользователе:\n' + mem_lines)
            runtime = sk.ToolRuntime(
                mode='direct',
                storage=self.storage,
                owner_id=self.owner_id,
                uid=uid,
                clock=self.clock,
                enabled_skills=self._enabled_skills(),
            )
            if runtime.schemas():
                system_parts.append(
                    'У тебя есть инструменты (поиск в интернете, чтение страниц, погода и курсы валют, калькулятор, память, напоминания). '
                    'Используй их молча, когда нужны свежие данные, вычисления или действия, и не выдумывай факты.'
                )
            user_content, history_text = self._build_user_content(text, photo_id)
            messages = [{'role': 'system', 'content': '\n\n'.join(system_parts)}] + history + [{'role': 'user', 'content': user_content}]
            try:
                reply, _used_spec = self._run_llm_with_tools(messages, model_key, runtime)
            except nv.NvidiaError as exc:
                self._show_toast(uid, '⚠️ ' + html.escape(nv.friendly_error(exc.code)), reply_markup=self.menu_for(uid))
                return
            now = self.clock()
            self._cleanup_messages(uid, ('ui', 'toast'))
            sent_msgs = self.tg.send_text_many(uid, reply, reply_markup=self.menu_for(uid), format_markdown=True)
            self.storage.append_message('direct', uid, 'user', history_text, now=now)
            self.storage.append_message('direct', uid, 'assistant', reply, now=now)

            tracked = [message_id] + [s['message_id'] for s in sent_msgs if isinstance(s, dict) and s.get('message_id')]
            self._track_and_trim_direct_turn(uid, tracked, now)

    def _call_llm_step(self, messages, model_key, *, tools=None):
        if self._custom_llm_fn is None:
            return nv.chat_completion_step(
                messages,
                model_key,
                tools=tools or None,
                enable_thinking=self._thinking_enabled(),
            )
        try:
            sig = inspect.signature(self._custom_llm_fn)
            params = sig.parameters
            accepts_tools = 'tools' in params or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
        except (TypeError, ValueError):
            accepts_tools = False
        res = self._custom_llm_fn(messages, model_key, tools=tools) if accepts_tools else self._custom_llm_fn(messages, model_key)
        reply_or_step, spec = res
        if isinstance(reply_or_step, dict):
            return {
                'content': str(reply_or_step.get('content') or ''),
                'tool_calls': list(reply_or_step.get('tool_calls') or []),
            }, spec
        return {'content': str(reply_or_step or ''), 'tool_calls': []}, spec

    def _run_llm_with_tools(self, messages, model_key, runtime, *, max_rounds=4):
        tools = runtime.schemas() if runtime is not None else []
        work_msgs = list(messages)
        used_spec = nv.resolve_model(model_key)
        for _ in range(max_rounds):
            step, used_spec = self._call_llm_step(work_msgs, model_key, tools=tools or None)
            tool_calls = step.get('tool_calls') or []
            content = nv.clean_reply(step.get('content') or '')
            if not tool_calls or not tools:
                return (content or 'Готово.', used_spec)
            limited_calls = tool_calls[:4]
            work_msgs.append({
                'role': 'assistant',
                'content': step.get('content') or '',
                'tool_calls': limited_calls,
            })
            for idx, call in enumerate(limited_calls):
                fn = call.get('function') or {}
                call_id = call.get('id') or f'call_{idx}'
                result_str = runtime.execute(fn.get('name', ''), fn.get('arguments', '{}'))
                work_msgs.append({
                    'role': 'tool',
                    'tool_call_id': call_id,
                    'content': result_str,
                })
        step, used_spec = self._call_llm_step(work_msgs, model_key, tools=None)
        return (nv.clean_reply(step.get('content') or '') or 'Готово.', used_spec)

    def _process_document_turn(self, uid, message_id, text, doc):
        with self._chat_lock('direct', uid):
            try:
                self.tg.call('sendChatAction', {'chat_id': uid, 'action': 'typing'})
            except Exception:
                pass
            fname = doc.get('file_name') or 'document.txt'
            try:
                raw, _mime = self.tg.download_file(doc['file_id'])
            except TelegramError:
                self._show_toast(uid, '⚠️ Не удалось скачать файл из Telegram (возможно, он слишком большой).', reply_markup=self.menu_for(uid))
                return
            try:
                extracted, truncated = sk.extract_document_text(raw, fname)
            except ValueError as exc:
                self._show_toast(uid, f'📄 {html.escape(str(exc))}', reply_markup=self.menu_for(uid))
                return
            if not extracted:
                self._show_toast(uid, f'📄 Файл <b>{html.escape(fname)}</b> пуст.', reply_markup=self.menu_for(uid))
                return
            trunc_note = '\n[Примечание: показана только первая часть длинного файла]' if truncated else ''
            history = self.storage.get_history('direct', uid, limit=18)
            model_key = self.user_model_key(uid)
            spec = nv.resolve_model(model_key)
            prompt = text or 'Кратко разбери содержимое этого файла и выдели главное.'
            system_parts = [
                self.storage.get_setting('chat_prompt'),
                model_identity_prompt(spec, secretary=False),
                f'Текущие дата и время: {local_time_str(self.clock())}.',
            ]
            user_mems = self.storage.list_memories('user', uid, limit=15)
            if user_mems:
                system_parts.append('Долговременная память о пользователе:\n' + '\n'.join(f"- #{m['id']} [{m['category']}] {m['content']}" for m in user_mems))
            runtime = sk.ToolRuntime(
                mode='direct',
                storage=self.storage,
                owner_id=self.owner_id,
                uid=uid,
                clock=self.clock,
                enabled_skills=self._enabled_skills(),
            )
            full_user_text = f'[Содержимое файла {fname}]{trunc_note}\n{extracted}\n\nЗапрос пользователя: {prompt}'
            history_text = f'[Файл {fname}] {prompt}'
            messages = [{'role': 'system', 'content': '\n\n'.join(system_parts)}] + history + [{'role': 'user', 'content': full_user_text}]
            try:
                reply, _used_spec = self._run_llm_with_tools(messages, model_key, runtime)
            except nv.NvidiaError as exc:
                self._show_toast(uid, '⚠️ ' + html.escape(nv.friendly_error(exc.code)), reply_markup=self.menu_for(uid))
                return
            now = self.clock()
            self._cleanup_messages(uid, ('ui', 'toast'))
            sent_msgs = self.tg.send_text_many(uid, reply, reply_markup=self.menu_for(uid), format_markdown=True)
            self.storage.append_message('direct', uid, 'user', history_text, now=now)
            self.storage.append_message('direct', uid, 'assistant', reply, now=now)
            tracked = [message_id] + [s['message_id'] for s in sent_msgs if isinstance(s, dict) and s.get('message_id')]
            self._track_and_trim_direct_turn(uid, tracked, now)

    # ---------- Telegram Business AI Secretary ----------

    def _extract_rights(self, conn):
        rights = conn.get('rights')
        if isinstance(rights, dict):
            return rights
        if 'can_reply' in conn:
            return {'can_reply': bool(conn.get('can_reply'))}
        return {}

    def _ensure_business_connection(self, conn_id):
        existing = self.storage.get_business_connection(conn_id)
        if existing:
            return existing
        try:
            fetched = self.tg.call('getBusinessConnection', {'business_connection_id': conn_id})
        except Exception:
            return None
        user_id = (fetched.get('user') or {}).get('id')
        if not user_id:
            return None
        rights = self._extract_rights(fetched)
        self.storage.upsert_business_connection(
            conn_id,
            user_id,
            fetched.get('user_chat_id', 0),
            bool(fetched.get('is_enabled')),
            rights,
            now=self.clock(),
        )
        return self.storage.get_business_connection(conn_id)

    def _handle_business_connection(self, conn):
        conn_id = conn.get('id')
        user = conn.get('user') or {}
        user_id = user.get('id')
        if not conn_id or not user_id:
            return
        if int(user_id) != self.owner_id:
            LOG.warning('Ignoring unauthorized business connection from user_id=%s', user_id)
            return
        is_enabled = bool(conn.get('is_enabled'))
        rights = self._extract_rights(conn)
        self.storage.upsert_business_connection(
            conn_id,
            user_id,
            conn.get('user_chat_id', 0),
            is_enabled,
            rights,
            now=self.clock(),
        )
        try:
            if is_enabled and rights.get('can_reply'):
                self.send_owner_html('✅ <b>Telegram Business подключён!</b>\nИИ-секретарь готов отвечать на входящие сообщения в ваших личных чатах.\nНастройки: /secretary', self.menu_for(self.owner_id))
            elif is_enabled:
                self.send_owner_html('⚠️ <b>Telegram Business подключён, но нет права отвечать на сообщения.</b>\nВключите «Отвечать на сообщения» в Настройки → Telegram для бизнеса → Чат-боты.', self.menu_for(self.owner_id))
            else:
                self.send_owner_html('ℹ️ Подключение Telegram Business отключено.', self.menu_for(self.owner_id))
        except Exception as exc:
            LOG.warning('Could not notify owner of business_connection (%s)', type(exc).__name__)

    def _handle_business_message(self, msg):
        conn_id = msg.get('business_connection_id')
        chat = msg.get('chat') or {}
        chat_id = chat.get('id')
        if not conn_id or not chat_id or chat.get('type') != 'private':
            return
        if msg.get('sender_business_bot'):
            return
        conn = self._ensure_business_connection(conn_id)
        if not conn or int(conn['user_id']) != self.owner_id or not conn['is_enabled']:
            return

        sender = msg.get('from') or {}
        sender_id = sender.get('id')
        if not sender_id:
            return
        now = self.clock()
        disp_name, disp_user = actor_label(chat)
        self.storage.upsert_business_chat(conn_id, chat_id, display_name=disp_name, username=disp_user, now=now)

        text = (msg.get('text') or msg.get('caption') or '').strip()
        photo_id = _extract_photo_file_id(msg)
        media_kind = _describe_unsupported_media(msg)

        # Owner manually replied in the business chat -> record context and pause auto-replies.
        if int(sender_id) == self.owner_id:
            summary = text or ('[Фото]' if photo_id else f'[{media_kind or "Сообщение"}]')
            self.storage.append_message(f'biz:{conn_id}', chat_id, 'assistant', f'[Владелец написал лично]: {summary}', now=now)
            pause_raw = self.storage.get_setting('secretary_pause_minutes', '30')
            pause_mins = int(pause_raw) if pause_raw.isdigit() else 30
            paused_until = now + (pause_mins * 60 if pause_mins > 0 else 3650 * 86400)
            self.storage.update_business_chat_fields(
                conn_id,
                chat_id,
                last_owner_msg=now,
                paused_until=paused_until,
                updated=now,
            )
            return

        if sender.get('is_bot'):
            return

        self.storage.update_business_chat_fields(conn_id, chat_id, last_contact_msg=now, updated=now)
        chat_row = self.storage.get_business_chat(conn_id, chat_id)
        eligible, reason = self._secretary_eligible(conn, chat_row, now)
        if not eligible:
            if reason in ('paused', 'not_whitelisted'):
                preview_raw = text or ('[Фото]' if photo_id else f'[{media_kind or "медиа"}]')
                if reason == 'paused':
                    self.storage.append_message(f'biz:{conn_id}', chat_id, 'user', preview_raw, now=now)
                if self.storage.get_setting('secretary_notify') == '1':
                    why = 'секретарь на паузе' if reason == 'paused' else 'чат не в белом списке'
                    self._notify_owner_business_event(
                        chat_row,
                        crop(preview_raw, 300),
                        reply=None,
                        reason=why,
                        allow_action=(reason == 'not_whitelisted'),
                    )
            return

        item = {
            'msg_id': msg.get('message_id'),
            'text': text,
            'photo_id': photo_id,
            'media_kind': media_kind,
        }
        if self.coalesce_seconds <= 0 or not self.async_workers:
            self._process_business_items(conn_id, chat_id, [item])
            return

        key = (conn_id, int(chat_id))
        with self._burst_guard:
            entry = self._bursts.get(key)
            if entry and entry.get('timer'):
                entry['timer'].cancel()
            items = entry['items'] if entry else []
            items.append(item)
            timer = threading.Timer(self.coalesce_seconds, self._flush_business_burst, args=(conn_id, int(chat_id)))
            timer.daemon = True
            self._bursts[key] = {'items': items, 'timer': timer}
            timer.start()

    def _flush_business_burst(self, conn_id, chat_id):
        key = (conn_id, int(chat_id))
        with self._burst_guard:
            entry = self._bursts.pop(key, None)
        if not entry or not entry.get('items'):
            return
        self._submit(self._process_business_items, conn_id, int(chat_id), entry['items'])

    def _secretary_eligible(self, conn, chat_row, now):
        if self.storage.get_setting('secretary_enabled') != '1':
            return False, 'disabled'
        if not conn['rights'].get('can_reply'):
            return False, 'no_right'
        if not chat_row:
            return False, 'missing_chat'
        if chat_row['auto_mode'] == 'muted':
            return False, 'muted'
        if self.storage.get_setting('secretary_filter_mode', 'all') == 'whitelist' and chat_row['auto_mode'] != 'allowed':
            return False, 'not_whitelisted'
        if chat_row['paused_until'] > now:
            return False, 'paused'
        return True, 'ok'

    def _process_business_items(self, conn_id, chat_id, items):
        with self._chat_lock(f'biz:{conn_id}', chat_id):
            now = self.clock()
            conn = self.storage.get_business_connection(conn_id)
            chat_row = self.storage.get_business_chat(conn_id, chat_id)
            if not conn or not conn['is_enabled'] or not chat_row:
                return
            eligible, _ = self._secretary_eligible(conn, chat_row, now)
            if not eligible:
                return

            texts = [it['text'] for it in items if it.get('text')]
            combined_text = '\n'.join(texts).strip()
            photo_id = next((it['photo_id'] for it in reversed(items) if it.get('photo_id')), None)
            media_kind = next((it['media_kind'] for it in reversed(items) if it.get('media_kind')), None)
            last_msg_id = items[-1].get('msg_id')

            if self.storage.get_setting('secretary_read') == '1' and conn['rights'].get('can_read_messages') and last_msg_id:
                try:
                    self.tg.call('readBusinessMessage', {
                        'business_connection_id': conn_id,
                        'chat_id': chat_id,
                        'message_id': last_msg_id,
                    })
                except Exception:
                    pass

            if not combined_text and not photo_id:
                reply = (
                    'Здравствуйте! Я ИИ-секретарь. К сожалению, я не могу прослушать голосовое или просмотреть такой тип файла - '
                    'напишите, пожалуйста, текстом, и я передам всё владельцу.'
                )
                history_text = f'[{media_kind or "медиа без текста"}]'
                try:
                    self.tg.send_text(chat_id, reply, business_connection_id=conn_id, format_markdown=True)
                except Exception as exc:
                    LOG.warning('Failed to send secretary fallback reply (%s)', type(exc).__name__)
                    return
                self.storage.append_message(f'biz:{conn_id}', chat_id, 'user', history_text, now=now)
                self.storage.append_message(f'biz:{conn_id}', chat_id, 'assistant', reply, now=now)
                if self.storage.get_setting('secretary_notify') == '1':
                    self._notify_owner_business_event(chat_row, history_text, reply=reply)
                return

            try:
                self.tg.call('sendChatAction', {
                    'business_connection_id': conn_id,
                    'chat_id': chat_id,
                    'action': 'typing',
                })
            except Exception:
                pass

            contact_label = chat_row['display_name'] or (f"@{chat_row['username']}" if chat_row['username'] else 'Собеседник')
            note = self.storage.get_setting('secretary_status_note', '').strip()
            style_key = self.storage.get_setting('secretary_style', 'natural')
            if style_key not in sk.SECRETARY_STYLES:
                style_key = 'natural'
            _, style_inst = sk.SECRETARY_STYLES[style_key]
            model_key = self.secretary_model_key()
            spec = nv.resolve_model(model_key)
            if photo_id and not spec.vision:
                spec = next((m for m in nv.MODELS.values() if m.vision), spec)
            system_parts = [
                self.storage.get_setting('secretary_prompt'),
                f'Стиль общения: {style_inst}',
                model_identity_prompt(spec, secretary=True),
                f'Текущие дата и время: {local_time_str(now)}.',
                f'Имя собеседника: {contact_label}.',
            ]
            if note:
                system_parts.append(f'Актуальная заметка/статус от владельца (можно использовать в ответе): {note}')
            else:
                system_parts.append('Специальной заметки о расписании владельца сейчас нет.')

            faq_items = self.storage.list_memories('faq', self.owner_id, limit=20)
            if faq_items:
                system_parts.append('База знаний (FAQ и правила владельца):\n' + '\n'.join(f"- {m['content']}" for m in faq_items))

            contact_mems = self.storage.list_memories('contact', chat_id, limit=12)
            if contact_mems:
                system_parts.append('Заметки об этом собеседнике из прошлых диалогов:\n' + '\n'.join(f"- [{m['category']}] {m['content']}" for m in contact_mems))

            runtime = sk.ToolRuntime(
                mode='secretary',
                storage=self.storage,
                owner_id=self.owner_id,
                contact_chat_id=chat_id,
                contact_label=contact_label,
                clock=self.clock,
                enabled_skills=self._enabled_skills(),
            )
            if runtime.schemas():
                system_parts.append(
                    'У тебя есть инструменты (запись деталей о собеседнике, создание задачи/напоминания для владельца, пометка срочности, погода, курсы валют, калькулятор, поиск). '
                    'Вызывай их молча по мере необходимости.'
                )

            scope = f'biz:{conn_id}'
            history = self.storage.get_history(scope, chat_id, limit=16)
            user_content, history_text = self._build_user_content(combined_text, photo_id)
            messages = [{'role': 'system', 'content': '\n\n'.join(system_parts)}] + history + [{'role': 'user', 'content': user_content}]

            try:
                reply, _ = self._run_llm_with_tools(messages, model_key, runtime)
            except nv.NvidiaError as exc:
                LOG.warning('Secretary NVIDIA error (%s)', exc.code)
                if self.storage.get_setting('secretary_notify') == '1':
                    self._notify_owner_business_event(chat_row, crop(history_text, 300), reply=None, reason=nv.friendly_error(exc.code))
                return

            try:
                self.tg.send_text(chat_id, reply, business_connection_id=conn_id, format_markdown=True)
            except Exception as exc:
                LOG.warning('Failed to deliver Telegram Business reply (%s)', type(exc).__name__)
                return

            self.storage.append_message(scope, chat_id, 'user', history_text, now=now)
            self.storage.append_message(scope, chat_id, 'assistant', reply, now=now)
            if self.storage.get_setting('secretary_notify') == '1' or runtime.side_effects.get('urgency') in ('important', 'urgent'):
                self._notify_owner_business_event(
                    chat_row,
                    crop(history_text, 400),
                    reply=crop(reply, 500),
                    side_effects=runtime.side_effects,
                )

    def _notify_owner_business_event(self, chat_row, incoming_text, *, reply=None, reason=None, allow_action=False, side_effects=None):
        rid = chat_row['rowid']
        who = html.escape(chat_row['display_name'] or 'Собеседник')
        if chat_row.get('username'):
            who += f" (@{html.escape(chat_row['username'])})"
        effects = side_effects or {}
        urgency = effects.get('urgency', 'normal')
        badge = '🚨 <b>СРОЧНО</b> · ' if urgency == 'urgent' else ('⚡️ <b>Важно</b> · ' if urgency == 'important' else '')
        lines = [f'{badge}📩 <b>Входящее для секретаря:</b> {who}', f'<blockquote>{html.escape(incoming_text)}</blockquote>']
        if effects.get('short_summary'):
            lines.append(f"📝 <b>Суть:</b> {html.escape(effects['short_summary'])}")
        task = effects.get('task_created')
        if isinstance(task, dict):
            lines.append(f"⏰ <b>Задача в напоминания:</b> {html.escape(task.get('text', ''))} ({html.escape(task.get('due_msk', ''))})")
        elif task:
            lines.append(f"⏰ <b>Задача в напоминания:</b> {html.escape(str(task))}")
        if reply:
            lines.append(f'🤖 <b>Ответ секретаря:</b>\n{html.escape(reply)}')
        elif reason:
            lines.append(f'ℹ️ <i>Автоответ не отправлен ({html.escape(reason)}).</i>')
        first_btn = (
            {'text': '⭐ Разрешить чат', 'callback_data': f'bc:allow:{rid}'}
            if allow_action
            else {'text': '▶️ Возобновить' if not reply else '⏸ Пауза 30м', 'callback_data': f'bc:{"resume" if not reply else "pause"}:{rid}'}
        )
        buttons = {
            'inline_keyboard': [
                [
                    first_btn,
                    {'text': '🔇 Откл. чат', 'callback_data': f'bc:mute:{rid}'},
                    {'text': '🧹 Память', 'callback_data': f'bc:clear:{rid}'},
                ],
                [{'text': '🗑 Скрыть', 'callback_data': 'ui:dismiss'}],
            ]
        }
        try:
            self.send_owner_html('\n'.join(lines), buttons)
        except Exception as exc:
            LOG.warning('Failed to send owner business digest (%s)', type(exc).__name__)

    # ---------- Polling loop ----------

    def setup_commands(self):
        user_commands = [
            {'command': 'start', 'description': 'Главное меню и статус'},
            {'command': 'model', 'description': 'Выбрать модель ИИ'},
            {'command': 'skills', 'description': 'Скилы и способности ИИ'},
            {'command': 'memory', 'description': 'Долговременная память'},
            {'command': 'reminders', 'description': 'Активные напоминания'},
            {'command': 'img', 'description': 'Создать фото по промпту'},
            {'command': 'settings', 'description': 'Настройки чата'},
            {'command': 'reset', 'description': 'Начать новый диалог с ИИ'},
            {'command': 'status', 'description': 'Проверить статус'},
        ]
        owner_commands = user_commands + [
            {'command': 'secretary', 'description': 'Управление ИИ-секретарём'},
            {'command': 'note', 'description': 'Заметка/статус для секретаря'},
            {'command': 'chats', 'description': 'Список Telegram Business чатов'},
            {'command': 'access', 'description': 'Управление доступом'},
        ]
        self.tg.call(
            'setMyCommands',
            {'commands': user_commands, 'scope': {'type': 'all_private_chats'}},
            timeout=15,
        )
        try:
            self.tg.call(
                'setMyCommands',
                {'commands': owner_commands, 'scope': {'type': 'chat', 'chat_id': self.owner_id}},
                timeout=15,
            )
        except TelegramError as exc:
            LOG.warning('Could not set owner-scoped commands (%s)', exc.code)

    def run(self):
        heartbeat = data_root() / 'poll-heartbeat'
        heartbeat.unlink(missing_ok=True)
        while True:
            try:
                me = self.tg.call('getMe', timeout=15)
                self.setup_commands()
                LOG.info('Bot @%s ready; owner_id=%s', me.get('username'), self.owner_id)
                break
            except Exception as exc:
                LOG.warning('Telegram startup check failed (%s); retrying in 10s', type(exc).__name__)
                time.sleep(10)

        offset = int(self.storage.get_setting('offset', '0'))
        if self._reminder_thread is None or not self._reminder_thread.is_alive():
            self._reminder_thread = threading.Thread(target=self._reminder_loop, name='reminders', daemon=True)
            self._reminder_thread.start()
        allowed = [
            'message',
            'callback_query',
            'business_connection',
            'business_message',
            'edited_business_message',
            'deleted_business_messages',
        ]
        while True:
            try:
                heartbeat.touch()
                updates = self.tg.call(
                    'getUpdates',
                    {'offset': offset, 'timeout': 25, 'allowed_updates': allowed},
                    timeout=35,
                )
                for update in updates:
                    try:
                        self.handle(update)
                    except Exception as exc:
                        LOG.warning('Update processing failed (%s)', type(exc).__name__)
                    offset = update['update_id'] + 1
                    self.storage.set_setting('offset', str(offset))
            except Exception as exc:
                LOG.warning('Polling error (%s); retrying in 5s', type(exc).__name__)
                time.sleep(5)


def main():
    os.umask(0o077)
    load_env()
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true', help='Verify Telegram token and NVIDIA API without polling')
    args = parser.parse_args()

    if args.check:
        tg = TelegramClient()
        me = tg.call('getMe', timeout=15)
        health = nv.check_health()
        print('Bot: @' + str(me.get('username')))
        print('Business mode flag in getMe:', bool(me.get('can_connect_to_business')))
        print('NVIDIA models:', health['total_models'], '| default ready:', health['default_available'])
        return

    with process_lock(data_root() / '.lock'):
        bot = AssistantBot()
        try:
            bot.run()
        finally:
            bot.close()


if __name__ == '__main__':
    main()
