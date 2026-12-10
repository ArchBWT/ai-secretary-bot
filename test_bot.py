import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import bot as b
import image_client as img
import nvidia_client as nv
from storage import Storage
import tg_api


OWNER = 438711168
STRANGER = 999000111
CONTACT = 777111222


class StubTelegram(tg_api.TelegramClient):
    def __init__(self):
        super().__init__(token='test:token')
        self.calls = []
        self.photos = []
        self.files = {}
        self.business_connections = {}

    def call(self, method, payload=None, *, photo=None, timeout=35):
        self.calls.append((method, payload or {}))
        if photo is not None:
            self.photos.append((method, payload or {}, photo))
        if method == 'getBusinessConnection':
            cid = (payload or {}).get('business_connection_id')
            if cid in self.business_connections:
                return self.business_connections[cid]
            raise tg_api.TelegramError('HTTP 400', status=400)
        return {'message_id': len(self.calls)}

    def download_file(self, file_id, *, max_bytes=3_000_000, timeout=30):
        if file_id in self.files:
            return self.files[file_id]
        raise tg_api.TelegramError('HTTP 404', status=404)


class BotTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.storage = Storage(Path(self.tmp.name) / 'state.sqlite3')
        self.tg = StubTelegram()
        self.now = 1_800_000_000.0
        self.llm_calls = []

        def fake_llm(messages, model_key):
            self.llm_calls.append((messages, model_key))
            sys_text = messages[0].get('content', '')
            if 'prompt' in sys_text and 'action' in sys_text:
                return (
                    '{"action":"generate_image","analysis_ru":"На фото машина на улице.","image_prompt":"Futuristic black car on neon street","caption_ru":"Неоновая машина будущего"}',
                    nv.resolve_model(model_key),
                )
            return 'Готовый ответ ИИ.', nv.resolve_model(model_key)

        self.image_calls = []

        def fake_image(prompt):
            self.image_calls.append(prompt)
            return b'\xff\xd8\xff\xe0FAKEJPEG' * 40, 'image/jpeg'

        self.app = b.AssistantBot(
            storage=self.storage,
            tg=self.tg,
            owner_id=OWNER,
            extra_allowed=set(),
            llm_fn=fake_llm,
            image_fn=fake_image,
            clock=lambda: self.now,
            coalesce_seconds=0.0,
            async_workers=False,
        )
        self.addCleanup(self.app.close)

    def sent_to(self, chat_id, *, method='sendMessage'):
        return [p for m, p in self.tg.calls if m == method and p.get('chat_id') == chat_id]

    def msg_update(self, uid, text='', *, photo=None, voice=None, message_id=10):
        msg = {
            'message_id': message_id,
            'from': {'id': uid, 'is_bot': False, 'first_name': 'Test', 'username': f'user{uid}'},
            'chat': {'id': uid, 'type': 'private'},
            'date': int(self.now),
        }
        if text:
            msg['text'] = text
        if photo:
            msg['photo'] = photo
        if voice:
            msg['voice'] = voice
        return {'update_id': 1, 'message': msg}

    def cb_update(self, uid, data, cb_id='cb1'):
        return {
            'update_id': 2,
            'callback_query': {
                'id': cb_id,
                'from': {'id': uid, 'is_bot': False, 'first_name': 'Test'},
                'message': {'message_id': 5, 'chat': {'id': uid, 'type': 'private'}},
                'data': data,
            },
        }

    def biz_conn_update(self, user_id=OWNER, conn_id='bc_long_connection_id_0123456789', enabled=True, can_reply=True, can_read=True):
        return {
            'update_id': 3,
            'business_connection': {
                'id': conn_id,
                'user': {'id': user_id, 'is_bot': False, 'first_name': 'Owner'},
                'user_chat_id': user_id,
                'date': int(self.now),
                'is_enabled': enabled,
                'rights': {'can_reply': can_reply, 'can_read_messages': can_read},
            },
        }

    def biz_msg_update(self, from_id, text='', *, chat_id=CONTACT, conn_id='bc_long_connection_id_0123456789', sender_bot=None, photo=None, voice=None, msg_id=101):
        msg = {
            'message_id': msg_id,
            'business_connection_id': conn_id,
            'from': {'id': from_id, 'is_bot': False, 'first_name': 'Иван' if from_id == CONTACT else 'Owner', 'username': 'ivan' if from_id == CONTACT else 'b2why'},
            'chat': {'id': chat_id, 'type': 'private', 'first_name': 'Иван', 'username': 'ivan'},
            'date': int(self.now),
        }
        if text:
            msg['text'] = text
        if sender_bot:
            msg['sender_business_bot'] = sender_bot
        if photo:
            msg['photo'] = photo
        if voice:
            msg['voice'] = voice
        return {'update_id': 4, 'business_message': msg}

    def test_access_control_and_owner_approval_flow(self):
        # Stranger sends free text -> blocked, no LLM call
        self.app.handle(self.msg_update(STRANGER, 'Привет ИИ'))
        self.assertEqual(len(self.llm_calls), 0)
        self.assertTrue(any('@b2why' in p['text'] for p in self.sent_to(STRANGER)))
        # Stranger sends /start -> owner gets approval card once
        self.app.handle(self.msg_update(STRANGER, '/start'))
        self.assertTrue(any('За доступом обращайтесь к @b2why' in p['text'] for p in self.sent_to(STRANGER)))
        self.app.handle(self.msg_update(STRANGER, '/start'))
        owner_cards = [p for p in self.sent_to(OWNER) if 'Запрос доступа' in p['text']]
        self.assertEqual(len(owner_cards), 1)
        allow_cb = owner_cards[0]['reply_markup']['inline_keyboard'][0][0]['callback_data']

        # Stranger cannot approve themselves
        self.app.handle(self.cb_update(STRANGER, allow_cb))
        self.assertFalse(self.app.is_allowed(STRANGER))

        # Owner approves stranger
        self.app.handle(self.cb_update(OWNER, allow_cb))
        self.assertTrue(self.app.is_allowed(STRANGER))

        # Approved user can chat with AI and pick any model in settings without affecting owner's model
        self.app.handle(self.msg_update(STRANGER, 'Что такое Python?'))
        self.assertEqual(len(self.llm_calls), 1)
        self.app.handle(self.msg_update(STRANGER, b.BTN_SETTINGS, message_id=19))
        user_settings_msgs = [p for m, p in self.tg.calls if m == 'sendMessage' and p.get('chat_id') == STRANGER and 'Настройки личного ИИ-чата' in p['text']]
        self.assertEqual(len(user_settings_msgs), 1)
        self.assertTrue(any(btn['callback_data'] == 'ui:models' for row in user_settings_msgs[0]['reply_markup']['inline_keyboard'] for btn in row))
        self.app.handle(self.cb_update(STRANGER, 'ui:models'))
        model_edit = [p for m, p in self.tg.calls if m == 'editMessageText' and p.get('chat_id') == STRANGER][-1]
        model_cbs = [btn['callback_data'] for row in model_edit['reply_markup']['inline_keyboard'] for btn in row]
        self.assertTrue({'model:super_vl', 'model:ultra', 'model:lightning'}.issubset(set(model_cbs)))
        self.app.handle(self.cb_update(STRANGER, 'model:lightning'))
        self.app.handle(self.msg_update(STRANGER, 'Быстрый вопрос'))
        self.assertEqual(self.llm_calls[-1][1], 'lightning')
        self.assertEqual(self.app.user_model_key(OWNER), 'super_vl')

        # Approved user still cannot toggle owner's secretary
        self.app.handle(self.cb_update(STRANGER, 'sec:toggle'))
        self.assertEqual(self.storage.get_setting('secretary_enabled'), '1')

        # Slash command menu and reply keyboard for users hide owner-only functions
        self.app.setup_commands()
        cmd_calls = [p for m, p in self.tg.calls if m == 'setMyCommands']
        public_scope = [c for c in cmd_calls if c['scope'] == {'type': 'all_private_chats'}][-1]
        owner_scope = [c for c in cmd_calls if c['scope'] == {'type': 'chat', 'chat_id': OWNER}][-1]
        public_names = {c['command'] for c in public_scope['commands']}
        owner_names = {c['command'] for c in owner_scope['commands']}
        self.assertTrue({'secretary', 'note', 'chats', 'access'}.isdisjoint(public_names))
        self.assertTrue({'secretary', 'note', 'chats', 'access'}.issubset(owner_names))
        user_btns = {btn['text'] for row in b.USER_MENU['keyboard'] for btn in row}
        self.assertTrue({b.BTN_SECRETARY, b.BTN_NOTE, b.BTN_CHATS, b.BTN_ACCESS}.isdisjoint(user_btns))

    def test_direct_chat_history_photo_and_reset(self):
        self.tg.files['file_photo_1'] = (b'\xff\xd8\xff\xe0fakejpeg', 'image/jpeg')
        self.app.handle(self.msg_update(OWNER, 'Посмотри картинку', photo=[{'file_id': 'file_photo_1', 'width': 100, 'file_size': 500}]))
        self.assertEqual(len(self.llm_calls), 1)
        user_msg = self.llm_calls[0][0][-1]
        self.assertIsInstance(user_msg['content'], list)
        self.assertEqual(user_msg['content'][1]['type'], 'image_url')

        # Second turn includes prior turn in history
        self.app.handle(self.msg_update(OWNER, 'А подробнее?'))
        self.assertEqual(len(self.llm_calls), 2)
        self.assertEqual(len(self.llm_calls[1][0]), 4)  # system + prior user + prior assistant + current user

        # Reset clears history
        self.app.handle(self.msg_update(OWNER, '/reset'))
        self.app.handle(self.msg_update(OWNER, 'Новый вопрос'))
        self.assertEqual(len(self.llm_calls[2][0]), 2)  # system + current user

    def test_unauthorized_business_connection_is_ignored(self):
        self.app.handle(self.biz_conn_update(user_id=STRANGER, conn_id='evil_conn'))
        self.assertIsNone(self.storage.get_business_connection('evil_conn'))
        self.app.handle(self.biz_msg_update(CONTACT, 'Привет', conn_id='evil_conn'))
        self.assertEqual(len(self.llm_calls), 0)

    def test_business_secretary_replies_reads_notifies_and_respects_owner_pause(self):
        self.app.handle(self.biz_conn_update())
        self.app.handle(self.msg_update(OWNER, '/note На встрече до 18:00'))

        # Incoming contact message -> readBusinessMessage + typing + LLM with note + business reply + owner digest
        self.app.handle(self.biz_msg_update(CONTACT, 'Добрый день! Удобно созвониться в 15:00?'))
        self.assertEqual(len(self.llm_calls), 1)
        sys_prompt = self.llm_calls[0][0][0]['content']
        self.assertIn('На встрече до 18:00', sys_prompt)
        self.assertIn('Иван', sys_prompt)

        read_calls = [p for m, p in self.tg.calls if m == 'readBusinessMessage']
        self.assertEqual(len(read_calls), 1)
        self.assertEqual(read_calls[0]['business_connection_id'], 'bc_long_connection_id_0123456789')

        biz_replies = [p for p in self.sent_to(CONTACT) if p.get('business_connection_id')]
        self.assertEqual(len(biz_replies), 1)
        self.assertEqual(biz_replies[0]['text'], 'Готовый ответ ИИ.')

        owner_digests = [p for p in self.sent_to(OWNER) if 'Входящее для секретаря' in p['text']]
        self.assertEqual(len(owner_digests), 1)
        # Verify callback_data stays well within Telegram's 64-byte limit
        for btn in owner_digests[0]['reply_markup']['inline_keyboard'][0]:
            self.assertLessEqual(len(btn['callback_data'].encode('utf-8')), 64)

        # Bot's own outgoing echo must be ignored
        self.app.handle(self.biz_msg_update(OWNER, 'Готовый ответ ИИ.', sender_bot={'id': 555, 'is_bot': True}))
        self.assertEqual(len(self.llm_calls), 1)

        # Owner replies manually in that chat -> auto-pauses secretary for 30 minutes
        self.app.handle(self.biz_msg_update(OWNER, 'Сам отвечу: давай в 19:00'))
        self.app.handle(self.biz_msg_update(CONTACT, 'Хорошо, договорились на 19:00!'))
        self.assertEqual(len(self.llm_calls), 1)  # Did NOT auto-reply while paused!

        # Resuming via owner button restores secretary and preserves paused message context
        resume_cb = [p for p in self.sent_to(OWNER) if 'секретарь на паузе' in p['text']][0]['reply_markup']['inline_keyboard'][0][0]['callback_data']
        self.app.handle(self.cb_update(OWNER, resume_cb))
        self.app.handle(self.biz_msg_update(CONTACT, 'Ещё вопрос: адрес офиса?'))
        self.assertEqual(len(self.llm_calls), 2)
        history_texts = [m['content'] for m in self.llm_calls[1][0]]
        self.assertTrue(any('[Владелец написал лично]' in t for t in history_texts))
        self.assertTrue(any('договорились на 19:00' in t for t in history_texts))

    def test_business_voice_without_text_sends_polite_fallback(self):
        self.app.handle(self.biz_conn_update())
        self.app.handle(self.biz_msg_update(CONTACT, voice={'file_id': 'v1', 'duration': 5}))
        self.assertEqual(len(self.llm_calls), 0)
        biz_replies = [p for p in self.sent_to(CONTACT) if p.get('business_connection_id')]
        self.assertEqual(len(biz_replies), 1)
        self.assertIn('текстом', biz_replies[0]['text'])

    def test_lazy_get_business_connection_and_burst_coalescing(self):
        self.tg.business_connections['bc_lazy'] = {
            'id': 'bc_lazy',
            'user': {'id': OWNER},
            'user_chat_id': OWNER,
            'is_enabled': True,
            'rights': {'can_reply': True, 'can_read_messages': True},
        }
        burst_app = b.AssistantBot(
            storage=self.storage,
            tg=self.tg,
            owner_id=OWNER,
            extra_allowed=set(),
            llm_fn=lambda msgs, mk: ('Склеенный ответ', nv.resolve_model(mk)),
            clock=lambda: self.now,
            coalesce_seconds=0.05,
            async_workers=True,
        )
        self.addCleanup(burst_app.close)

        burst_app.handle(self.biz_msg_update(CONTACT, 'Привет!', conn_id='bc_lazy', msg_id=201))
        burst_app.handle(self.biz_msg_update(CONTACT, 'Есть вопрос по заказу', conn_id='bc_lazy', msg_id=202))
        deadline = time.time() + 2.0
        while time.time() < deadline:
            if any(p.get('business_connection_id') == 'bc_lazy' for p in self.sent_to(CONTACT)):
                break
            time.sleep(0.02)
        replies = [p for p in self.sent_to(CONTACT) if p.get('business_connection_id') == 'bc_lazy']
        self.assertEqual(len(replies), 1)
        self.assertEqual(replies[0]['text'], 'Склеенный ответ')

    def test_whitelist_mode_model_switch_and_prompt_edit(self):
        self.app.handle(self.biz_conn_update())
        # Switch to whitelist mode
        self.app.handle(self.cb_update(OWNER, 'sec:filter'))
        self.assertEqual(self.storage.get_setting('secretary_filter_mode'), 'whitelist')

        # Incoming message from non-whitelisted contact does NOT trigger LLM reply
        self.app.handle(self.biz_msg_update(CONTACT, 'Вы на месте?'))
        self.assertEqual(len(self.llm_calls), 0)
        notices = [p for p in self.sent_to(OWNER) if 'не в белом списке' in p['text']]
        self.assertEqual(len(notices), 1)
        allow_cb = notices[0]['reply_markup']['inline_keyboard'][0][0]['callback_data']
        self.assertTrue(allow_cb.startswith('bc:allow:'))

        # Owner allows chat -> subsequent message gets answered
        self.app.handle(self.cb_update(OWNER, allow_cb))
        self.app.handle(self.biz_msg_update(CONTACT, 'Уточню вопрос по договору'))
        self.assertEqual(len(self.llm_calls), 1)

        # Switch model and edit direct chat prompt
        self.app.handle(self.cb_update(OWNER, 'model:ultra'))
        self.assertEqual(self.storage.get_setting('model_key'), 'ultra')
        self.app.handle(self.cb_update(OWNER, 'sec:prompt_chat'))
        self.app.handle(self.msg_update(OWNER, 'Отвечай максимально кратко.'))
        self.app.handle(self.msg_update(OWNER, 'Привет!'))
        self.assertEqual(self.llm_calls[1][1], 'ultra')
        self.assertIn('Отвечай максимально кратко.', self.llm_calls[1][0][0]['content'])

    def test_status_displays_public_talarc_model_id(self):
        orig_health = nv.check_health
        nv.check_health = lambda: {'total_models': 32, 'default_available': True}
        self.addCleanup(setattr, nv, 'check_health', orig_health)
        self.app.handle(self.cb_update(OWNER, 'sys:status'))
        edited_msgs = [p['text'] for m, p in self.tg.calls if m == 'editMessageText' and p.get('chat_id') == OWNER]
        self.assertEqual(len(edited_msgs), 1)
        self.assertIn('TalArc 1.0 Ultra SI', edited_msgs[0])
        self.assertIn('(<code>talarc/superintelegents-1.0</code>)', edited_msgs[0])
        self.assertIn('Статус API:', edited_msgs[0])
        self.assertNotIn('nvidia', edited_msgs[0].lower())
        self.assertNotIn('nemotron', edited_msgs[0].lower())

    def test_direct_prompt_includes_talarc_identity_and_params(self):
        self.app.handle(self.msg_update(OWNER, 'Какая ты модель?'))
        sys_prompt = self.llm_calls[0][0][0]['content']
        self.assertIn('TalArc 1.0 Ultra SI', sys_prompt)
        self.assertIn('ускорителях NVIDIA', sys_prompt)
        self.assertIn('120 млрд параметров', sys_prompt)

    def test_single_window_menus_and_rolling_chat_cleanup(self):
        # Opening /model deletes user's /model command; switching model edits in-place; opening /settings deletes old /model card
        self.app.handle(self.msg_update(OWNER, '/model', message_id=101))
        self.assertTrue(any(m == 'deleteMessage' and p['message_id'] == 101 for m, p in self.tg.calls))
        model_card_id = [p for m, p in self.tg.calls if m == 'sendMessage' and 'Выбор модели' in p['text']][-1]
        self.app.handle(self.cb_update(OWNER, 'model:ultra'))
        self.assertTrue(any(m == 'editMessageText' and p['message_id'] == 5 for m, p in self.tg.calls))
        self.app.handle(self.msg_update(OWNER, '/settings', message_id=102))
        self.assertTrue(any(m == 'deleteMessage' and p['message_id'] == 102 for m, p in self.tg.calls))
        self.assertTrue(any(m in ('deleteMessage', 'deleteMessages') for m, _ in self.tg.calls))
        self.assertIsNotNone(model_card_id)

        # Send 4 direct chat turns (default visible turns = 3) -> turn 1 messages get deleted cleanly while LLM keeps history
        for idx in range(1, 5):
            self.app.handle(self.msg_update(OWNER, f'Вопрос {idx}', message_id=200 + idx))
        deleted_batches = [p['message_ids'] for m, p in self.tg.calls if m == 'deleteMessages']
        self.assertTrue(any(201 in batch for batch in deleted_batches))
        # Turn 4 still has previous turns in LLM history
        self.assertEqual(len(self.llm_calls[-1][0]), 8)  # system + 3 prior pairs + current user

        # /reset deletes remaining visible turns and starts fresh
        self.app.handle(self.msg_update(OWNER, '/reset', message_id=299))
        all_deleted = {mid for m, p in self.tg.calls if m == 'deleteMessages' for mid in p['message_ids']}
        self.assertTrue({202, 203, 204}.issubset(all_deleted))
        self.app.handle(self.msg_update(OWNER, 'После сброса', message_id=300))
        self.assertEqual(len(self.llm_calls[-1][0]), 2)  # system + current user only

    def test_text_to_image_and_photo_to_image_generation(self):
        # 1. Natural language text-to-image request
        self.app.handle(self.msg_update(OWNER, 'Нарисуй футуристичную машину', message_id=401))
        self.assertEqual(len(self.image_calls), 1)
        self.assertEqual(len(self.tg.photos), 1)
        self.assertEqual(self.tg.photos[0][0], 'sendPhoto')
        self.assertIn('Неоновая машина будущего', self.tg.photos[0][1]['caption'])

        # 2. Photo + prompt: analyzes uploaded photo via Vision and generates a new photo
        self.tg.files['src_photo_9'] = (b'\xff\xd8\xff\xe0SRCIMG', 'image/jpeg')
        update = self.msg_update(OWNER, '', photo=[{'file_id': 'src_photo_9', 'width': 400, 'file_size': 1200}], message_id=402)
        update['message']['caption'] = 'Проанализируй и сделай на основе этого фото вариант в стиле киберпанка'
        self.app.handle(update)
        self.assertEqual(len(self.image_calls), 2)
        self.assertEqual(len(self.tg.photos), 2)
        self.assertIn('На фото машина на улице.', self.tg.photos[1][1]['caption'])

        # 3. /img command flow -> send photo without caption -> send prompt
        self.assertNotIn('Создать фото', str(b.OWNER_MENU))
        self.assertNotIn('Создать фото', str(b.USER_MENU))
        self.app.handle(self.msg_update(OWNER, '/img', message_id=403))
        self.app.handle(self.msg_update(OWNER, '', photo=[{'file_id': 'src_photo_9', 'width': 400, 'file_size': 1200}], message_id=404))
        self.app.handle(self.msg_update(OWNER, 'Сделай зимний вариант', message_id=405))
        self.assertEqual(len(self.image_calls), 3)
        self.assertEqual(len(self.tg.photos), 3)

    def test_photo_with_short_caption_triggers_img2img_with_source_bytes(self):
        captured = {}

        def fake_gen(prompt, **kwargs):
            captured['prompt'] = prompt
            captured.update(kwargs)
            return b'\xff\xd8\xff\xe0OUTJPEG' * 20, 'image/jpeg'

        app_real_img = b.AssistantBot(
            storage=self.storage,
            tg=self.tg,
            owner_id=OWNER,
            extra_allowed=set(),
            llm_fn=self.app.llm_fn,
            image_fn=None,
            clock=lambda: self.now,
            coalesce_seconds=0.0,
            async_workers=False,
        )
        self.addCleanup(app_real_img.close)
        self.tg.files['photo_short_cap'] = (b'\xff\xd8\xff\xe0REALSRC', 'image/jpeg')
        update = self.msg_update(OWNER, '', photo=[{'file_id': 'photo_short_cap', 'width': 400, 'file_size': 1200}], message_id=501)
        update['message']['caption'] = 'В стиле киберпанка'
        with patch.object(img, 'generate_image', side_effect=fake_gen):
            app_real_img.handle(update)
        self.assertEqual(captured['source_bytes'], b'\xff\xd8\xff\xe0REALSRC')
        self.assertEqual(captured['source_mime'], 'image/jpeg')
        self.assertEqual(len(self.tg.photos), 1)

    def test_legacy_prompt_migration_preserves_custom_and_upgrades_defaults(self):
        from storage import DEFAULT_CHAT_PROMPT, DEFAULT_SECRETARY_PROMPT, LEGACY_CHAT_PROMPT, LEGACY_SECRETARY_PROMPT

        db_path = Path(self.tmp.name) / 'legacy.sqlite3'
        st1 = Storage(db_path)
        st1.set_setting('chat_prompt', LEGACY_CHAT_PROMPT)
        st1.set_setting('secretary_prompt', 'Мой кастомный промпт секретаря')

        st2 = Storage(db_path)
        self.assertEqual(st2.get_setting('chat_prompt'), DEFAULT_CHAT_PROMPT)
        self.assertEqual(st2.get_setting('secretary_prompt'), 'Мой кастомный промпт секретаря')

        st2.set_setting('secretary_prompt', LEGACY_SECRETARY_PROMPT)
        st3 = Storage(db_path)
        self.assertEqual(st3.get_setting('secretary_prompt'), DEFAULT_SECRETARY_PROMPT)

    def test_secretary_notification_clarity_style_and_faq_ui(self):
        self.app.handle(self.msg_update(OWNER, '/secretary', message_id=601))
        first_msg = self.sent_to(OWNER)[-1]
        self.assertIn('🟢 ВКЛЮЧЕНЫ', first_msg['text'])
        self.assertIn('🔕 Выключить уведомления', str(first_msg['reply_markup']))

        self.app.handle(self.cb_update(OWNER, 'sec:notify'))
        edited = [p for m, p in self.tg.calls if m == 'editMessageText'][-1]
        self.assertIn('ВЫКЛЮЧЕНЫ', edited['text'])
        self.assertIn('🔔 Включить уведомления', str(edited['reply_markup']))

        # Cycle style
        self.app.handle(self.cb_update(OWNER, 'sec:style'))
        self.assertEqual(self.storage.get_setting('secretary_style'), 'business')

        # Add & delete FAQ entry
        self.app.handle(self.cb_update(OWNER, 'sec:faq_add'))
        self.app.handle(self.msg_update(OWNER, 'Консультация стоит 5000 руб.', message_id=602))
        faqs = self.storage.list_memories('faq', OWNER)
        self.assertEqual(len(faqs), 1)
        self.assertIn('5000 руб.', faqs[0]['content'])
        self.app.handle(self.cb_update(OWNER, f"faq:del:{faqs[0]['id']}"))
        self.assertEqual(len(self.storage.list_memories('faq', OWNER)), 0)

    def test_skills_memory_reminders_and_document_reading(self):
        # Toggle skill
        self.app.handle(self.msg_update(OWNER, '/skills', message_id=701))
        self.app.handle(self.cb_update(OWNER, 'skill:toggle:web_search'))
        self.assertEqual(self.storage.get_setting('skill_web_search'), '0')

        # Tool loop + reminder creation + delivery + snooze
        tool_round = {'n': 0}

        def tool_llm(messages, model_key, tools=None):
            tool_round['n'] += 1
            if tool_round['n'] == 1:
                self.assertTrue(tools)
                return {
                    'content': '',
                    'tool_calls': [
                        {'id': 'c1', 'type': 'function', 'function': {'name': 'save_memory', 'arguments': '{"content":"Предпочитает короткие ответы"}'}},
                        {'id': 'c2', 'type': 'function', 'function': {'name': 'create_reminder', 'arguments': '{"text":"Оплатить счёт","delay_minutes":10}'}},
                    ],
                }, nv.resolve_model(model_key)
            self.assertEqual(messages[-1]['role'], 'tool')
            return 'Запомнил и поставил напоминание через 10 минут.', nv.resolve_model(model_key)

        bot_tools = b.AssistantBot(
            storage=self.storage,
            tg=self.tg,
            owner_id=OWNER,
            extra_allowed=set(),
            llm_fn=tool_llm,
            clock=lambda: self.now,
            coalesce_seconds=0.0,
            async_workers=False,
        )
        self.addCleanup(bot_tools.close)
        bot_tools.handle(self.msg_update(OWNER, 'Запомни что люблю короткие ответы и напомни через 10 минут оплатить счёт', message_id=702))
        self.assertEqual(self.storage.list_memories('user', OWNER)[0]['content'], 'Предпочитает короткие ответы')
        rems = self.storage.list_reminders(OWNER)
        self.assertEqual(len(rems), 1)
        self.assertEqual(bot_tools.process_due_reminders(now=self.now + 700), 1)
        bot_tools.handle(self.cb_update(OWNER, f"rem:snooze:{rems[0]['id']}:15"))
        self.assertEqual(self.storage.get_reminder(rems[0]['id'])['status'], 'pending')

        # Document reading
        self.tg.files['doc_1'] = ('server: vicenet\nport: 8443\n'.encode('utf-8'), 'text/plain')
        doc_upd = {
            'update_id': 9,
            'message': {
                'message_id': 703,
                'from': {'id': OWNER, 'is_bot': False, 'first_name': 'Owner'},
                'chat': {'id': OWNER, 'type': 'private'},
                'date': int(self.now),
                'document': {'file_id': 'doc_1', 'file_name': 'config.yaml'},
                'caption': 'Какой порт указан?',
            },
        }
        self.app.handle(doc_upd)
        self.assertIn('port: 8443', self.llm_calls[-1][0][-1]['content'])
        self.assertIn('Какой порт указан?', self.llm_calls[-1][0][-1]['content'])

    def test_separate_secretary_and_direct_chat_models(self):
        self.app.handle(self.cb_update(OWNER, 'model:lightning'))
        self.app.handle(self.cb_update(OWNER, 'sec:model:ultra'))
        self.assertEqual(self.app.user_model_key(OWNER), 'lightning')
        self.assertEqual(self.app.secretary_model_key(), 'ultra')

        self.app.handle(self.msg_update(OWNER, 'Привет в личке', message_id=801))
        self.assertEqual(self.llm_calls[-1][1], 'lightning')

        self.app.handle(self.biz_conn_update())
        self.app.handle(self.biz_msg_update(CONTACT, 'Здравствуйте, вопрос по работе'))
        self.assertEqual(self.llm_calls[-1][1], 'ultra')

        # Owner sees secretary model button in /secretary, /settings, and /model
        self.app.handle(self.msg_update(OWNER, '/secretary', message_id=802))
        self.assertIn('sec:models', str(self.sent_to(OWNER)[-1]['reply_markup']))
        self.app.handle(self.msg_update(OWNER, '/settings', message_id=803))
        self.assertIn('sec:models', str(self.sent_to(OWNER)[-1]['reply_markup']))
        self.app.handle(self.msg_update(OWNER, '/model', message_id=804))
        self.assertIn('sec:models', str(self.sent_to(OWNER)[-1]['reply_markup']))

        # Approved regular user does NOT see secretary model button and cannot change it
        self.app.handle(self.msg_update(STRANGER, '/start', message_id=805))
        allow_cb = self.sent_to(OWNER)[-1]['reply_markup']['inline_keyboard'][0][0]['callback_data']
        self.app.handle(self.cb_update(OWNER, allow_cb))
        self.app.handle(self.msg_update(STRANGER, '/settings', message_id=806))
        self.assertNotIn('sec:models', str(self.sent_to(STRANGER)[-1]['reply_markup']))
        self.app.handle(self.msg_update(STRANGER, '/model', message_id=807))
        self.assertNotIn('sec:models', str(self.sent_to(STRANGER)[-1]['reply_markup']))
        self.app.handle(self.cb_update(STRANGER, 'sec:model:lightning'))
        self.assertEqual(self.app.secretary_model_key(), 'ultra')


if __name__ == '__main__':
    unittest.main()
