import unittest

import tg_api


class FakeTelegramClient(tg_api.TelegramClient):
    def __init__(self, fail_once_on_html=False, fail_network=False, not_modified=False, fail_batch_delete=False):
        super().__init__(token='123456:SECRET_TOKEN')
        self.calls = []
        self.fail_once_on_html = fail_once_on_html
        self.fail_network = fail_network
        self.not_modified = not_modified
        self.fail_batch_delete = fail_batch_delete

    def call(self, method, payload=None, *, photo=None, timeout=35):
        self.calls.append((method, payload))
        if self.fail_network:
            raise tg_api.TelegramError('network')
        if self.not_modified and method == 'editMessageText':
            raise tg_api.TelegramError('HTTP 400', status=400, description='Bad Request: message is not modified')
        if self.fail_batch_delete and method == 'deleteMessages':
            raise tg_api.TelegramError('HTTP 400', status=400, description='Bad Request: message to delete not found')
        if self.fail_once_on_html and method == 'sendMessage' and payload.get('parse_mode') == 'HTML':
            self.fail_once_on_html = False
            raise tg_api.TelegramError('HTTP 400', status=400, description='Bad Request: can\'t parse entities')
        return {'message_id': len(self.calls)}


class TgApiTests(unittest.TestCase):
    def test_markdown_to_html_escapes_unsafe_tags_and_preserves_code(self):
        raw = 'Привет **мир** <script>alert(1)</script> `x < y` и ```py\nprint("**no**")\n``` [сайт](https://example.com)'
        rendered = tg_api.markdown_to_telegram_html(raw)
        self.assertIn('<b>мир</b>', rendered)
        self.assertIn('&lt;script&gt;alert(1)&lt;/script&gt;', rendered)
        self.assertIn('<code>x &lt; y</code>', rendered)
        self.assertIn('<pre><code>print("**no**")</code></pre>', rendered)
        self.assertIn('<a href="https://example.com">сайт</a>', rendered)

    def test_split_text_respects_limit(self):
        text = ('Строка текста номер раз.\n\n' * 30).strip()
        chunks = tg_api.split_text(text, limit=120)
        self.assertGreater(len(chunks), 3)
        self.assertTrue(all(len(c) <= 120 for c in chunks))

    def test_send_text_passes_business_id_and_falls_back_on_http_400(self):
        client = FakeTelegramClient(fail_once_on_html=True)
        client.send_text(42, '**Ответ**', business_connection_id='bc_123', reply_to_message_id=9)
        self.assertEqual(len(client.calls), 2)
        self.assertEqual(client.calls[0][1]['parse_mode'], 'HTML')
        self.assertEqual(client.calls[0][1]['business_connection_id'], 'bc_123')
        self.assertNotIn('parse_mode', client.calls[1][1])
        self.assertEqual(client.calls[1][1]['text'], '**Ответ**')

    def test_send_text_does_not_retry_on_network_error(self):
        client = FakeTelegramClient(fail_network=True)
        with self.assertRaises(tg_api.TelegramError):
            client.send_text(42, 'Привет')
        self.assertEqual(len(client.calls), 1)

    def test_edit_text_ignores_not_modified_and_delete_messages_falls_back(self):
        client = FakeTelegramClient(not_modified=True, fail_batch_delete=True)
        res = client.edit_text(42, 7, 'То же самое')
        self.assertTrue(res.get('not_modified'))
        client.delete_messages(42, [10, 11, 10])
        methods = [m for m, _ in client.calls]
        self.assertIn('deleteMessages', methods)
        self.assertEqual(methods.count('deleteMessage'), 2)

    def test_build_multipart_and_send_photo(self):
        client = FakeTelegramClient()
        res = client.send_photo(42, b'\xff\xd8\xff\xe0DATA', mime='image/jpeg', caption='**Готово**')
        self.assertEqual(res['message_id'], 1)
        self.assertEqual(client.calls[0][0], 'sendPhoto')
        self.assertIn('<b>Готово</b>', client.calls[0][1]['caption'])
        body, ctype = tg_api.build_multipart({'chat_id': 42}, (b'IMG', 'image/png', 'pic.png'))
        self.assertIn('multipart/form-data; boundary=', ctype)
        self.assertIn(b'filename="pic.png"', body)
        self.assertIn(b'IMG', body)


if __name__ == '__main__':
    unittest.main()
