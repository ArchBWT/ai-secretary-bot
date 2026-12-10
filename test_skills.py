import json
import socket
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import skills as sk
from storage import Storage


class SkillsUnitTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.storage = Storage(Path(self.tmp.name) / 'state.sqlite3')

    def test_safe_calculate(self):
        self.assertEqual(sk.safe_calculate('(1250 * 1.2) + sqrt(144)')['result'], 1512)
        self.assertIn('error', sk.safe_calculate('__import__("os").system("id")'))
        self.assertIn('error', sk.safe_calculate('2 ** 5000'))
        self.assertIn('error', sk.safe_calculate('10 / 0'))

    def test_extract_document_text(self):
        text, truncated = sk.extract_document_text('Привет\nСтрока 2'.encode('utf-8'), 'notes.txt')
        self.assertFalse(truncated)
        self.assertIn('Привет', text)

        with self.assertRaises(ValueError):
            sk.extract_document_text(b'\x89PNG\r\n\x1a\n\x00\x00\x00', 'image.png')
        with self.assertRaises(ValueError):
            sk.extract_document_text(b'\x00\x01\x02', 'dump.txt')

        long_text, long_trunc = sk.extract_document_text(('x' * 500).encode('utf-8'), 'big.txt', max_chars=100)
        self.assertTrue(long_trunc)
        self.assertEqual(len(long_text), 100)

    def test_validate_public_url_blocks_private_and_local(self):
        with self.assertRaises(ValueError):
            sk._validate_public_url('file:///etc/passwd')
        with self.assertRaises(ValueError):
            sk._validate_public_url('http://127.0.0.1:8080/admin')
        with patch('skills.socket.getaddrinfo', return_value=[(socket.AF_INET, socket.SOCK_STREAM, 6, '', ('192.168.1.5', 80))]):
            with self.assertRaises(ValueError):
                sk._validate_public_url('https://internal.local/secret')
        with patch('skills.socket.getaddrinfo', return_value=[(socket.AF_INET, socket.SOCK_STREAM, 6, '', ('93.184.216.34', 443))]):
            self.assertEqual(sk._validate_public_url('https://example.com/page'), 'https://example.com/page')

    def test_web_search_and_fetch_webpage(self):
        def fake_http(url, *, headers=None, timeout=12, max_bytes=500_000):
            if 'api.duckduckgo.com' in url:
                return json.dumps({
                    'AbstractText': 'Python 3.13 вышел с улучшениями.',
                    'AbstractURL': 'https://python.org',
                    'RelatedTopics': [],
                }).encode('utf-8'), 'application/json'
            if 'news.google.com' in url:
                return (
                    '<rss><channel><item><title>Новость дня — Источник</title>'
                    '<link>https://news.example/1</link><pubDate>Mon, 01 Jan 2026 10:00:00 GMT</pubDate>'
                    '</item></channel></rss>'
                ).encode('utf-8'), 'application/xml'
            if 'wikipedia.org' in url:
                return json.dumps({'query': {'search': []}}).encode('utf-8'), 'application/json'
            return b'<html><head><title>Title</title><style>.x{}</style></head><body><script>evil()</script><h1>Title</h1><p>Useful paragraph text.</p></body></html>', 'text/html'

        search_res = sk.web_search('Python 3.13', http_fn=fake_http)
        self.assertIn('Python 3.13', search_res['instant'])
        self.assertEqual(len(search_res['news']), 1)

        with patch('skills._validate_public_url', side_effect=lambda u: u):
            page_res = sk.fetch_webpage('https://example.com/article', http_fn=fake_http)
        self.assertEqual(page_res['title'], 'Title')
        self.assertIn('Useful paragraph text.', page_res['text'])
        self.assertNotIn('evil()', page_res['text'])

    def test_weather_and_rates(self):
        def fake_http(url, *, headers=None, timeout=12, max_bytes=500_000):
            if 'geocoding-api.open-meteo.com' in url:
                return json.dumps({
                    'results': [{'name': 'Москва', 'country': 'Россия', 'latitude': 55.75, 'longitude': 37.61, 'timezone': 'Europe/Moscow'}]
                }).encode('utf-8'), 'application/json'
            if 'api.open-meteo.com' in url:
                return json.dumps({
                    'current': {
                        'temperature_2m': 14.2,
                        'apparent_temperature': 12.0,
                        'relative_humidity_2m': 60,
                        'wind_speed_10m': 11.5,
                        'weather_code': 2,
                    },
                    'daily': {
                        'time': ['2026-04-01'],
                        'temperature_2m_max': [16.0],
                        'temperature_2m_min': [8.0],
                        'precipitation_probability_max': [10],
                        'weather_code': [2],
                    },
                }).encode('utf-8'), 'application/json'
            if 'open.er-api.com' in url:
                return json.dumps({'rates': {'RUB': 88.5, 'EUR': 0.92, 'USD': 1.0}}).encode('utf-8'), 'application/json'
            if 'api.coingecko.com' in url:
                return json.dumps({'bitcoin': {'usd': 70500, 'rub': 6200000}}).encode('utf-8'), 'application/json'
            return b'{}', 'application/json'

        weather = sk.get_weather('Москва', http_fn=fake_http)
        self.assertEqual(weather['city'], 'Москва')
        self.assertEqual(weather['temp_c'], 14.2)

        rates = sk.get_rates(1, 'USD', 'RUB', http_fn=fake_http)
        self.assertEqual(rates['converted'], 88.5)
        crypto = sk.get_rates(1, 'BTC', 'USD', http_fn=fake_http)
        self.assertEqual(crypto['converted'], 70500.0)

    def test_tool_runtime_direct_and_secretary(self):
        now = 1_800_000_000.0
        direct_rt = sk.ToolRuntime(
            mode='direct',
            storage=self.storage,
            owner_id=100,
            uid=200,
            clock=lambda: now,
            enabled_skills=set(sk.SKILL_SPECS),
        )
        names = {s['function']['name'] for s in direct_rt.schemas()}
        self.assertIn('web_search', names)
        self.assertIn('save_memory', names)
        self.assertIn('create_reminder', names)
        self.assertNotIn('create_owner_task', names)

        mem_res = json.loads(direct_rt.execute('save_memory', json.dumps({'content': 'Любит эспрессо без сахара', 'category': 'fact'})))
        self.assertTrue(mem_res['saved'])
        mems = self.storage.list_memories('user', 200)
        self.assertEqual(len(mems), 1)
        self.assertEqual(mems[0]['content'], 'Любит эспрессо без сахара')

        rem_res = json.loads(direct_rt.execute('create_reminder', json.dumps({'text': 'Проверить сервер', 'delay_minutes': 30})))
        self.assertTrue(rem_res['created'])
        rems = self.storage.list_reminders(200)
        self.assertEqual(len(rems), 1)
        self.assertEqual(rems[0]['due_at'], now + 1800)

        sec_rt = sk.ToolRuntime(
            mode='secretary',
            storage=self.storage,
            owner_id=100,
            contact_chat_id=555,
            contact_label='Иван',
            clock=lambda: now,
            enabled_skills={'memory', 'reminders'},
        )
        sec_names = {s['function']['name'] for s in sec_rt.schemas()}
        self.assertIn('save_contact_note', sec_names)
        self.assertIn('create_owner_task', sec_names)
        self.assertIn('set_urgency', sec_names)
        self.assertNotIn('web_search', sec_names)

        sec_rt.execute('create_owner_task', json.dumps({'text': 'Перезвонить Ивану', 'delay_minutes': 60}))
        sec_rt.execute('set_urgency', json.dumps({'level': 'urgent', 'short_summary': 'Клиент хочет созвониться сегодня'}))
        self.assertEqual(sec_rt.side_effects['urgency'], 'urgent')
        self.assertEqual(sec_rt.side_effects['task_created']['text'], 'Перезвонить Ивану')
        self.assertEqual(len(self.storage.list_reminders(100)), 1)


if __name__ == '__main__':
    unittest.main()
