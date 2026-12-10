import io
import json
import os
import unittest
from unittest.mock import patch

from PIL import Image

import image_client as img
import nvidia_client as nv


class ImageClientTests(unittest.TestCase):
    def test_looks_like_image_request_avoids_false_positives(self):
        self.assertTrue(img.looks_like_image_request('Нарисуй ночной киберпанк-город'))
        self.assertTrue(img.looks_like_image_request('Сделай фото кота в космосе'))
        self.assertTrue(img.looks_like_image_request('Сделай в стиле аниме на основе этого', has_photo=True))
        self.assertTrue(img.looks_like_image_request('В стиле киберпанка под дождём', has_photo=True))
        self.assertTrue(img.looks_like_image_request('Поменяй фон на космос', has_photo=True))
        self.assertFalse(img.looks_like_image_request('Что изображено на этом фото?', has_photo=True))
        self.assertFalse(img.looks_like_image_request('Почему не грузятся фотографии в Telegram?'))

    def test_plan_image_generation_with_vision_and_chat_fallback(self):
        captured = {}

        def fake_llm(messages, model_key):
            captured['messages'] = messages
            captured['model_key'] = model_key
            return (
                '{"action":"generate_image","analysis_ru":"На фото рыжий кот на диване.","image_prompt":"An orange cat on a sofa in neon cyberpunk style","caption_ru":"Рыжий кот в стиле киберпанка"}',
                nv.resolve_model(model_key),
            )

        plan = img.plan_image_generation('Сделай в стиле киберпанка', image_b64='QUFB', image_mime='image/jpeg', llm_fn=fake_llm)
        self.assertEqual(plan['action'], 'generate_image')
        self.assertEqual(captured['model_key'], 'super_vl')
        self.assertIsInstance(captured['messages'][-1]['content'], list)
        self.assertEqual(plan['analysis_ru'], 'На фото рыжий кот на диване.')
        self.assertIn('cyberpunk', plan['image_prompt'])

        chat_plan = img.plan_image_generation(
            'Как сделать фото лучше на телефон?',
            force=False,
            llm_fn=lambda m, k: ('{"action":"chat"}', nv.resolve_model(k)),
        )
        self.assertEqual(chat_plan['action'], 'chat')

    def test_generate_image_via_ai_horde_converts_webp_to_jpeg(self):
        buf = io.BytesIO()
        im = Image.new('RGB', (128, 128))
        im.putdata([((x * 3) % 255, (y * 5) % 255, (x + y) % 255) for y in range(128) for x in range(128)])
        im.save(buf, format='WEBP')
        valid_webp = buf.getvalue()

        calls = []
        sleeps = []

        def fake_http(url, *, payload=None, headers=None, timeout=30, max_bytes=8_000_000):
            calls.append(url)
            if url.endswith('/generate/async'):
                return json.dumps({'id': 'job-123'}).encode('utf-8'), 'application/json'
            if url.endswith('/generate/check/job-123'):
                done = len([c for c in calls if '/generate/check/' in c]) >= 2
                return json.dumps({'done': done, 'faulted': False}).encode('utf-8'), 'application/json'
            if url.endswith('/generate/status/job-123'):
                return json.dumps({'generations': [{'img': 'https://cdn.example/out.webp'}]}).encode('utf-8'), 'application/json'
            if url == 'https://cdn.example/out.webp':
                return valid_webp, 'image/webp'
            raise AssertionError('unexpected url: ' + url)

        with patch.dict(os.environ, {'POLLINATIONS_API_KEY': ''}, clear=False):
            data, mime = img.generate_image(
                'a red sports car',
                poll_interval=0.1,
                http_fn=fake_http,
                sleeper=sleeps.append,
            )
        self.assertEqual(mime, 'image/jpeg')
        self.assertTrue(data.startswith(b'\xff\xd8\xff'))
        self.assertEqual(len(sleeps), 2)

    def test_img2img_sends_source_image_and_falls_back_if_censored(self):
        buf = io.BytesIO()
        im = Image.new('RGB', (400, 300))
        im.putdata([((x * 2) % 255, (y * 3) % 255, 100) for y in range(300) for x in range(400)])
        im.save(buf, format='JPEG')
        src_jpeg = buf.getvalue()

        buf_out = io.BytesIO()
        im.save(buf_out, format='WEBP')
        out_webp = buf_out.getvalue()

        submitted = []

        def fake_http(url, *, payload=None, headers=None, timeout=30, max_bytes=8_000_000):
            if url.endswith('/generate/async'):
                submitted.append(payload)
                jid = f'job-{len(submitted)}'
                return json.dumps({'id': jid}).encode('utf-8'), 'application/json'
            if '/generate/check/' in url:
                return json.dumps({'done': True, 'faulted': False}).encode('utf-8'), 'application/json'
            if url.endswith('/generate/status/job-1'):
                # Simulate false-positive censor on img2img pass -> triggers clean t2i fallback
                return json.dumps({'generations': [{'img': 'https://cdn.example/c.webp', 'censored': True}]}).encode('utf-8'), 'application/json'
            if url.endswith('/generate/status/job-2'):
                return json.dumps({'generations': [{'img': 'https://cdn.example/ok.webp', 'censored': False}]}).encode('utf-8'), 'application/json'
            if url == 'https://cdn.example/ok.webp':
                return out_webp, 'image/webp'
            raise AssertionError('unexpected url: ' + url)

        with patch.dict(os.environ, {'POLLINATIONS_API_KEY': '', 'GEMINI_IMAGE_KEY': ''}, clear=False):
            data, mime = img.generate_image(
                'cyberpunk street',
                source_bytes=src_jpeg,
                strength=0.60,
                poll_interval=0.01,
                http_fn=fake_http,
                sleeper=lambda _: None,
            )
        self.assertEqual(mime, 'image/jpeg')
        self.assertTrue(data.startswith(b'\xff\xd8\xff'))
        self.assertEqual(len(submitted), 2)
        self.assertEqual(submitted[0]['source_processing'], 'img2img')
        self.assertIn('source_image', submitted[0])
        self.assertEqual(submitted[0]['params']['denoising_strength'], 0.60)
        self.assertNotIn('source_image', submitted[1])


if __name__ == '__main__':
    unittest.main()
