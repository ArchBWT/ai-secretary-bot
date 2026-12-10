import unittest

import nvidia_client as nv


class NvidiaClientTests(unittest.TestCase):
    def test_default_model_and_clean_reply(self):
        spec = nv.resolve_model('unknown')
        self.assertEqual(spec.key, 'super_vl')
        self.assertEqual(spec.label, 'TalArc 1.0 Ultra SI')
        self.assertEqual(nv.resolve_model('ultra').label, 'TalArc 1.0 Pro')
        self.assertEqual(nv.resolve_model('lightning').label, 'TalArc 1.0 Light')
        self.assertTrue(spec.vision)
        cleaned = nv.clean_reply('<think>internal</think>\nПривет! Чем помочь?')
        self.assertEqual(cleaned, 'Привет! Чем помочь?')
        self.assertEqual(nv.clean_reply('Привет — это тест 1–2'), 'Привет - это тест 1-2')

    def test_vision_turn_auto_routes_from_text_model_to_super_vl(self):
        captured = {}

        def fake_req(path, payload=None, *, timeout=75):
            captured['path'] = path
            captured['payload'] = payload
            return {'choices': [{'message': {'content': 'На фото кот.'}}]}

        messages = [
            {
                'role': 'user',
                'content': [
                    {'type': 'text', 'text': 'Кто на фото?'},
                    {'type': 'image_url', 'image_url': {'url': 'data:image/jpeg;base64,AAAA'}},
                ],
            }
        ]
        reply, used = nv.chat_completion(messages, model_key='ultra', requester=fake_req)
        self.assertEqual(reply, 'На фото кот.')
        self.assertEqual(used.key, 'super_vl')
        self.assertEqual(captured['payload']['model'], nv.MODELS['super_vl'].model_id)

    def test_empty_reply_raises_invalid_output(self):
        def fake_req(path, payload=None, *, timeout=75):
            return {'choices': [{'message': {'content': '<think>only thought</think>'}}]}

        with self.assertRaises(nv.NvidiaError) as ctx:
            nv.chat_completion([{'role': 'user', 'content': 'Hi'}], requester=fake_req)
        self.assertEqual(ctx.exception.code, 'invalid_output')

    def test_check_health_reports_default_model(self):
        def fake_req(path, payload=None, *, timeout=15):
            self.assertEqual(path, '/models')
            return {'data': [{'id': nv.MODELS['super_vl'].model_id}, {'id': 'other'}]}

        health = nv.check_health(requester=fake_req)
        self.assertEqual(health, {'total_models': 2, 'default_available': True})

    def test_chat_completion_step_tool_calls_and_thinking_fallback(self):
        calls = []

        def fake_req(path, payload=None, *, timeout=75):
            calls.append(payload)
            if payload.get('tools'):
                return {
                    'choices': [{
                        'message': {
                            'content': '',
                            'tool_calls': [{'id': 'tc1', 'type': 'function', 'function': {'name': 'safe_calc', 'arguments': '{"expression":"2+2"}'}}],
                        }
                    }]
                }
            if payload.get('chat_template_kwargs') == {'enable_thinking': True}:
                return {'choices': [{'message': {'content': '<think>only thinking</think>'}}]}
            return {'choices': [{'message': {'content': 'Ответ после отката thinking.'}}]}

        tools = [{'type': 'function', 'function': {'name': 'safe_calc', 'parameters': {'type': 'object', 'properties': {}}}}]
        step, used = nv.chat_completion_step(
            [{'role': 'user', 'content': 'Посчитай'}],
            model_key='ultra',
            tools=tools,
            enable_thinking=False,
            requester=fake_req,
        )
        self.assertEqual(used.key, 'ultra')
        self.assertEqual(len(step['tool_calls']), 1)
        self.assertEqual(step['tool_calls'][0]['id'], 'tc1')

        step2, _ = nv.chat_completion_step(
            [{'role': 'user', 'content': 'Сложный вопрос'}],
            model_key='ultra',
            tools=None,
            enable_thinking=True,
            requester=fake_req,
        )
        self.assertEqual(step2['content'], 'Ответ после отката thinking.')
        self.assertEqual(calls[1].get('chat_template_kwargs'), {'enable_thinking': True})
        self.assertEqual(calls[2].get('chat_template_kwargs'), {'enable_thinking': False})


if __name__ == '__main__':
    unittest.main()
