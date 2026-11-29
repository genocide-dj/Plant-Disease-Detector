import base64
import io
import json
import os
import threading
import unittest
from pathlib import Path
from unittest.mock import patch
from PIL import Image
from app import create_app, MAX_FILE_BYTES
from diseases import PLANTS, get_disease_info


def picture(fmt='PNG', size=(320, 240), mode='RGB'):
    stream = io.BytesIO()
    Image.new(mode, size).save(stream, format=fmt)
    stream.seek(0)
    return stream


class FakeEngine:
    def predict(self, image):
        assert image.mode == 'RGB'
        return {'uncertain': True, 'predictions': [], 'disease_info': None}


class ApiTests(unittest.TestCase):
    def setUp(self):
        self.app = create_app(FakeEngine())
        self.app.config['TESTING'] = True
        self.client = self.app.test_client()

    def upload(self, stream, name='leaf.png'):
        return self.client.post('/predict', data={'file': (stream, name)})

    def test_pages_and_labels(self):
        for route in ['/', '/policies', '/healthz', '/readyz'] + ['/plant/' + p for p in PLANTS]:
            self.assertEqual(self.client.get(route).status_code, 200, route)
        labels = json.loads(Path(__file__).resolve().parents[1].joinpath('class_indices.json').read_text())
        self.assertEqual(len(labels), 38)
        self.assertTrue(all(get_disease_info(v)['plant'] != 'Unknown' for v in labels.values()))

    def test_missing_file(self):
        self.assertEqual(self.client.post('/predict').status_code, 400)
        self.assertEqual(self.upload(picture(), '').status_code, 400)

    def test_corrupt_and_empty(self):
        for value in [b'', b'not an image', b'\x89PNG\r\n\x1a\n']:
            response = self.upload(io.BytesIO(value))
            self.assertEqual(response.status_code, 400)
            self.assertIn('error', response.json)

    def test_fake_extension_and_disallowed_format(self):
        self.assertEqual(self.upload(picture('GIF'), 'leaf.png').status_code, 400)

    def test_image_modes(self):
        for mode in ['RGB', 'RGBA', 'L']:
            self.assertEqual(self.upload(picture(mode=mode)).status_code, 200)
        self.assertEqual(self.upload(picture('JPEG'), 'leaf.jpg').status_code, 200)

    def test_oversized_request(self):
        response = self.upload(io.BytesIO(b'x' * (MAX_FILE_BYTES + 100000)))
        self.assertEqual(response.status_code, 413)
        self.assertIn('error', response.json)

    def test_file_limit_inside_multipart_allowance(self):
        self.assertEqual(self.upload(io.BytesIO(b'x' * (MAX_FILE_BYTES + 1))).status_code, 400)

    def test_pixel_limit(self):
        self.assertEqual(self.upload(picture(size=(4001, 4000))).status_code, 400)

    def test_internal_error_is_sanitized_and_lock_released(self):
        engine = FakeEngine()
        client = create_app(engine).test_client()
        with patch.object(engine, 'predict', side_effect=RuntimeError('private-path-secret')):
            response = client.post('/predict', data={'file': (picture(), 'a.png')})
        self.assertEqual(response.status_code, 500)
        self.assertNotIn('private-path-secret', response.get_data(as_text=True))
        self.assertEqual(client.post('/predict', data={'file': (picture(), 'b.png')}).status_code, 200)

    def test_busy_request(self):
        entered, release = threading.Event(), threading.Event()
        class SlowEngine:
            def predict(self, image):
                entered.set()
                release.wait(10)
                return {'ok': True}
        app = create_app(SlowEngine())
        worker = threading.Thread(target=lambda: app.test_client().post('/predict', data={'file': (picture(), 'a.png')}))
        worker.start()
        try:
            self.assertTrue(entered.wait(5))
            response = app.test_client().post('/predict', data={'file': (picture(), 'b.png')})
            self.assertEqual(response.status_code, 429)
        finally:
            release.set()
            worker.join(5)


@unittest.skipUnless(os.environ.get('RUN_MODEL_TESTS') == '1', 'Enable cached-model integration tests explicitly')
class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from inference import Predictor
        cls.engine = Predictor()

    def test_actual_model_and_heatmap_hooks(self):
        # Force the accepted branch to exercise Grad-CAM, not to measure accuracy.
        e = self.engine
        old = e.threshold, e.margin
        e.threshold = e.margin = 0
        before = len(e.model.conv_head._forward_hooks)
        try:
            for _ in range(2):
                result = e.predict(Image.new('RGB', (480, 320), 'green'))
                self.assertEqual(len(result['predictions']), 3)
                self.assertFalse(result['uncertain'])
                self.assertIsNotNone(result['gradcam'])
                self.assertEqual(Image.open(io.BytesIO(base64.b64decode(result['gradcam']))).size, (224, 224))
                self.assertEqual(Image.open(io.BytesIO(base64.b64decode(result['original']))).size, (224, 224))
                self.assertEqual(len(e.model.conv_head._forward_hooks), before)
        finally:
            e.threshold, e.margin = old

    def test_uncertain_withholds_treatment(self):
        e = self.engine
        old = e.threshold, e.margin
        e.threshold = e.margin = 1
        try:
            response = create_app(e).test_client().post('/predict', data={'file': (picture(), 'leaf.png')})
            self.assertEqual(response.status_code, 200)
            self.assertTrue(response.json['uncertain'])
            self.assertIsNone(response.json['disease_info'])
            self.assertIsNone(response.json['gradcam'])
        finally:
            e.threshold, e.margin = old

    def test_model_unavailable(self):
        with patch('inference.Predictor', side_effect=RuntimeError('private model path')):
            client = create_app().test_client()
            self.assertEqual(client.get('/readyz').status_code, 503)
            self.assertEqual(client.post('/predict', data={'file': (picture(), 'leaf.png')}).status_code, 503)


if __name__ == '__main__':
    unittest.main()
