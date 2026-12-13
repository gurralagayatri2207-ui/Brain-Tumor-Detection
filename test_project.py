import io
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from data import CLASSES, decode, prepare, read_image
from evaluate import metrics


def png(seed=0):
    buf = io.BytesIO()
    Image.fromarray(np.random.default_rng(seed).integers(0, 255, (64,64), dtype='uint8')).save(buf, 'PNG')
    return buf.getvalue()


class DataTests(unittest.TestCase):
    def test_formats(self):
        for data, suffix in [(b'broken','.jpg'), (png(),'.jpg'), (png(),'.gif')]:
            with self.assertRaises((OSError, ValueError)):
                decode(data, suffix)
        self.assertEqual(decode(png(), '.PNG').shape, (64,64,3))

    def test_groups(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            lines = ['path,patient_id']
            for folder, n in [('Training',28), ('Testing',6)]:
                for c, label in enumerate(CLASSES):
                    d = root / folder / label
                    d.mkdir(parents=True)
                    for i in range(n):
                        key = f'{folder}/{label}/{i}.png'
                        (root/key).write_bytes(png(100*c + i + (50 if folder=='Testing' else 0)))
                        lines.append(f'{key},{folder}-{c}-{i//2}')
            (root/'Testing/glioma/0.png').write_bytes(png())
            (root/'Training/glioma/bad.png').write_bytes(b'broken')
            image = np.array(Image.open(io.BytesIO(png(1))))
            image[0,0] ^= 1
            Image.fromarray(image).save(root/'Testing/glioma/2.png')
            patients = root/'patients.csv'
            patients.write_text('\n'.join(lines))
            result = prepare(root, patients)
            self.assertEqual(result, prepare(root, patients))
            self.assertEqual(len(result['exclusions']), 5)
            self.assertTrue(any(d != 'exact' for a,b,d in result['matches']))
            groups = {}
            for r in result['rows']:
                self.assertEqual(groups.setdefault(r['group'], r['split']), r['split'])
            row = result['rows'][0]
            (root/row['path']).write_bytes(png(999))
            with self.assertRaises(ValueError):
                read_image(root, row)

    def test_metrics(self):
        result = metrics(np.arange(4), np.eye(4))
        self.assertEqual(result['macro_auc'], 1)
        self.assertEqual(result['ece'], 0)
        self.assertIsNone(metrics(np.arange(3), np.eye(4)[:3])['macro_auc'])


class WebTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        with patch.dict(os.environ, DATA_DIR=tmp.name):
            from app import app
        cls.web = app
        app.app.testing = True

    def setUp(self):
        self.client = self.web.app.test_client()

    def token(self):
        return self.client.get('/api/csrf').json['csrf']

    def login(self, name):
        fields = dict(email=name+'@example.org', password='test only secret', name=name, csrf=self.token())
        self.assertEqual(self.client.post('/register', data=fields).status_code,302)
        response = self.client.post('/login?next=https://example.org',data=fields)
        self.assertEqual(response.location,'/')

    def upload(self, url='/api/predict', data=None):
        return self.client.post(url, data={'csrf':self.token(),'image':(io.BytesIO(data or png()),'x.png')})

    def test_limits(self):
        self.assertEqual(self.upload().status_code,401)
        self.login('limits')
        self.assertEqual(self.client.post('/api/predict').status_code,403)
        self.assertEqual(self.upload(data=b'junk').status_code,400)
        with patch.dict(self.web.app.config, MAX_CONTENT_LENGTH=1024):
            self.assertEqual(self.upload(data=b'a'*2048).status_code,413)
        with patch.object(self.web,'get_model',side_effect=RuntimeError), patch.object(self.web.app.logger,'exception'):
            self.assertEqual(self.upload().status_code,503)
            self.assertEqual(self.client.get('/health').status_code,503)

    @unittest.skipUnless(os.getenv("CHECK_RUN"), "Set CHECK_RUN=1 with MODEL_DIR for integration")
    def test_checkpoint_inference(self):
        self.login("checkpoint")
        self.assertEqual(self.client.get("/health").status_code,200)
        result = self.upload()
        self.assertEqual(result.status_code,200)
        self.assertAlmostEqual(sum(result.json["probabilities"].values()),1,places=5)
        self.assertTrue(result.json["heatmap_png_base64"])
        self.assertIn(b"Grad-CAM for", self.upload("/").data)
        self.assertEqual(self.client.get("/model").status_code,200)
        with self.web.app.app_context():
            scan = self.web.db().execute("SELECT id FROM scans").fetchone()
        self.client.post(f"/history/{scan['id']}/delete",data={"csrf":self.token()})

    def test_ownership(self):
        self.login('owner')
        rgb = decode(png(), '.png')
        with patch.object(self.web,'run_prediction',side_effect=lambda:dict(
                label='glioma',confidence=0.4, probabilities={'glioma':0.4}, looks_like_mri=True,
                image=rgb, gradcam=rgb, heatmap=rgb[:,:,0])):
            self.assertIn('gradcam_png_base64',self.upload().json)
            self.assertFalse(list(self.web.UPLOAD_DIR.iterdir()))
            self.assertIn(b'Relative activation', self.upload('/').data)
        self.assertIn(b'glioma',self.client.get('/history').data)
        path = '/uploads/'+next(self.web.UPLOAD_DIR.iterdir()).name
        with self.client.get(path) as response:
            self.assertEqual(response.status_code,200)
        with self.web.app.app_context():
            scan_id = self.web.db().execute("SELECT id FROM scans").fetchone()["id"]
        owner = self.client
        self.client = self.web.app.test_client()
        self.login('other')
        self.assertEqual(self.client.get(path).status_code,404)
        self.client.post(f'/history/{scan_id}/delete',data={'csrf':self.token()})
        self.assertTrue(list(self.web.UPLOAD_DIR.iterdir()))
        self.client = owner
        self.client.post(f'/history/{scan_id}/delete',data={'csrf':self.token()})
        self.assertFalse(list(self.web.UPLOAD_DIR.iterdir()))


class ModelTests(unittest.TestCase):
    def test_resnet_preprocessing(self):
        from model_utils import load_image
        rgb = np.full((224,224,3), [10,20,30], dtype='uint8')
        image, x = load_image(rgb)
        np.testing.assert_allclose(x[0,0,0].numpy(), [30-103.939,20-116.779,10-123.68], atol=1e-4)
        np.testing.assert_array_equal(image,rgb)

    def test_cam(self):
        from model_utils import classifier, predict
        result = predict(classifier('cnn',None), CLASSES, png())
        self.assertEqual(result['gradcam'].shape,(224,224,3))
        self.assertEqual(result['heatmap'].shape,(224,224))
        self.assertAlmostEqual(sum(result['probabilities'].values()),1,places=5)

