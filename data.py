"""Build a content-addressed split manifest without modifying source files."""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import io
import struct
import json
from pathlib import Path
import re

import cv2
import numpy as np
from PIL import Image, ImageOps
from sklearn.model_selection import StratifiedGroupKFold

CLASSES = ['glioma', 'meningioma', 'notumor', 'pituitary']
FORMATS = {'.jpg': 'JPEG', '.jpeg': 'JPEG', '.png': 'PNG'}
LIMIT = 10 * 1024**2


def digest(data):
    return hashlib.sha256(data).hexdigest()


def decode(data, suffix):
    if len(data) > LIMIT:
        raise ValueError('file too large')
    with Image.open(io.BytesIO(data), formats=['JPEG', 'PNG']) as im:
        if im.format != FORMATS.get(suffix.lower()) or im.width * im.height > 16000000:
            raise ValueError('invalid type or dimensions')
        if getattr(im, 'n_frames', 1) != 1:
            raise ValueError('multiple frames')
        im.verify()
    with Image.open(io.BytesIO(data), formats=['JPEG', 'PNG']) as im:
        return np.array(ImageOps.exif_transpose(im).convert('RGB'))


def resize(rgb):
    return cv2.resize(rgb, (224, 224), interpolation=cv2.INTER_LINEAR)


def fingerprint(rgb):
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    block = cv2.dct(cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA).astype('float32'))[:8, :8]
    return int.from_bytes(np.packbits(block > np.median(block)).tobytes(), 'big')


def prepare(root, patients=None, seed=42):
    ids = {}
    if patients:
        with patients.open(encoding='utf-8-sig', newline='') as f:
            for item in csv.DictReader(f):
                key = item['path']
                if key in ids or not item['patient_id'].strip():
                    raise ValueError('duplicate path or empty patient ID')
                ids[key] = item['patient_id'].strip()
    rows, exclusions, matches = [], {}, []
    parent, hashes, pixels = [], [], {}

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for folder in ['Training', 'Testing']:
        for path in sorted((root / folder).rglob('*')):
            if not path.is_file():
                continue
            key = path.relative_to(root).as_posix()
            label = key.split('/')[1]
            if label not in CLASSES or path.stat().st_size > LIMIT:
                exclusions[key] = 'unexpected class or size'
                continue
            raw = path.read_bytes()
            try:
                rgb = decode(raw, path.suffix)
            except (OSError, ValueError, SyntaxError, Image.DecompressionBombError, struct.error, EOFError):
                exclusions[key] = 'invalid image'
                continue
            i = len(rows)
            rows.append(dict(path=key, label=label, sha256=digest(raw)))
            parent.append(i)
            exact = digest(str(rgb.shape).encode() + rgb.tobytes())
            h = fingerprint(rgb)
            same = pixels.get(exact)
            if same is None:
                pixels[exact] = i
                for j, other in hashes:
                    distance = (h ^ other).bit_count()
                    if distance <= 4:
                        parent[find(j)] = find(i)
                        matches.append([rows[j]['path'], key, distance])
                hashes.append((i, h))
            else:
                parent[i] = find(same)
                matches.append([rows[same]['path'], key, 'exact'])
            if re.search(r'(^|[-_])aug([-_]|$)', path.stem, re.I):
                exclusions[key] = 'marked augmentation'
    if patients and any(r['path'] not in ids for r in rows):
        raise ValueError('patient CSV must cover all valid images')
    clusters = defaultdict(list)
    for i in range(len(rows)):
        clusters[find(i)].append(i)
    retained = []
    for group in clusters.values():
        members = [i for i in group if rows[i]['path'] not in exclusions]
        conflict = len({rows[i]['label'] for i in members}) > 1
        for i in members:
            if conflict or i != members[0]:  # Training precedes Testing
                exclusions[rows[i]['path']] = 'label conflict' if conflict else 'duplicate cluster'
            else:
                retained.append(i)
    owners = {}
    if patients:
        for i, row in enumerate(rows):
            parent[find(i)] = find(owners.setdefault(ids[row['path']], i))
    dev, test = [], []
    training_groups = {find(i) for i, r in enumerate(rows) if r['path'].startswith('Training/')}
    for i in retained:
        row = rows[i]
        row['group'] = find(i)
        if row['path'].startswith('Training/'):
            dev.append(row)
        elif find(i) in training_groups:
            exclusions[row['path']] = 'shared development group'
        else:
            row['split'] = 'test'
            test.append(row)
    splitter = StratifiedGroupKFold(7, shuffle=True, random_state=seed)
    train, val = next(splitter.split(dev, [r['label'] for r in dev], [r['group'] for r in dev]))
    for name, indices in [('train', train), ('val', val)]:
        for i in indices:
            dev[i]['split'] = name
    result = dev + test
    counts = {s: dict(Counter(r['label'] for r in result if r['split'] == s))
              for s in ['train', 'val', 'test']}
    if any(set(c) != set(CLASSES) for c in counts.values()):
        raise ValueError(f'Insufficient independent groups: {counts}')
    return dict(seed=seed, patient_grouping=bool(patients), counts=counts, rows=result,
                exclusions=exclusions, matches=matches)


def read_image(root, row):
    path = root / row['path']
    raw = path.read_bytes()
    if digest(raw) != row['sha256']:
        raise ValueError(f'Changed image: {path}')
    return resize(decode(raw, path.suffix))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, default=Path('dataset'))
    parser.add_argument('--patients', type=Path)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--out', type=Path, default=Path('manifest.json'))
    args = parser.parse_args()
    result = prepare(args.root, args.patients, args.seed)
    args.out.write_text(json.dumps(result, indent=2), newline='\r\n')
    print(result['counts'], Counter(result['exclusions'].values()), len(result['matches']))
