"""Explicit final test of a locked checkpoint, with image-level diagnostics."""
import argparse
import json
from pathlib import Path
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score

from data import CLASSES, digest


def metrics(y, scores):
    if scores.shape != (len(y), len(CLASSES)) or not np.isfinite(scores).all():
        raise ValueError('invalid predictions')
    labels = np.arange(len(CLASSES))
    pred = scores.argmax(1)
    stats = classification_report(y, pred, labels=labels, target_names=CLASSES,
                                  zero_division=0, output_dict=True)
    auc = {c: float(roc_auc_score(y == i, scores[:, i])) if 0 < sum(y == i) < len(y) else None
           for i, c in enumerate(CLASSES)}
    bins = []
    conf = scores.max(1)
    for b in range(10):
        mask = np.minimum((conf * 10).astype(int), 9) == b
        if mask.any():
            bins.append(dict(bin=b, count=int(mask.sum()), confidence=float(conf[mask].mean()),
                             accuracy=float((pred[mask] == y[mask]).mean())))
    return dict(classes=CLASSES, accuracy=float(np.mean(y == pred)), macro=stats['macro avg'],
                weighted=stats['weighted avg'], per_class={c:stats[c] for c in CLASSES},
                confusion_matrix=confusion_matrix(y, pred, labels=labels).tolist(),
                auc_ovr=auc, macro_auc=float(np.mean(list(auc.values()))) if None not in auc.values() else None,
                reliability=bins, ece=sum(abs(x['confidence']-x['accuracy'])*x['count'] for x in bins)/len(y),
                brier=float(((scores - np.eye(len(CLASSES))[y])**2).sum(1).mean()))


def report(rows, scores, out):
    out.mkdir(exist_ok=False)
    y = np.array([CLASSES.index(r['label']) for r in rows])
    stats = metrics(y, scores)
    stats['checkpoint_sha256'] = digest((out.parent / 'best.keras').read_bytes())
    errors = [dict(path=r['path'], actual=r['label'], predicted=CLASSES[p.argmax()], confidence=float(p.max()))
              for r,t,p in zip(rows, y, scores) if t != p.argmax()]
    errors.sort(key=lambda e: -e['confidence'])
    (out / 'errors.json').write_text(json.dumps(errors, indent=2))
    np.savez(out / 'predictions.npz', y=y, probabilities=scores)
    (out / 'metrics.json').write_text(json.dumps(stats, indent=2, allow_nan=False))
    print(out, stats['accuracy'], stats['macro'])
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from sklearn.metrics import ConfusionMatrixDisplay
    ConfusionMatrixDisplay(np.array(stats['confusion_matrix']), display_labels=CLASSES).plot(
        cmap='Blues', xticks_rotation=30, colorbar=False)
    plt.tight_layout()
    plt.savefig(out / 'confusion_matrix.png')
    plt.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--manifest', type=Path, default=Path('manifest.json'))
    parser.add_argument('--root', type=Path, default=Path('dataset'))
    args = parser.parse_args()
    meta = json.loads((args.run / 'run.json').read_text())
    val = json.loads((args.run / 'validation/metrics.json').read_text())
    raw = args.manifest.read_bytes()
    if digest(raw) != meta['manifest_hash'] or digest((args.run/'best.keras').read_bytes()) != val['checkpoint_sha256']:
        raise ValueError('Manifest or checkpoint changed')
    if (args.run / 'test').exists():
        raise ValueError('Already evaluated')
    from train import dataset
    import tensorflow as tf
    args.arch, args.batch = meta['arch'], meta['batch']
    args.cache = False
    model = tf.keras.models.load_model(args.run / 'best.keras', compile=False)
    rows = [r for r in json.loads(raw)['rows'] if r['split'] == 'test']
    report(rows, model.predict(dataset(rows, args), verbose=2), args.run / 'test')


if __name__ == '__main__':
    main()
