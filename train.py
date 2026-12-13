"""Train using development rows only. Never evaluate Testing here."""
import argparse
import json
from pathlib import Path
import platform
import numpy as np
import tensorflow as tf
from tensorflow.keras import callbacks, layers
from sklearn.utils.class_weight import compute_class_weight

import config
from data import CLASSES, digest, read_image
from model_utils import classifier, preprocess, unfreeze_top


def dataset(rows, args, training=False):
    # Mix labels before bounded-buffer shuffling of directory-sorted data.
    if training and not args.ordered_pilot:
        rows = list(rows)
        np.random.default_rng(args.seed).shuffle(rows)

    def samples():
        for row in rows:
            yield read_image(args.root, row), CLASSES.index(row['label'])

    ds = tf.data.Dataset.from_generator(samples, output_signature=(
        tf.TensorSpec((224, 224, 3), tf.uint8), tf.TensorSpec((), tf.int32)))
    ds = ds.apply(tf.data.experimental.assert_cardinality(len(rows)))
    if args.cache:
        ds = ds.cache()
    if training:
        ds = ds.shuffle(min(len(rows), 1024), seed=args.seed)
        augment = tf.keras.Sequential([
            layers.RandomRotation(0.025, seed=args.seed),
            layers.RandomTranslation(0.04, 0.04, seed=args.seed + 1),
            layers.RandomZoom(0.06, seed=args.seed + 2)])
    def transform(x, y):
        if training:
            x = augment(x, training=True)
        return preprocess(x, args.arch), tf.one_hot(y, len(CLASSES))
    return ds.batch(args.batch).map(transform).prefetch(1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--arch', choices=['cnn', 'resnet50', 'efficientnet'], default='resnet50')
    parser.add_argument('--root', type=Path, default=Path('dataset'))
    parser.add_argument('--manifest', type=Path, default=Path('manifest.json'))
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--batch', type=int, default=config.BATCH_SIZE)
    parser.add_argument('--epochs-head', type=int, default=config.EPOCHS_HEAD)
    parser.add_argument('--epochs-finetune', type=int, default=config.EPOCHS_FINETUNE)
    parser.add_argument('--no-imagenet', action='store_true')
    parser.add_argument('--ordered-pilot', action='store_true', help='Reproduce initial pilot buffer order only')
    parser.add_argument('--cache', action='store_true')
    args = parser.parse_args()
    tf.keras.utils.set_random_seed(args.seed)
    tf.config.experimental.enable_op_determinism()
    raw = args.manifest.read_bytes()
    rows = json.loads(raw)['rows']
    train = [r for r in rows if r['split'] == 'train']
    val = [r for r in rows if r['split'] == 'val']
    groups = {}
    for row in rows:
        expected = 'Testing/' if row['split'] == 'test' else 'Training/'
        if (not row['path'].startswith(expected)
                or groups.setdefault(row['group'], row['split']) != row['split']):
            raise ValueError('Invalid split')
    args.run.mkdir(parents=True, exist_ok=False)
    meta = dict(vars(args), manifest_hash=digest(raw), tensorflow=tf.__version__, python=platform.python_version())
    (args.run / 'run.json').write_text(json.dumps(meta, default=str, indent=2))
    (args.run / 'class_indices.json').write_text(json.dumps({c:i for i,c in enumerate(CLASSES)}))
    weights = compute_class_weight('balanced', classes=np.array(CLASSES), y=[r['label'] for r in train])
    train_ds = dataset(train, args, True)
    val_ds = dataset(val, args)
    transfer = args.arch != 'cnn' and not args.no_imagenet
    model = classifier(args.arch, 'imagenet' if transfer else None)
    checkpoint = callbacks.ModelCheckpoint(str(args.run / 'best.keras'), monitor='val_loss',
                                           mode='min', save_best_only=True)
    histories = []

    def fit(epochs, lr, stage):
        model.compile(tf.keras.optimizers.Adam(lr), 'categorical_crossentropy', metrics=['accuracy'])
        histories.append(model.fit(train_ds, validation_data=val_ds, epochs=epochs, verbose=2, shuffle=False,
            class_weight=dict(enumerate(weights)), callbacks=[
                checkpoint, callbacks.CSVLogger(str(args.run / f'{stage}.csv')),
                callbacks.EarlyStopping(patience=5, restore_best_weights=True),
                callbacks.ReduceLROnPlateau(patience=2, factor=0.3, min_lr=1e-7)]))

    fit(args.epochs_head, config.LR_HEAD if transfer else 0.001, 'head')
    if transfer and args.epochs_finetune:
        unfreeze_top(model, 'conv5_' if args.arch == 'resnet50' else 'block7')
        fit(args.epochs_finetune, config.LR_FINETUNE, 'fine')
    from plots import plot_history
    plot_history(histories, args.run / 'accuracy_loss.png')
    best = tf.keras.models.load_model(args.run / 'best.keras', compile=False)
    scores = best.predict(val_ds, verbose=0)
    from evaluate import report
    report(val, scores, args.run / 'validation')


if __name__ == '__main__':
    main()
