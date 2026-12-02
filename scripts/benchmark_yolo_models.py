"""Common-label validation and unlabelled CCTV ROI comparison, on one GPU.

Never treats model agreement or an ROI polygon as vehicle ground truth.
Ultralytics >=8.4.218; invoke --help or use the companion notebook.
"""
import argparse
import csv
import gc
import hashlib
import html
import json
import math
import random
import re
import statistics
import tempfile
import time
import warnings
from collections import Counter
from datetime import datetime
from pathlib import Path

from PIL import Image, ImageDraw

if __package__:
    from . import infer_yolo26_roi_review as roi
else:
    import infer_yolo26_roi_review as roi

CLASSES = ('2wheel', 'bus', 'car', 'truck')
EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}


def canonical_name(name):
    key = re.sub(r'[^a-z0-9]', '', str(name).lower())
    aliases = {'2wheel': '2wheel', '2wheelvehicle': '2wheel',
               '2wheelvehicles': '2wheel', '2wheelsvehicle': '2wheel',
               '2wheelsvehicles': '2wheel', 'motorcycle': '2wheel',
               'motorbike': '2wheel', 'bus': 'bus', 'car': 'car', 'truck': 'truck'}
    if key not in aliases:
        raise ValueError(f'Unknown class {name!r}; provide an explicit, audited class mapping')
    return aliases[key]


def class_mapping(names):
    names = dict(enumerate(names)) if isinstance(names, list) else names
    mapping = {int(k): canonical_name(v) for k, v in names.items()}
    if set(mapping.values()) != set(CLASSES) or len(mapping) != len(CLASSES):
        raise ValueError(f'Expected exactly the four vehicle classes: {names}')
    if sorted(mapping) != list(range(len(CLASSES))):
        raise ValueError('Expected contiguous native class IDs starting at 0')
    return mapping


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False))


def write_csv(path, rows):
    if not rows:
        return
    with Path(path).open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def label_path(image):
    parts = list(Path(image).parts)
    positions = [i for i, part in enumerate(parts) if part == 'images']
    if not positions:
        raise ValueError(f'Expected an images/ directory to locate labels/: {image}')
    parts[positions[-1]] = 'labels'
    return Path(*parts).with_suffix('.txt')


def load_labels(path, mapping):
    # A missing file is not silently interpreted as a verified empty image.
    records, seen = [], set()
    for line in Path(path).read_text().splitlines():
        values = line.split()
        if not values:
            continue
        if len(values) != 5:
            raise ValueError(f'Expected YOLO detection labels (5 columns): {path}')
        raw_class = float(values[0])
        cls = int(raw_class)
        x, y, w, h = map(float, values[1:])
        if (raw_class != cls or cls not in mapping or
                not all(math.isfinite(v) and 0 <= v <= 1 for v in (x, y, w, h)) or
                w <= 0 or h <= 0):
            raise ValueError(f'Invalid label: {path}: {line}')
        key = (cls,x,y,w,h)
        if key in seen:
            warnings.warn(f'Duplicate label removed, matching native val behavior: {path}', stacklevel=2)
            continue
        seen.add(key)
        records.append(dict(cls=mapping[cls], box=[x-w/2, y-h/2, x+w/2, y+h/2]))
    return records


def load_validation(data_yaml, split='val'):
    import yaml
    data_yaml = Path(data_yaml).resolve()
    data = yaml.safe_load(data_yaml.read_text())
    mapping = class_mapping(data['names'])
    root = Path(data.get('path') or '.')
    root = root if root.is_absolute() else data_yaml.parent / root
    entries = data.get(split)
    if not entries:
        raise ValueError(f'No {split} split in {data_yaml}')
    images = []
    for entry in entries if isinstance(entries, list) else [entries]:
        path = Path(entry)
        path = path if path.is_absolute() else root / path
        if path.is_dir():
            images.extend(p.resolve() for p in path.rglob('*') if p.suffix.lower() in EXTENSIONS)
        elif path.is_file() and path.suffix == '.txt':
            for line in path.read_text().splitlines():
                if line.strip():
                    p = Path(line.strip())
                    images.append((p if p.is_absolute() else path.parent / p).resolve())
        else:
            raise FileNotFoundError(path)
    images = sorted(set(images))
    if not images:
        raise ValueError('No validation images')
    return [dict(path=p, labels=load_labels(label_path(p), mapping)) for p in images], mapping


def stage_validation(records, native_names, directory):
    """Native val needs labels in *this model's* class order, not the source order."""
    import yaml
    directory = Path(directory).resolve()
    native = class_mapping(native_names)
    inverse = {v: k for k, v in native.items()}
    images, labels = directory / 'images/val', directory / 'labels/val'
    images.mkdir(parents=True)
    labels.mkdir(parents=True)
    for index, record in enumerate(records):
        image = record['path']
        name = f'{index:08d}{image.suffix.lower()}'
        (images / name).symlink_to(image.resolve())
        lines = []
        for obj in record['labels']:
            x1, y1, x2, y2 = obj['box']
            lines.append(f'{inverse[obj["cls"]]} {(x1+x2)/2:.10g} {(y1+y2)/2:.10g} '
                         f'{x2-x1:.10g} {y2-y1:.10g}')
        (labels / Path(name).with_suffix('.txt')).write_text('\n'.join(lines))
    yaml_path = directory / 'data.yaml'
    yaml_path.write_text(yaml.safe_dump(dict(path=str(directory), train='images/val',
        val='images/val', names={int(k): v for k, v in native_names.items()})))
    return yaml_path


def sample_cameras(source, cameras, per_camera, seed):
    source = Path(source).resolve()
    if not source.is_dir():
        raise FileNotFoundError(source)
    rng, records = random.Random(seed), []
    missing = []
    for camera_id in sorted(cameras):
        folder = source / camera_id
        paths = sorted(p for p in folder.rglob('*') if p.suffix.lower() in EXTENSIONS) if folder.is_dir() else []
        if not paths:
            missing.append(camera_id)
        selected = sorted(rng.sample(paths, per_camera)) if len(paths) > per_camera else paths
        for path in selected:
            with Image.open(path) as image:
                width, height = image.size
            rw, rh = cameras[camera_id]['reference_size']
            if abs(width * rh / (height * rw) - 1) > .01:
                raise ValueError(f'ROI aspect ratio mismatch; do not stretch/crop ROI to fit: {path}')
            records.append(dict(path=path, camera_id=camera_id))
    if not records:
        raise ValueError('No raw camera images matching approved ROI IDs')
    return records, missing


def box_iou(a, b):
    intersection = max(0, min(a[2], b[2])-max(a[0], b[0])) * max(0, min(a[3], b[3])-max(a[1], b[1]))
    union = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - intersection
    return intersection / union if union > 0 else 0.0


def match_predictions(predictions, labels, threshold=.5):
    """Class-aware confidence-first, one-to-one matching for fixed-threshold P/R.

    This operating-point diagnostic is separate from Ultralytics native AP.
    """
    used, tp = set(), 0
    for pred in sorted(predictions, key=lambda p: p['score'], reverse=True):
        candidates = [(box_iou(pred['box'], gt['box']), j) for j, gt in enumerate(labels)
                      if j not in used and pred['cls'] == gt['cls']]
        overlap, j = max(candidates, default=(0, -1))
        if overlap >= threshold:
            used.add(j)
            tp += 1
    return tp, len(predictions)-tp, len(labels)-tp


def count_diagnostics(predictions, labels, confidence):
    selected = [p for p in predictions if p['score'] >= confidence]
    pred_counts, gt_counts = Counter(p['cls'] for p in selected), Counter(g['cls'] for g in labels)
    tp, fp, fn = match_predictions(selected, labels)
    delta = len(selected)-len(labels)
    return dict(TP=tp, FP=fp, FN=fn, count_error=delta, count_abs_error=abs(delta),
                class_count_abs_error=sum(abs(pred_counts[c]-gt_counts[c]) for c in CLASSES)/len(CLASSES),
                **{f'pred_{c}': pred_counts[c] for c in CLASSES},
                **{f'gt_{c}': gt_counts[c] for c in CLASSES})


def summarize_counts(rows, confidence, model):
    tp, fp, fn = (sum(r[k] for r in rows) for k in ('TP', 'FP', 'FN'))
    return dict(model=model, confidence=confidence, images=len(rows), TP=tp, FP=fp, FN=fn,
        precision_micro=tp/(tp+fp) if tp+fp else 0., recall_micro=tp/(tp+fn) if tp+fn else 0.,
        f1_micro=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0.,
        count_MAE=statistics.mean(r['count_abs_error'] for r in rows),
        count_bias=statistics.mean(r['count_error'] for r in rows),
        mean_class_count_MAE=statistics.mean(r['class_count_abs_error'] for r in rows),
        overcount_images=sum(r['count_error'] > 0 for r in rows),
        undercount_images=sum(r['count_error'] < 0 for r in rows),
        exact_count_images=sum(r['count_error'] == 0 for r in rows))


def extract_predictions(result, mapping):
    height, width = result.orig_shape
    boxes = result.boxes.xyxy.cpu().tolist()
    classes = result.boxes.cls.cpu().tolist()
    scores = result.boxes.conf.cpu().tolist()
    return [dict(box=[box[0]/width, box[1]/height, box[2]/width, box[3]/height],
                 cls=mapping[int(cls)], score=float(score))
            for box, cls, score in zip(boxes, classes, scores)]


def predict_batches(model, records, args, confidence):
    """Reports include file read, decode, predict and extraction; exclude rendering."""
    import torch
    use_cuda = str(args.device).lower() != 'cpu' and torch.cuda.is_available()
    def sync():
        if use_cuda:
            torch.cuda.synchronize()
    sync()
    started = time.perf_counter()
    mapping = class_mapping(model.names)
    predictions = []
    for start in range(0, len(records), args.batch):
        batch = records[start:start+args.batch]
        results = model.predict(source=[str(r['path']) for r in batch],
            imgsz=args.imgsz, conf=confidence, iou=args.iou, max_det=args.max_det,
            device=args.device, batch=args.batch, quantize=32, rect=False,
            augment=False, agnostic_nms=False, classes=sorted(mapping), save=False, verbose=False)
        if len(results) != len(batch):
            raise RuntimeError('Prediction batch length differs from input')
        predictions.extend(extract_predictions(result, mapping) for result in results)
        print(f'  {start+len(batch)}/{len(records)}', end='\r', flush=True)
    sync()
    elapsed = time.perf_counter()-started
    print(f'  {len(records)} images in {elapsed:.2f}s (local warm-cache prediction pass)', flush=True)
    return predictions, elapsed


def roi_predictions(predictions, camera, minimum):
    union = roi.camera_roi_union(camera)
    return [dict(p, in_roi=roi.box_roi_membership(p['box'], camera, minimum, union)[0])
            for p in predictions]


def preview_panel(record, predictions, camera, title):
    with Image.open(record['path']) as source:
        image = source.convert('RGB')
    w, h = image.size
    draw = ImageDraw.Draw(image)
    for region in camera['regions']:
        points = [(x*w, y*h) for x, y in region['points_normalized']]
        draw.line(points+points[:1], fill='#36e8ae', width=2)
    for pred in predictions:
        x1, y1, x2, y2 = pred['box']
        color = '#ffd05a' if pred['in_roi'] else '#ff6297'
        draw.rectangle([x1*w,y1*h,x2*w,y2*h], outline=color, width=2)
        draw.text((max(0,x1*w),max(0,y1*h-11)), f"{pred['cls']} {pred['score']:.2f}", fill=color)
    image.thumbnail((768, 432))
    canvas = Image.new('RGB', (image.width, image.height+40), '#111923')
    canvas.paste(image, (0,40))
    ImageDraw.Draw(canvas).text((6,6), title, fill='white')
    return canvas


def write_gallery(output, records, models, all_predictions, counts, args, cameras):
    model_ids = list(models)
    disagreements = []
    for index, record in enumerate(records):
        totals = [counts[name][index]['total'] for name in model_ids]
        disagreements.append(dict(image=str(record['path']), camera_id=record['camera_id'],
            count_range=max(totals)-min(totals), **{name: total for name, total in zip(model_ids, totals)}))
    write_csv(output/'roi_comparison.csv', disagreements)
    # Review largest disagreements first; agreement is not accuracy either.
    ranked = sorted(range(len(records)), key=lambda i: (-disagreements[i]['count_range'], i))
    gallery = output/'previews'
    gallery.mkdir()
    sections = []
    for index in ranked[:args.previews]:
        record = records[index]
        panels = [preview_panel(record, all_predictions[name][index], cameras[record['camera_id']],
            f'{name} | ROI count={counts[name][index]["total"]} | conf={args.roi_conf}') for name in model_ids]
        canvas = Image.new('RGB', (sum(p.width for p in panels), max(p.height for p in panels)), '#111923')
        x = 0
        for panel in panels:
            canvas.paste(panel, (x,0))
            x += panel.width
        filename = f'{index:06d}.jpg'
        canvas.save(gallery/filename, quality=90)
        sections.append(f'<p>{html.escape(record["camera_id"])} / {html.escape(record["path"].name)}</p>'
                        f'<img loading="lazy" src="previews/{filename}">')
    (output/'review.html').write_text('<!doctype html><meta charset="utf-8"><title>ROI model comparison</title>'
        '<style>body{background:#111923;color:#eee;font:16px sans-serif}img{max-width:100%}</style>'
        '<h1>ROI comparison — unlabelled images</h1><p>No accuracy ranking. Yellow=counted; pink=excluded. '
        f'Bottom-center inside/on ROI OR union intersection/box area &gt;= {args.min_overlap_ratio:.0%}. '
        'Largest count disagreements first; agreement does not prove correctness.</p>'+''.join(sections))


def run(args):
    import torch
    import ultralytics
    from ultralytics import YOLO
    if args.batch < 1 or args.per_camera < 1 or args.previews < 0 or args.max_det < 1:
        raise ValueError('batch/per-camera/max-det must be positive; previews must be nonnegative')
    thresholds = sorted(set(args.confidences))
    if not thresholds or any(not math.isfinite(v) or not 0 < v < 1 for v in thresholds+[args.roi_conf]):
        raise ValueError('Confidence values must be in (0,1)')
    roi.validate_overlap_ratio(args.min_overlap_ratio)
    if str(args.device).lower() != 'cpu' and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable: select a GPU kernel, or explicitly use --device cpu')
    models = {}
    for spec in args.model:
        name, separator, path = spec.partition('=')
        if not separator or not re.fullmatch(r'[A-Za-z0-9_-]+', name) or name in models:
            raise ValueError('Each --model must be a unique label=/path/to/weights.pt')
        path = Path(path).resolve()
        roi.validate_weights_file(path)
        models[name] = path
    if len(models) < 2:
        raise ValueError('Provide at least two models')
    cameras, roi_hash, _ = roi.load_rois(args.roi)
    camera_records, missing = sample_cameras(args.source, cameras, args.per_camera, args.seed)
    validation, _ = load_validation(args.data, args.split) if args.data else ([], {})
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    config = dict(vars(args), models={k:dict(path=str(p), sha256=sha256(p)) for k,p in models.items()},
        torch=torch.__version__, ultralytics=ultralytics.__version__, roi_sha256=roi_hash,
        count_rule=roi.COUNT_RULE, missing_camera_ids=missing, precision='FP32',
        gpu=torch.cuda.get_device_name() if torch.cuda.is_available() else None,
        interpretation='Validation diagnostics against provided labels. Training overlap and label completeness '
                       'are unverified. ROI camera images have no ground truth; no accuracy ranking.',
        postprocessing='Native detection head per model; IoU is NMS IoU for conventional heads, '
                       'not a forced common NMS policy for end-to-end heads.',
        speed_scope='Warm local file read/decode/predict/extraction; excludes model load, ROI geometry, '
                    'rendering, remote download. Not a forecast of full production pipeline throughput.')
    write_json(output/'run.json', config)
    write_json(output/'inputs.json', dict(
        validation=[dict(image=str(r['path']), image_sha256=sha256(r['path']),
            label_sha256=sha256(label_path(r['path']))) for r in validation],
        cameras=[dict(image=str(r['path']), camera_id=r['camera_id'], sha256=sha256(r['path'])) for r in camera_records]))
    native_rows, count_rows, speeds = [], [], []
    all_predictions, roi_counts = {}, {}
    for name, weights in models.items():
        print(f'\n=== {name}: {weights} ===', flush=True)
        model = YOLO(str(weights))
        if model.task != 'detect':
            raise ValueError(f'{name} is not a detection checkpoint')
        native_names = {int(k):v for k,v in model.names.items()}
        class_mapping(native_names)
        write_json(output/f'{name}_classes.json', native_names)
        if validation:
            with tempfile.TemporaryDirectory(prefix='tfp-benchmark-', dir=args.scratch) as temp:
                staged = stage_validation(validation, native_names, temp)
                metrics = model.val(data=str(staged), split='val', imgsz=args.imgsz,
                    batch=args.batch, device=args.device, quantize=32, conf=.001,
                    iou=args.iou, max_det=args.max_det, rect=False, workers=2,
                    augment=False, agnostic_nms=False, classes=sorted(native_names), single_cls=False, cache=False,
                    project=str(output/'native_val'), name=name, exist_ok=False, plots=True,
                    save_json=False, verbose=False)
                native_rows.append(dict(model=name, images=len(validation),
                    mAP50=float(metrics.box.map50), mAP50_95=float(metrics.box.map),
                    precision_at_native_best_f1=float(metrics.box.mp),
                    recall_at_native_best_f1=float(metrics.box.mr)))
                write_csv(output/'detection_summary.csv', native_rows)
            predictions, _ = predict_batches(model, validation, args, min(thresholds))
            image_rows = []
            for confidence in thresholds:
                rows = [dict(image=str(record['path']), confidence=confidence,
                             **count_diagnostics(pred, record['labels'], confidence))
                        for record,pred in zip(validation,predictions)]
                image_rows.extend(rows)
                count_rows.append(summarize_counts(rows, confidence, name))
            write_csv(output/f'{name}_validation_per_image.csv', image_rows)
            write_csv(output/'count_summary.csv', count_rows)
            del predictions
        # Warm up the same raw-image batch for every model before timing its ROI pass.
        model.predict(source=[str(r['path']) for r in camera_records[:args.batch]],
            imgsz=args.imgsz, conf=args.roi_conf, iou=args.iou, max_det=args.max_det,
            device=args.device, quantize=32, rect=False, batch=args.batch,
            augment=False, agnostic_nms=False, classes=sorted(native_names), save=False, verbose=False)
        predictions, elapsed = predict_batches(model, camera_records, args, args.roi_conf)
        annotated, rows = [], []
        for record, pred in zip(camera_records,predictions):
            objects = roi_predictions(pred, cameras[record['camera_id']], args.min_overlap_ratio)
            annotated.append(objects)
            counts = Counter(p['cls'] for p in objects if p['in_roi'])
            rows.append(dict(image=str(record['path']), camera_id=record['camera_id'],
                total=sum(counts.values()), **{c:counts[c] for c in CLASSES},
                excluded_by_roi=sum(not p['in_roi'] for p in objects)))
        write_csv(output/f'{name}_roi_counts.csv', rows)
        write_json(output/f'{name}_roi_predictions.json', [dict(image=str(r['path']), objects=p)
                   for r,p in zip(camera_records,annotated)])
        all_predictions[name], roi_counts[name] = annotated, rows
        speeds.append(dict(model=name, images=len(camera_records), warm_prediction_seconds=elapsed,
                           warm_prediction_images_per_second=len(camera_records)/elapsed))
        write_csv(output/'speed_summary.csv', speeds)
        del model, predictions
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    write_gallery(output, camera_records, models, all_predictions, roi_counts, args, cameras)
    print(f'\nSaved: {output}\nOpen review.html for ROI comparison. No CCTV accuracy ranking without labels.')
    return output


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', action='append', required=True, help='Unique name=weights.pt; repeat per model')
    p.add_argument('--data', default='finetune_data/data.yaml', help='Common labelled dataset YAML; empty string skips')
    p.add_argument('--split', choices=['val','test'], default='val')
    p.add_argument('--source', default='data/raw/snapshots', help='Original images: source/<camera_id>/*.jpg')
    p.add_argument('--roi', default='configs/camera_rois.approved.json')
    p.add_argument('--output', default='reports/model-benchmark-'+datetime.now().strftime('%Y%m%d-%H%M%S'))
    p.add_argument('--scratch', default=None, help='Fast local staging directory (not Google Drive)')
    p.add_argument('--device', default='0')
    p.add_argument('--imgsz', type=int, default=640)
    p.add_argument('--batch', type=int, default=4)
    p.add_argument('--iou', type=float, default=.7)
    p.add_argument('--max-det', type=int, default=1000)
    p.add_argument('--confidences', type=float, nargs='+', default=[.25,.35,.4,.5,.6])
    p.add_argument('--roi-conf', type=float, default=.35)
    p.add_argument('--min-overlap-ratio', type=float, default=.10)
    p.add_argument('--per-camera', type=int, default=50)
    p.add_argument('--previews', type=int, default=100)
    p.add_argument('--seed', type=int, default=42)
    return p


if __name__ == '__main__':
    run(parser().parse_args())
