import csv
import io
import json
import random
import shutil
import sqlite3
import sys
import tempfile
import threading
import unittest
import zipfile
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from PIL import Image

from scripts import infer_yolo_roi as engine
from scripts import infer_yolo26_roi_review as review_engine


def tensor(values):
    return SimpleNamespace(cpu=lambda: SimpleNamespace(tolist=lambda: values))


class FakeModel:
    task = 'detect'
    names = {0: '2-wheel vehicles', 1: 'bus', 2: 'car', 3: 'truck'}
    calls = 0

    def __init__(self, weights):
        pass

    def predict(self, source, **kwargs):
        FakeModel.calls += 1
        assert kwargs['classes'] == [0,1,2,3]
        results = []
        for image in source:
            # Four overlap the ROI union; the box at x=80 only touches its edge.
            boxes = [[40,10,60,50], [10,60,30,80], [80,10,100,50],
                     [40,30,60,95], [45,20,55,60]]
            results.append(SimpleNamespace(orig_shape=(image.height,image.width),
                boxes=SimpleNamespace(xyxy=tensor(boxes), cls=tensor([0,1,0,2,3]))))
        return results


class InferenceTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.source = self.root / 'snapshots'
        self.camera = self.source / 'cam1'
        self.camera.mkdir(parents=True)
        self.weights = self.root / 'best.pt'
        self.weights.write_bytes(b'test weights')
        self.roi = self.root / 'roi.json'
        self.roi_data = dict(schema_version=1, review_status='approved',
            count_rule=engine.COUNT_RULE, missing_cameras=[], cameras=[dict(
                camera_id='cam1', review_status='approved', reference_size=[100,100],
                regions=[dict(points_normalized=[[.2,.2],[.8,.2],[.8,.8],[.2,.8]]),
                         dict(points_normalized=[[.4,.4],[.7,.4],[.7,.7],[.4,.7]])])])
        self.write_roi()
        FakeModel.calls = 0
        self.modules = {
            'torch': SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: True), __version__='test'),
            'ultralytics': SimpleNamespace(YOLO=FakeModel, __version__='test'),
        }

    def write_roi(self):
        self.roi.write_text(json.dumps(self.roi_data))

    def test_weights_reject_pointer_html_and_incomplete_zip(self):
        for content, message in [
            (b'version https://git-lfs.github.com/spec/v1\noid sha256:abc\nsize 51278745\n','Git LFS pointer'),
            (b'<!DOCTYPE html><html>download page</html>','HTML page'),
            (b'PK\x03\x04truncated','incomplete/corrupt'),
            (b'','empty'),
        ]:
            with self.subTest(message=message):
                self.weights.write_bytes(content)
                with self.assertRaisesRegex(ValueError,message):
                    engine.validate_weights_file(self.weights)
        with zipfile.ZipFile(self.weights,'w') as z:
            z.writestr('archive/data.pkl',b'placeholder pickle for format test')
        self.assertEqual(engine.validate_weights_file(self.weights),self.weights.stat().st_size)
        with zipfile.ZipFile(self.weights,'w') as z:
            z.writestr('readme.txt','not a checkpoint')
        with self.assertRaisesRegex(ValueError,'without a PyTorch checkpoint'):
            engine.validate_weights_file(self.weights)

    def args(self, *extra, hf=False):
        source = ['--hf-repos','owner/repo'] if hf else ['--source',str(self.source)]
        return engine.parser().parse_args(source+[
            '--weights',str(self.weights), '--roi',str(self.roi),
            '--output',str(self.root/'output'), '--classes','0','1','2','3',
            '--batch','2', '--preview-count','1', *extra])

    def image(self, name='20261114_120000.jpg'):
        path = self.camera / name
        Image.new('RGB',(100,100),'white').save(path)
        return path

    def rows(self):
        with (self.root/'output/counts.csv').open() as f:
            return list(csv.DictReader(f))

    def run_engine(self, args):
        with patch.dict(sys.modules,self.modules):
            engine.run(args)

    def test_union_box_overlap_and_csv_resume(self):
        self.image()
        (self.camera/'20261114_120013.jpg').write_bytes(b'broken')
        self.run_engine(self.args())
        rows = self.rows()
        self.assertEqual(rows[0]['total_vehicles'],'4')
        self.assertEqual([rows[0][f'count_{i}_{name}'] for i,name in FakeModel.names.items()],
                         ['1','1','1','1'])
        self.assertEqual(rows[1]['status'],'error')
        self.assertEqual(rows[1]['total_vehicles'],'')
        self.assertEqual(rows[1]['count_0_2-wheel vehicles'],'')
        performance = json.loads((self.root/'output/performance.json').read_text())
        self.assertEqual(performance['valid_images'],1)
        self.assertEqual(performance['error_images'],1)
        self.assertGreaterEqual(performance['source_wait_seconds'],0)
        self.assertGreaterEqual(performance['predict_seconds'],0)
        self.assertEqual(len(rows[0]['roi_sha256']),64)
        self.assertEqual(len(rows[0]['image_sha256']),64)
        previews = list((self.root/'output/previews').glob('*.jpg'))
        self.assertEqual(len(previews),1)
        with Image.open(previews[0]) as image:
            self.assertEqual(image.size,(100,100))
        self.assertEqual(json.loads((self.root/'output/roi.json').read_text()),self.roi_data)
        self.run_engine(self.args('--batch','1'))
        self.assertEqual(FakeModel.calls,1)
        self.assertEqual(len(self.rows()),2)

    def test_empty_detections_zero_and_concave_polygon(self):
        self.image()
        empty = SimpleNamespace(orig_shape=(100,100),
            boxes=SimpleNamespace(xyxy=tensor([]),cls=tensor([])))
        with patch.object(FakeModel,'predict',return_value=[empty]):
            self.run_engine(self.args())
        row = self.rows()[0]
        self.assertEqual(row['total_vehicles'],'0')
        self.assertTrue(all(row[k]=='0' for k in row if k.startswith('count_')))
        concave = [[0,0],[1,0],[1,.4],[.4,.4],[.4,1],[0,1]]
        self.assertTrue(engine.inside_polygon((.2,.8),concave))
        self.assertFalse(engine.inside_polygon((.8,.8),concave))
        self.assertTrue(engine.inside_polygon((.4,.8),concave))
        self.assertTrue(engine.inside_polygon((0,0),concave))

    def test_box_overlap_geometry(self):
        square = [[.25,.25],[.75,.25],[.75,.75],[.25,.75]]
        cases = [
            ('inside', [.4,.4,.6,.6], True),
            ('contains_roi', [0,0,1,1], True),
            ('identical', [.25,.25,.75,.75], True),
            ('bottom_center_outside', [.4,.7,.6,.9], True),
            ('tiny_overlap', [.75-1e-12,.4,.9,.6], True),
            ('edge_only', [.75,.4,.9,.6], False),
            ('corner_only', [.75,.75,.9,.9], False),
            ('outside', [.8,.4,.9,.6], False),
            ('zero_width', [.5,.4,.5,.6], False),
            ('zero_height', [.4,.5,.6,.5], False),
            ('inverted', [.6,.4,.4,.6], False),
            ('crossing_without_contained_vertices', [0,.4,1,.6], True),
        ]
        for module in (engine, review_engine):
            for name, box, expected in cases:
                with self.subTest(engine=module.__name__, case=name):
                    self.assertEqual(module.box_overlaps_polygon(box, square), expected)
                    self.assertEqual(module.box_overlaps_polygon(box, square[::-1]), expected)
        concave = [[0,0],[1,0],[1,.25],[.25,.25],[.25,1],[0,1]]
        for module in (engine, review_engine):
            self.assertFalse(module.box_overlaps_polygon([.4,.4,.8,.8], concave))
            self.assertTrue(module.box_overlaps_polygon([.2,.4,.8,.8], concave))
            # Clipping a U shape produces two disjoint pieces; neither is lost.
            u_shape = [[0,0],[1,0],[1,1],[.75,1],[.75,.25],[.25,.25],[.25,1],[0,1]]
            self.assertTrue(module.box_overlaps_polygon([.1,.5,.9,.75], u_shape))
            self.assertFalse(module.box_overlaps_polygon([.25,.5,.75,.75], u_shape))

    def test_filter_boxes_counts_tiny_overlap_once_across_regions(self):
        camera = self.roi_data['cameras'][0]
        result = SimpleNamespace(orig_shape=(100,100), boxes=SimpleNamespace(
            xyxy=tensor([[40,79.999999,60,95], [40,80,60,95], [40,40,60,60]]),
            cls=tensor([2,2,0])))
        for module in (engine, review_engine):
            with self.subTest(engine=module.__name__):
                counts, kept = module.filter_boxes(result, camera, [0,1,2,3])
                # Generic engine counts any positive overlap; review uses hybrid.
                expected = {2:1, 0:1} if module is engine else {0:1}
                self.assertEqual(dict(counts), expected)
                self.assertEqual(len(kept), len(expected))

    def test_hybrid_anchor_and_overlap_are_alternatives(self):
        camera = self.roi_data['cameras'][0]
        # Anchor inside, but less than 10% of the box overlaps the ROI.
        keep, ratio, anchor = review_engine.box_roi_membership([0,0,1,.21], camera)
        self.assertTrue(keep)
        self.assertTrue(anchor)
        self.assertLess(ratio, .1)
        # Anchor outside; enough overlap still counts the vehicle.
        keep, ratio, anchor = review_engine.box_roi_membership([.4,.7,.6,.9], camera)
        self.assertTrue(keep)
        self.assertFalse(anchor)
        self.assertAlmostEqual(ratio, .5)
        self.assertFalse(review_engine.box_roi_membership([.4,.7,.6,.9], camera, .6)[0])
        self.assertFalse(review_engine.box_roi_membership([.4,.799999,.6,.95], camera)[0])
        self.assertFalse(review_engine.box_roi_membership([.8,.4,1,.6], camera)[0])
        # On-boundary anchors are explicitly admitted by the hybrid rule.
        keep, ratio, anchor = review_engine.box_roi_membership([.4,.1,.6,.2], camera)
        self.assertTrue(keep)
        self.assertTrue(anchor)
        self.assertEqual(ratio, 0)
        self.assertEqual(review_engine.box_roi_membership([.5,.4,.5,.6], camera), (False,0,False))

    def test_hybrid_ratio_uses_union_not_sum_or_maximum(self):
        def camera_for(rectangles):
            return {'regions': [{'points_normalized': [[x1,y1],[x2,y1],[x2,y2],[x1,y2]]}
                                for x1,y1,x2,y2 in rectangles]}
        box = [0,0,1,1]
        duplicate = camera_for([(0,0,.2,1), (0,0,.2,1)])
        keep, ratio, anchor = review_engine.box_roi_membership(box, duplicate, .3)
        self.assertFalse(keep)
        self.assertFalse(anchor)
        self.assertAlmostEqual(ratio, .2)
        overlapping = camera_for([(0,0,.2,1), (.1,0,.3,1)])
        keep, ratio, _ = review_engine.box_roi_membership(box, overlapping, .35)
        self.assertFalse(keep)
        self.assertAlmostEqual(ratio, .3)
        disjoint = camera_for([(0,0,.06,1), (.1,0,.16,1)])
        keep, ratio, _ = review_engine.box_roi_membership(box, disjoint, .1)
        self.assertTrue(keep)
        self.assertAlmostEqual(ratio, .12)
        self.assertFalse(review_engine.box_roi_membership(box, disjoint, .13)[0])
        concave = {'regions': [{'points_normalized': [[0,0],[1,0],[1,.25],[.25,.25],[.25,1],[0,1]]}]}
        keep, ratio, _ = review_engine.box_roi_membership(box, concave, .44)
        self.assertFalse(keep)
        self.assertAlmostEqual(ratio, .4375)
        self.assertTrue(review_engine.box_roi_membership(box, concave, .43)[0])

    def test_hybrid_threshold_validation_and_equality(self):
        camera = {'regions': [{'points_normalized': [[0,0],[.1,0],[.1,1],[0,1]]}]}
        self.assertTrue(review_engine.box_roi_membership([0,0,1,1], camera, .1)[0])
        for threshold in [0, -.1, 1.1, float('nan'), float('inf')]:
            with self.subTest(threshold=threshold):
                with self.assertRaisesRegex(ValueError, 'min-overlap-ratio'):
                    review_engine.box_roi_membership([0,0,1,1], camera, threshold)

    def test_review_checkpoint_persists_hybrid_threshold_and_rejects_change(self):
        self.image()
        args = self.args()
        args.min_overlap_ratio = .1
        with patch.dict(sys.modules,self.modules):
            review_engine.run(args)
        config = json.loads((args.output/'run.json').read_text())
        self.assertEqual(config['count_rule'],review_engine.COUNT_RULE)
        self.assertEqual(config['min_overlap_ratio'],.1)
        # Same policy resumes without another model prediction.
        with patch.dict(sys.modules,self.modules):
            review_engine.run(args)
        self.assertEqual(FakeModel.calls,1)
        args.min_overlap_ratio = .2
        with self.assertRaisesRegex(ValueError,'rule/threshold changed'):
            review_engine.run(args)
        config['count_rule'] = engine.COUNT_RULE
        (args.output/'run.json').write_text(json.dumps(config))
        with self.assertRaisesRegex(ValueError,'rule/threshold changed'):
            review_engine.check_counting_checkpoint(args.output,.1)

    def test_concave_overlap_matches_rectangle_union(self):
        # Independent oracle: this U is exactly three rectangles.
        polygon = [[0,0],[1,0],[1,1],[.75,1],[.75,.25],[.25,.25],[.25,1],[0,1]]
        parts = [(0,0,1,.25), (0,.25,.25,1), (.75,.25,1,1)]
        rng = random.Random(42)
        for _ in range(300):
            x1, x2 = sorted((rng.uniform(-.25,1.25), rng.uniform(-.25,1.25)))
            y1, y2 = sorted((rng.uniform(-.25,1.25), rng.uniform(-.25,1.25)))
            expected = any(min(x2,bx2) > max(x1,bx1) and min(y2,by2) > max(y1,by1)
                           for bx1,by1,bx2,by2 in parts)
            for module in (engine, review_engine):
                self.assertEqual(module.box_overlaps_polygon((x1,y1,x2,y2), polygon), expected)

    def test_diagonal_boundary_contact_has_no_area(self):
        triangle = [[0,0],[1,0],[0,1]]
        for module in (engine, review_engine):
            self.assertFalse(module.box_overlaps_polygon([.25,.75,.5,1], triangle))
            self.assertTrue(module.box_overlaps_polygon([.25,.75-1e-12,.5,1], triangle))

    def test_review_batch_and_preview_use_configured_threshold(self):
        self.image()
        args = self.args()
        args.min_overlap_ratio = .9
        with patch.dict(sys.modules,self.modules):
            with patch.object(review_engine,'save_review_preview', wraps=review_engine.save_review_preview) as preview:
                review_engine.run(args)
        self.assertEqual(self.rows()[0]['total_vehicles'],'3')
        self.assertEqual(preview.call_args.args[-1],.9)

    def test_review_preview_and_gallery_use_hybrid_rule(self):
        self.image()
        args = self.args()
        args.min_overlap_ratio = .1
        with patch.dict(sys.modules,self.modules):
            review_engine.run(args)
        camera = self.roi_data['cameras'][0]
        image = Image.new('RGB',(100,100),'white')
        result = FakeModel('').predict([image], classes=[0,1,2,3])[0]
        counts, _ = review_engine.filter_boxes(result, camera, [0,1,2,3])
        row = self.rows()[0]
        target = self.root/'output/previews'/f"{row['id']}.jpg"
        review_engine.save_review_preview(image, camera, result, counts, FakeModel.names,
                                          target, {'timestamp':row['timestamp']})
        with Image.open(target) as preview:
            self.assertEqual(preview.size, (200,215))
        gallery = review_engine.build_review_gallery(self.root/'output')
        self.assertIn('Điểm đáy giữa', gallery.read_text())
        self.assertIn('10.0%', gallery.read_text())
        manifest = json.loads((self.root/'output/review_manifest.json').read_text())
        self.assertEqual(manifest[0]['total_vehicles'], 4)

    def test_legacy_rule_cannot_load_or_resume(self):
        self.image()
        self.run_engine(self.args())
        legacy = 'bottom_center_inside_or_on_boundary_of_polygon_union'
        with closing(sqlite3.connect(self.root/'output/counts.sqlite')) as db:
            config = json.loads(db.execute("SELECT value FROM metadata WHERE key='config'").fetchone()[0])
            config['count_rule'] = legacy
            db.execute("UPDATE metadata SET value=? WHERE key='config'", (json.dumps(config,sort_keys=True),))
            db.commit()
        with self.assertRaisesRegex(ValueError, 'Configuration changed'):
            self.run_engine(self.args())
        self.roi_data['count_rule'] = legacy
        self.write_roi()
        with self.assertRaisesRegex(ValueError, 'count_rule'):
            engine.load_rois(self.roi)

    def test_approved_config_and_self_intersection_required(self):
        for edit in ['global','camera','geometry']:
            with self.subTest(edit=edit):
                data = json.loads(json.dumps(self.roi_data))
                if edit=='global':
                    data['review_status']='draft'
                elif edit=='camera':
                    data['cameras'][0]['review_status']='draft'
                else:
                    data['cameras'][0]['regions'][0]['points_normalized'] = [
                        [0,0],[1,1],[0,1],[1,0]]
                self.roi.write_text(json.dumps(data))
                with self.assertRaises(ValueError):
                    engine.load_rois(self.roi)

    def test_repository_approved_rois_are_valid(self):
        path = Path(__file__).parents[1]/'configs/camera_rois.approved.json'
        cameras, _, _ = engine.load_rois(path)
        self.assertEqual(len(cameras),28)

    def test_unknown_camera_stops_without_counts(self):
        other = self.source/'unknown'
        other.mkdir()
        Image.new('RGB',(100,100)).save(other/'20261114_120000.jpg')
        with self.assertRaisesRegex(ValueError,'No approved ROI'):
            self.run_engine(self.args())
        self.assertEqual(self.rows(),[])
        self.assertEqual(FakeModel.calls,0)

    def test_changed_input_weights_threshold_and_roi_reject_resume(self):
        image = self.image()
        self.run_engine(self.args())
        with self.assertRaisesRegex(ValueError,'Configuration changed'):
            self.run_engine(self.args('--conf','.3'))
        self.weights.write_bytes(b'changed weights')
        with self.assertRaisesRegex(ValueError,'Configuration changed'):
            self.run_engine(self.args())
        self.weights.write_bytes(b'test weights')
        self.roi_data['cameras'][0]['regions'][0]['points_normalized'][0]=[.1,.1]
        self.write_roi()
        with self.assertRaisesRegex(ValueError,'Configuration changed'):
            self.run_engine(self.args())
        self.roi_data['cameras'][0]['regions'][0]['points_normalized'][0]=[.2,.2]
        self.write_roi()
        image.write_bytes(b'changed image')
        with self.assertRaisesRegex(ValueError,'Input changed'):
            self.run_engine(self.args())

    def test_wrong_aspect_ratio_rolls_back(self):
        self.image()
        Image.new('RGB',(200,100)).save(self.camera/'20261114_120013.jpg')
        with self.assertRaisesRegex(ValueError,'aspect ratio'):
            self.run_engine(self.args())
        self.assertEqual(self.rows(),[])

    def test_runtime_failure_rolls_back_entire_batch(self):
        self.image()
        (self.camera/'20261114_120013.jpg').write_bytes(b'broken')
        with patch.object(FakeModel,'predict',side_effect=RuntimeError('OOM')):
            with self.assertRaisesRegex(RuntimeError,'OOM'):
                self.run_engine(self.args())
        self.assertEqual(self.rows(),[])
        self.run_engine(self.args())
        self.assertEqual(len(self.rows()),2)

    def test_local_limit_resume_and_error_retry(self):
        for second in ['00','13','26']:
            self.image(f'20261114_1200{second}.jpg')
        self.run_engine(self.args('--limit','1'))
        self.assertEqual(len(self.rows()),1)
        self.run_engine(self.args())
        self.assertEqual(len(self.rows()),3)
        with closing(sqlite3.connect(self.root/'output/counts.sqlite')) as db:
            db.execute("UPDATE counts SET status='error',total=NULL,counts=NULL")
            db.commit()
        self.run_engine(self.args('--retry-errors'))
        self.assertTrue(all(r['status']=='ok' for r in self.rows()))

    def test_disjoint_shards_cover_source(self):
        for second in ['00','13','26','39']:
            self.image(f'20261114_1200{second}.jpg')
        ids = []
        for shard in [0,1]:
            args = self.args('--num-shards','2','--shard-index',str(shard))
            args.output = self.root/f'shard-{shard}'
            self.run_engine(args)
            with (args.output/'counts.csv').open() as f:
                ids.append({r['id'] for r in csv.DictReader(f)})
        self.assertFalse(ids[0] & ids[1])
        self.assertEqual(len(ids[0] | ids[1]),4)

    def test_empty_source_rejected(self):
        with self.assertRaisesRegex(ValueError,'No images found'):
            self.run_engine(self.args())

    def test_raw_download_prefetch_is_bounded_and_obeys_limit(self):
        args = self.args('--workers','2','--download-buffer','3',hf=True)
        files = [f'cam1/20261114_1200{i:02d}.jpg' for i in range(10)]
        downloads = []
        next_ready = threading.Event()
        def download(repo,source,**kwargs):
            downloads.append(source)
            target = Path(kwargs['local_dir'])/Path(source).name
            target.write_bytes(b'compressed image bytes')
            if source==files[1]:
                next_ready.set()
            return str(target)
        with closing(engine.open_database(self.root/'download-db',{})) as db:
            rows = engine.raw_hf_records(args,db,'owner/repo','commit1',files,download)
            try:
                self.assertEqual(next(rows)['source'],files[0])
                # The next image is downloaded even while the caller has not
                # requested the next record (e.g. it is running GPU inference).
                self.assertTrue(next_ready.wait(timeout=2))
            finally:
                rows.close()
            self.assertLessEqual(len(downloads),args.download_buffer+1)
            downloads.clear()
            limited = list(engine.raw_hf_records(args,db,'owner/repo','commit1',files,download,limit=1))
            self.assertEqual([r['source'] for r in limited],[files[0]])
            self.assertEqual(downloads,[files[0]])

    def test_download_tuning_preserves_checkpoint_configuration(self):
        self.image()
        self.run_engine(self.args())
        original = json.loads((self.root/'output/run.json').read_text())
        self.run_engine(self.args('--workers','8','--download-buffer','64'))
        self.assertEqual(FakeModel.calls,1)
        self.assertEqual(json.loads((self.root/'output/run.json').read_text()),original)

    def test_live_backup_only_committed_rows_and_resume(self):
        self.image()
        self.run_engine(self.args())
        output = self.root/'output'
        backup = self.root/'drive-backup'
        with closing(sqlite3.connect(output/'counts.sqlite')) as writer:
            item = engine.record('', '', 'cam1/not_committed.jpg', 0, 'cam1',
                                 '2026-11-14T12:00:13+07:00', None)
            engine.save_count(writer,item,None,'ok',{0:99})
            self.assertTrue(writer.in_transaction)
            self.assertTrue(engine.backup_checkpoint(output,backup))
            self.assertTrue(writer.in_transaction)
            with closing(sqlite3.connect(backup/'counts.sqlite')) as saved:
                self.assertEqual(saved.execute('SELECT total FROM counts').fetchall(),[(4,)])
            writer.rollback()
        with (backup/'counts.csv').open() as f:
            rows = list(csv.DictReader(f))
        self.assertEqual([r['total_vehicles'] for r in rows],['4'])
        self.assertTrue((backup/'previews').is_dir())
        restored = self.root/'restored'
        shutil.copytree(backup,restored)
        args = self.args()
        args.output = restored
        self.run_engine(args)
        self.assertEqual(FakeModel.calls,1)
        self.assertFalse(list(backup.rglob('*.tmp')))

    def test_failed_backup_keeps_previous_database(self):
        self.image()
        self.run_engine(self.args())
        output = self.root/'output'
        backup = self.root/'drive-backup'
        engine.backup_checkpoint(output,backup)
        previous = (backup/'counts.sqlite').read_bytes()
        self.image('20261114_120013.jpg')
        self.run_engine(self.args())
        copy = shutil.copy2
        def failing_copy(source,target,*args,**kwargs):
            if Path(source).name=='counts.sqlite':
                raise OSError('Drive copy interrupted')
            return copy(source,target,*args,**kwargs)
        with patch.object(engine.shutil,'copy2',side_effect=failing_copy):
            with self.assertRaisesRegex(OSError,'Drive copy interrupted'):
                engine.backup_checkpoint(output,backup)
        self.assertEqual((backup/'counts.sqlite').read_bytes(),previous)
        self.assertFalse(list(backup.rglob('*.tmp')))
        engine.backup_checkpoint(output,backup)
        with closing(sqlite3.connect(backup/'counts.sqlite')) as db:
            self.assertEqual(db.execute('SELECT count(*) FROM counts').fetchone()[0],2)
        (backup/'run.json').write_text('{}')
        with self.assertRaisesRegex(ValueError,'Backup configuration differs'):
            engine.backup_checkpoint(output,backup)

    def test_hourly_schedule_retries_backup_failures(self):
        periodic = engine.PeriodicCheckpoint(self.root/'output',self.root/'backup')
        self.assertEqual(periodic.interval_seconds,3600)
        periodic._stop = SimpleNamespace(wait=Mock(side_effect=[False,False,True]))
        with patch.object(engine,'backup_checkpoint',side_effect=[OSError('Drive offline'),True]) as backup:
            with self.assertLogs(engine.LOG,level='ERROR') as messages:
                periodic._worker()
        self.assertEqual(backup.call_count,2)
        self.assertEqual([c.args for c in periodic._stop.wait.call_args_list],[(3600,)]*3)
        self.assertIn('Periodic checkpoint failed',messages.output[0])

    def test_periodic_thread_stops_before_final_backup(self):
        called = threading.Event()
        periodic = engine.PeriodicCheckpoint(self.root/'output',self.root/'backup',.01)
        with patch.object(engine,'backup_checkpoint',side_effect=lambda *args:called.set()):
            periodic.start()
            try:
                self.assertTrue(called.wait(timeout=2))
            finally:
                periodic.stop()
        self.assertFalse(periodic._thread.is_alive())
        for interval in [0,-1,float('nan'),float('inf')]:
            with self.assertRaises(ValueError):
                engine.PeriodicCheckpoint(self.root/'output',self.root/'backup',interval)

    def test_hf_raw_and_parquet_limit_resume(self):
        import pyarrow as pa
        import pyarrow.parquet as pq
        stream = io.BytesIO()
        Image.new('RGB',(100,100)).save(stream,format='JPEG')
        content = stream.getvalue()
        shard = self.root/'source.parquet'
        pq.write_table(pa.Table.from_pylist([
            {'image':{'bytes':content,'path':'cam1/20261114_120000.jpg'}},
            {'image':{'bytes':b'broken','path':'cam1/20261114_120013.jpg'}},
            {'image':{'bytes':content,'path':'cam1/20261114_120026.jpg'}},
        ]),shard)
        for mode in ['raw','parquet']:
            with self.subTest(mode=mode):
                output = self.root/'output'
                if output.exists():
                    shutil.rmtree(output)
                revisions = []
                class API:
                    def __init__(self,**kwargs): pass
                    def repo_info(self,*args,**kwargs): return SimpleNamespace(sha='commit1')
                    def list_repo_files(self,*args,**kwargs):
                        revisions.append(kwargs['revision'])
                        return ['data/train.parquet'] if mode=='parquet' else [
                            f'cam1/20261114_1200{s}.jpg' for s in ['00','13','26']]
                def download(repo,source,**kwargs):
                    target = Path(kwargs['local_dir'])/Path(source).name
                    if mode=='parquet':
                        shutil.copy2(shard,target)
                    else:
                        target.write_bytes(b'broken' if '120013' in source else content)
                    return str(target)
                self.modules['huggingface_hub'] = SimpleNamespace(
                    HfApi=API,hf_hub_download=download)
                self.run_engine(self.args('--limit','1',hf=True))
                self.assertEqual(len(self.rows()),1)
                self.run_engine(self.args(hf=True))
                rows = self.rows()
                self.assertEqual([r['status'] for r in rows],['ok','error','ok'])
                self.assertEqual([r['total_vehicles'] for r in rows],['4','','4'])
                calls = FakeModel.calls
                self.run_engine(self.args(hf=True))
                self.assertEqual(FakeModel.calls,calls)
                self.assertEqual(revisions,['commit1']*3)


if __name__ == '__main__':
    unittest.main()
