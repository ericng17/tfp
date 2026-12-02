import csv
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from PIL import Image

from scripts import benchmark_yolo_models as bench


class BenchmarkTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.names = {0:'2-wheel vehicles',1:'bus',2:'car',3:'truck'}
        self.names26 = {0:'2-wheels vehicle',1:'car',2:'truck',3:'bus'}

    def test_model_class_orders_are_canonicalized(self):
        self.assertEqual(bench.class_mapping(self.names)[1], 'bus')
        self.assertEqual(bench.class_mapping(self.names26)[1], 'car')
        with self.assertRaises(ValueError):
            bench.class_mapping({0:'vehicle'})

    def test_remap_labels_for_native_validation(self):
        path = self.root/'source/images/val/frame.jpg'
        path.parent.mkdir(parents=True)
        Image.new('RGB',(100,100)).save(path)
        label = bench.label_path(path)
        label.parent.mkdir(parents=True)
        label.write_text('1 0.5 0.5 0.2 0.4\n2 0.3 0.3 0.1 0.1\n')
        objects = bench.load_labels(label, bench.class_mapping(self.names))
        bench.stage_validation([dict(path=path, labels=objects)], self.names26, self.root/'staged')
        lines = (self.root/'staged/labels/val/00000000.txt').read_text().splitlines()
        self.assertTrue(lines[0].startswith('3 '))  # bus changed 1 -> 3
        self.assertTrue(lines[1].startswith('1 '))  # car changed 2 -> 1
        self.assertTrue((self.root/'staged/images/val/00000000.jpg').samefile(path))

    def test_missing_label_is_not_assumed_empty(self):
        with self.assertRaises(FileNotFoundError):
            bench.load_labels(self.root/'absent.txt',bench.class_mapping(self.names))
        path = self.root/'empty.txt'
        path.write_text('')
        self.assertEqual(bench.load_labels(path,bench.class_mapping(self.names)),[])

    def test_duplicate_gt_is_removed_like_native_validator(self):
        path=self.root/'duplicate.txt'
        path.write_text('1 .5 .5 .2 .2\n1 .5 .5 .2 .2\n')
        with self.assertWarns(UserWarning):
            labels=bench.load_labels(path,bench.class_mapping(self.names))
        self.assertEqual(len(labels),1)

    def test_detection_matching_is_class_aware_and_one_to_one(self):
        gt = [dict(cls='bus',box=[0,0,1,1])]
        predictions = [dict(cls='bus',box=[0,0,1,1],score=.9),
                       dict(cls='bus',box=[0,0,1,1],score=.8),
                       dict(cls='car',box=[0,0,1,1],score=.7)]
        self.assertEqual(bench.match_predictions(predictions,gt),(1,2,0))
        row = bench.count_diagnostics(predictions,gt,.85)
        self.assertEqual((row['count_error'],row['FP'],row['FN']),(0,0,0))
        self.assertEqual(bench.count_diagnostics(predictions,gt,.95)['count_error'],-1)

    def test_class_error_can_exist_with_perfect_total_count(self):
        predictions = [dict(cls='car',box=[0,0,1,1],score=.9)]
        labels = [dict(cls='bus',box=[0,0,1,1])]
        row = bench.count_diagnostics(predictions,labels,.35)
        self.assertEqual(row['count_abs_error'],0)
        self.assertEqual(row['class_count_abs_error'],.5)
        self.assertEqual((row['TP'],row['FP'],row['FN']),(0,1,1))

    def test_roi_uses_existing_hybrid_union_rule(self):
        camera = dict(camera_id='cam', reference_size=[100,100],
                      regions=[dict(points_normalized=[[.2,.2],[.8,.2],[.8,.8],[.2,.8]])])
        predictions = [dict(cls='car',box=[.4,.1,.6,.5],score=.9),
                       dict(cls='car',box=[.8,.1,1.,.5],score=.9)]
        result = bench.roi_predictions(predictions,camera,.1)
        self.assertEqual([p['in_roi'] for p in result],[True,False])

    def test_camera_sampling_reproducible_and_rejects_cropped_aspect(self):
        folder = self.root/'source/cam'
        folder.mkdir(parents=True)
        cameras = {'cam':dict(reference_size=[100,50])}
        for i in range(10):
            Image.new('RGB',(100,50)).save(folder/f'{i}.jpg')
        first,missing = bench.sample_cameras(folder.parent,cameras,3,42)
        second,_ = bench.sample_cameras(folder.parent,cameras,3,42)
        self.assertEqual(first,second)
        self.assertEqual(len(first),3)
        self.assertEqual(missing,[])
        Image.new('RGB',(100,100)).save(folder/'0.jpg')
        with self.assertRaisesRegex(ValueError,'aspect ratio'):
            bench.sample_cameras(folder.parent,cameras,20,42)

    def test_end_to_end_with_fake_models(self):
        import shapely.geometry  # Load compiled dependencies before patch.dict restores sys.modules.
        import yaml
        source = self.root/'source/cam'
        source.mkdir(parents=True)
        Image.new('RGB',(100,100)).save(source/'frame.jpg')
        config = dict(schema_version=1,review_status='approved',missing_cameras=[],
            count_rule=bench.roi.ROI_GEOMETRY_RULE, cameras=[dict(camera_id='cam',
            review_status='approved',reference_size=[100,100],
            regions=[dict(points_normalized=[[.2,.2],[.8,.2],[.8,.8],[.2,.8]])])])
        roi_path=self.root/'roi.json'
        roi_path.write_text(json.dumps(config))
        weights=[]
        for name in ('a','b'):
            path=self.root/f'{name}.pt'
            path.write_bytes(b'fake weights')
            weights.extend(['--model',f'{name}={path}'])
        tensor=lambda x: SimpleNamespace(cpu=lambda:SimpleNamespace(tolist=lambda:x))
        calls=[]
        names=self.names26
        class Model:
            task='detect'
            def __init__(self,path):
                self.names=names
            def predict(self,source,**kwargs):
                calls.append(kwargs)
                return [SimpleNamespace(orig_shape=(100,100), boxes=SimpleNamespace(
                    xyxy=tensor([[40,10,60,50],[80,10,100,50]]),cls=tensor([1,3]),
                    conf=tensor([.9,.8]))) for _ in source]
        modules={'torch':SimpleNamespace(__version__='fake',cuda=SimpleNamespace(is_available=lambda:False)),
                 'ultralytics':SimpleNamespace(__version__='fake',YOLO=Model)}
        output=self.root/'output'
        args=bench.parser().parse_args(weights+['--data','','--source',str(source.parent),
            '--roi',str(roi_path),'--output',str(output),'--device','cpu'])
        with patch.dict('sys.modules',modules):
            bench.run(args)
        with (output/'a_roi_counts.csv').open() as stream:
            rows=list(csv.DictReader(stream))
        self.assertEqual((rows[0]['car'],rows[0]['bus'],rows[0]['total']),('1','0','1'))
        self.assertTrue((output/'review.html').is_file())
        self.assertFalse((output/'detection_summary.csv').exists())
        self.assertIn('no ground truth',json.loads((output/'run.json').read_text())['interpretation'])
        self.assertTrue(all(c['rect'] is False and c['quantize']==32 for c in calls))

        # Exercise the labelled branch, including actual staged native-ID labels.
        data=self.root/'dataset'
        image=data/'images/val/frame.jpg'
        image.parent.mkdir(parents=True)
        Image.new('RGB',(100,100)).save(image)
        label=bench.label_path(image)
        label.parent.mkdir(parents=True)
        label.write_text('1 .5 .3 .2 .4\n')  # bus in source mapping
        data_yaml=data/'data.yaml'
        data_yaml.write_text(yaml.safe_dump(dict(val='images/val',names=self.names)))
        def validate(model,**kwargs):
            staged_label=Path(kwargs['data']).parent/'labels/val/00000000.txt'
            self.assertTrue(staged_label.read_text().startswith('3 '))  # bus in model mapping
            self.assertEqual(kwargs['conf'],.001)
            return SimpleNamespace(box=SimpleNamespace(map50=.8,map=.6,mp=.7,mr=.9))
        Model.val=validate
        args.data=str(data_yaml)
        args.output=str(self.root/'labelled_output')
        with patch.dict('sys.modules',modules):
            bench.run(args)
        with (Path(args.output)/'count_summary.csv').open() as stream:
            summary=list(csv.DictReader(stream))
        self.assertEqual(len(summary),10)  # 2 models x 5 thresholds
        self.assertEqual(float(summary[0]['count_MAE']),1.)
        self.assertEqual(int(summary[0]['FP']),2)
        self.assertEqual(int(summary[0]['FN']),1)
        self.assertTrue((Path(args.output)/'detection_summary.csv').exists())


if __name__ == '__main__':
    unittest.main()
