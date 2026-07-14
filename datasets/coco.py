import json
import os
import os.path as op
import zipfile
from typing import Dict, List

from .bases import BaseDataset


class COCO(BaseDataset):
    dataset_dir = 'coco'

    def __init__(self, root='', verbose=True):
        super(COCO, self).__init__()
        default_dataset_dir = op.join(root, self.dataset_dir)
        if op.exists(op.join(default_dataset_dir, 'annotations')):
            self.dataset_dir = default_dataset_dir
        else:
            self.dataset_dir = root
        self.annotations_dir = op.join(self.dataset_dir, 'annotations')

        self.train_anno_path = op.join(self.annotations_dir, 'captions_train2014.json')
        self.val_anno_path = op.join(self.annotations_dir, 'captions_val2014.json')
        self.test_anno_path = self.val_anno_path
        self.karpathy_json_path = self._resolve_karpathy_json(root)
        self.karpathy_zip_path = self._resolve_karpathy_zip(root)

        self.train_img_dir = self._resolve_image_dir('train2014')
        self.val_img_dir = self._resolve_image_dir('val2014')
        self.test_img_dir = self.val_img_dir

        self._check_before_run()

        if self.karpathy_json_path is not None or self.karpathy_zip_path is not None:
            karpathy_annos = self._load_karpathy_anno()
            self.train, self.train_id_container = self._process_karpathy_split(karpathy_annos, {'train', 'restval'}, training=True)
            self.val, self.val_id_container = self._process_karpathy_split(karpathy_annos, {'val'}, training=False)
            self.test, self.test_id_container = self._process_karpathy_split(karpathy_annos, {'test'}, training=False)
            # show_dataset_info() expects train_annos/val_annos/test_annos for image counts
            self.train_annos = self.train
            self.val_annos = self.val['image_pids']
            self.test_annos = self.test['image_pids']
        else:
            self.train_annos = self._load_anno(self.train_anno_path)
            self.val_annos = self._load_anno(self.val_anno_path)
            self.test_annos = self._load_anno(self.test_anno_path)

            self.train, self.train_id_container = self._process_anno(self.train_annos, self.train_img_dir, training=True)
            self.val, self.val_id_container = self._process_anno(self.val_annos, self.val_img_dir, training=False)
            self.test, self.test_id_container = self._process_anno(self.test_annos, self.test_img_dir, training=False)

        if verbose:
            self.logger.info('=> COCO Images and Captions are loaded')
            self.show_dataset_info()

    def _resolve_image_dir(self, split_name: str):
        candidates = [
            op.join(self.dataset_dir, split_name),
            op.join(self.dataset_dir, 'images', split_name),
        ]
        for path in candidates:
            if op.exists(path):
                return path
        return candidates[0]

    def _resolve_karpathy_json(self, root: str):
        # Search relative to this source file (self-contained package)
        _pkg_dir = op.dirname(op.dirname(op.abspath(__file__)))
        candidates = [
            op.join(self.dataset_dir, 'dataset_coco.json'),
            op.join(root, 'data', 'coco', 'dataset_coco.json'),
            op.join(root, 'dataset_coco.json'),
            op.join(_pkg_dir, 'data', 'coco', 'dataset_coco.json'),
        ]
        for path in candidates:
            if op.exists(path):
                return path
        return None

    def _resolve_karpathy_zip(self, root: str):
        _pkg_dir = op.dirname(op.dirname(op.abspath(__file__)))
        candidates = [
            op.join(_pkg_dir, 'data', 'coco', 'caption_datasets.zip'),
            op.join(_pkg_dir, 'data', 'coco', 'caption_datasets (1).zip'),
            op.join(root, 'caption_datasets (1).zip'),
            op.join(root, 'caption_datasets.zip'),
        ]
        # walk up from root to find the zip in parent directories
        cur = root
        for _ in range(5):
            cur = op.dirname(cur)
            if not cur or cur == '/':
                break
            candidates.append(op.join(cur, 'caption_datasets (1).zip'))
            candidates.append(op.join(cur, 'caption_datasets.zip'))
        for path in candidates:
            if op.exists(path):
                return path
        return None

    def _load_anno(self, anno_path: str):
        with open(anno_path, 'r') as f:
            return json.load(f)

    def _load_karpathy_anno(self):
        if self.karpathy_json_path is not None:
            with open(self.karpathy_json_path, 'r') as f:
                return json.load(f)
        with zipfile.ZipFile(self.karpathy_zip_path, 'r') as zf:
            return json.loads(zf.read('dataset_coco.json'))

    def _process_karpathy_split(self, anno_json: Dict, split_names, training=False):
        images = [img for img in anno_json['images'] if img['split'] in split_names]
        sorted_image_ids = sorted(int(img['cocoid']) for img in images)
        pid_map = {image_id: idx for idx, image_id in enumerate(sorted_image_ids)}
        pid_container = set()

        if training:
            dataset = []
            for image in images:
                image_id = int(image['cocoid'])
                pid = pid_map[image_id]
                pid_container.add(pid)
                img_path = op.join(self.dataset_dir, image['filepath'], image['filename'])
                for sent in image['sentences']:
                    dataset.append((pid, pid, img_path, sent['raw']))
            return dataset, pid_container

        image_pids = []
        img_paths = []
        caption_pids = []
        captions = []

        for image in sorted(images, key=lambda x: int(x['cocoid'])):
            image_id = int(image['cocoid'])
            pid = pid_map[image_id]
            pid_container.add(pid)
            image_pids.append(pid)
            img_paths.append(op.join(self.dataset_dir, image['filepath'], image['filename']))
            for sent in image['sentences']:
                caption_pids.append(pid)
                captions.append(sent['raw'])

        dataset = {
            'image_pids': image_pids,
            'img_paths': img_paths,
            'caption_pids': caption_pids,
            'captions': captions,
        }
        return dataset, pid_container

    def _process_anno(self, anno_json: Dict, image_dir: str, training=False):
        images = {image['id']: image['file_name'] for image in anno_json['images']}
        sorted_image_ids = sorted(images.keys())
        pid_map = {image_id: idx for idx, image_id in enumerate(sorted_image_ids)}
        pid_container = set()

        if training:
            dataset = []
            for anno in anno_json['annotations']:
                image_id = int(anno['image_id'])
                pid = pid_map[image_id]
                pid_container.add(pid)
                img_name = images.get(image_id)
                if img_name is None:
                    continue
                img_path = op.join(image_dir, img_name)
                dataset.append((pid, pid, img_path, anno['caption']))
            return dataset, pid_container

        image_pids = []
        img_paths = []
        caption_pids = []
        captions = []

        for image in anno_json['images']:
            pid = pid_map[int(image['id'])]
            pid_container.add(pid)
            image_pids.append(pid)
            img_paths.append(op.join(image_dir, image['file_name']))

        annotations_by_image: Dict[int, List[str]] = {}
        for anno in anno_json['annotations']:
            annotations_by_image.setdefault(int(anno['image_id']), []).append(anno['caption'])

        for image_id in sorted_image_ids:
            pid = pid_map[image_id]
            for caption in annotations_by_image.get(image_id, []):
                caption_pids.append(pid)
                captions.append(caption)

        dataset = {
            'image_pids': image_pids,
            'img_paths': img_paths,
            'caption_pids': caption_pids,
            'captions': captions,
        }
        return dataset, pid_container

    def _check_before_run(self):
        required_paths = [
            self.dataset_dir,
            self.annotations_dir,
            self.train_img_dir,
            self.val_img_dir,
        ]
        if self.karpathy_json_path is None and self.karpathy_zip_path is None:
            required_paths.extend([
                self.train_anno_path,
                self.val_anno_path,
            ])
        for path in required_paths:
            if not op.exists(path):
                raise RuntimeError("'{}' is not available".format(path))
