import os.path as op
from typing import List
import json

from utils.iotools import read_json
from .bases import BaseDataset


class Flickr30k(BaseDataset):
    """
    Flickr30k Dataset adapted for CONQUER
    
    Original Flickr30k is an image-text retrieval dataset.
    We adapt it to work with CONQUER's person search framework.
    
    Dataset statistics:
    ### images: ~31,000
    ### captions: 5 per image
    """
    dataset_dir = 'flickr30k'

    def __init__(self, root='', verbose=True):
        super(Flickr30k, self).__init__()
        self.dataset_dir = op.join(root, self.dataset_dir)
        self.img_dir = op.join(self.dataset_dir, 'images/')

        self.train_anno_path = op.join(self.dataset_dir, 'dataset_flickr30k_train.json')
        self.test_anno_path = op.join(self.dataset_dir, 'dataset_flickr30k_test.json')
        self.val_anno_path = op.join(self.dataset_dir, 'dataset_flickr30k_val.json')
        
        self._check_before_run()

        self.train_annos = self._load_anno(self.train_anno_path)
        self.test_annos = self._load_anno(self.test_anno_path)
        self.val_annos = self._load_anno(self.val_anno_path)

        self.train, self.train_id_container = self._process_anno(self.train_annos, training=True)
        self.test, self.test_id_container = self._process_anno(self.test_annos)
        self.val, self.val_id_container = self._process_anno(self.val_annos)

        if verbose:
            self.logger.info("=> Flickr30k Images and Captions are loaded")
            self.show_dataset_info()

    def _load_anno(self, anno_path: str):
        """Load Flickr30k annotation file"""
        with open(anno_path, 'r') as f:
            annos = json.load(f)
        return annos

    def _process_anno(self, annos: List[dict], training=False):
        """
        Process Flickr30k annotations to CONQUER format
        For Flickr30k, we use imgid as pid since each image is unique
        """
        pid_container = set()
        if training:
            dataset = []
            for anno in annos:
                # Use imgid as pid for Flickr30k
                pid = int(anno['imgid'])
                pid_container.add(pid)
                
                # Get image filename from annotation
                img_name = anno['filename']
                img_path = op.join(self.img_dir, img_name)
                
                # Process all sentences for this image
                for sent in anno['sentences']:
                    caption = sent['raw']
                    dataset.append((pid, anno['imgid'], img_path, caption))
            
            return dataset, pid_container
        else:
            dataset = {}
            img_paths = []
            captions = []
            image_pids = []
            caption_pids = []
            
            for anno in annos:
                pid = int(anno['imgid'])
                pid_container.add(pid)
                
                # Get image filename from annotation
                img_name = anno['filename']
                img_path = op.join(self.img_dir, img_name)
                
                img_paths.append(img_path)
                image_pids.append(pid)
                
                # Process all sentences for this image
                for sent in anno['sentences']:
                    caption = sent['raw']
                    captions.append(caption)
                    caption_pids.append(pid)
            
            dataset = {
                "image_pids": image_pids,
                "img_paths": img_paths,
                "caption_pids": caption_pids,
                "captions": captions
            }
            return dataset, pid_container

    def _check_before_run(self):
        """Check if all files are available before going deeper"""
        if not op.exists(self.dataset_dir):
            raise RuntimeError("'{}' is not available".format(self.dataset_dir))
        if not op.exists(self.img_dir):
            raise RuntimeError("'{}' is not available".format(self.img_dir))
        if not op.exists(self.train_anno_path):
            raise RuntimeError("'{}' is not available".format(self.train_anno_path))
        if not op.exists(self.test_anno_path):
            raise RuntimeError("'{}' is not available".format(self.test_anno_path))
        if not op.exists(self.val_anno_path):
            raise RuntimeError("'{}' is not available".format(self.val_anno_path))
