import os
import os.path as op
import torch
import numpy as np
import random
import time


from datasets import build_dataloader
from processor.processor import do_train, do_inference
from utils.checkpoint import Checkpointer
from utils.iotools import save_train_configs
from utils.logger import setup_logger
from solver import build_optimizer, build_lr_scheduler
from model import build_model
from utils.metrics import Evaluator
from utils.options import get_args
from utils.comm import get_rank, synchronize

import warnings
warnings.filterwarnings("ignore")

def set_seed(seed=0):
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = True


if __name__ == '__main__':
    args = get_args()
    set_seed(1+get_rank())
    name = args.name

    num_gpus = int(os.environ["WORLD_SIZE"]) if "WORLD_SIZE" in os.environ else 1
    args.distributed = num_gpus > 1

    if args.distributed:
        args.local_rank = int(os.environ.get('LOCAL_RANK', 0))
        torch.cuda.set_device(args.local_rank)
        torch.distributed.init_process_group(backend="nccl", init_method="env://")
        synchronize()
    
    device = f"cuda:{args.local_rank}" if args.distributed else "cuda"
    if not args.resume:
        cur_time = time.strftime("%Y%m%d_%H%M%S", time.localtime())
        args.output_dir = op.join(args.output_dir, args.dataset_name, f'{cur_time}_{name}_{args.loss_names}')
    logger = setup_logger('CONQUER', save_dir=args.output_dir, if_train=args.training, distributed_rank=get_rank())
    logger.info("Using {} GPUs".format(num_gpus))
    logger.info(str(args).replace(',', '\n'))
    save_train_configs(args.output_dir, args)
    if not os.path.isdir(args.output_dir+'/img'):
        os.makedirs(args.output_dir+'/img', exist_ok=True)
    # get image-text pair datasets dataloader

    # if 'ICFG-PEDES' not in args.dataset_name: #fixed
    #     args.val_dataset = 'val'
        
    if not args.training:
        # Pure inference mode (--test flag), only rank 0 runs inference
        test_img_loader, test_txt_loader, num_classes = build_dataloader(args)
        model = build_model(args, num_classes)
        logger.info('Total params: %2.fM' % (sum(p.numel() for p in model.parameters()) / 1000000.0))
        model.to(device)
        checkpointer = Checkpointer(model)
        if args.resume:
            checkpointer.load(f=args.resume_ckpt_file)
        logger.info(f"===================>start inference")
        if get_rank() == 0:
            do_inference(model, test_img_loader, test_txt_loader, dataset_name=args.dataset_name, coco_eval_mode=args.coco_eval_mode)
    else:
        train_loader, val_img_loader, val_txt_loader, num_classes = build_dataloader(args)
        model = build_model(args, num_classes)
        logger.info('Total params: %2.fM' % (sum(p.numel() for p in model.parameters()) / 1000000.0))
        model.to(device)
        print(f'[Rank {get_rank()}] model on {device}', flush=True)

        if args.distributed:
            model = torch.nn.parallel.DistributedDataParallel(
                model,
                device_ids=[args.local_rank],
                output_device=args.local_rank,
                find_unused_parameters=True,
            )
        print(f'[Rank {get_rank()}] DDP wrapped', flush=True)
        optimizer = build_optimizer(args, model)
        print(f'[Rank {get_rank()}] optimizer built', flush=True)
        scheduler = build_lr_scheduler(args, optimizer)

        is_master = get_rank() == 0
        checkpointer = Checkpointer(model, optimizer, scheduler, args.output_dir, is_master)
        evaluator = Evaluator(val_img_loader, val_txt_loader, dataset_name=args.dataset_name, coco_eval_mode=args.coco_eval_mode)

        start_epoch = 1
        if args.resume:
            checkpoint = checkpointer.resume(args.resume_ckpt_file)
            start_epoch = checkpoint['epoch']
            args._resume_best_top1 = checkpoint.get('best_top1', 0.0)
            logger.info(f"===================>resume from epoch {start_epoch}, best_top1={args._resume_best_top1}")

        print(f'[Rank {get_rank()}] entering do_train', flush=True)
        train_completed = do_train(start_epoch, args, model, train_loader, evaluator, optimizer, scheduler, checkpointer)

        # test
        if not train_completed:
            logger.warning("Training stopped early due to non-finite loss. Skipping final test stage.")
            raise SystemExit(1)

        logger.info(f"===================>start test")
        args.training = False
        test_img_loader, test_txt_loader, num_classes = build_dataloader(args)

        best_ckpt = op.join(args.output_dir, 'best.pth')
        if os.path.exists(best_ckpt):
            model = build_model(args, num_classes)
            checkpointer = Checkpointer(model)
            checkpointer.load(f=best_ckpt)
            model = model.cuda()
            do_inference(model, test_img_loader, test_txt_loader, dataset_name=args.dataset_name, coco_eval_mode=args.coco_eval_mode)
     
