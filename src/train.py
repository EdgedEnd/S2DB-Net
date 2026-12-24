import datetime
import os
import time
import torch
import random
import argparse
import numpy as np

import torch.multiprocessing as mp
from pathlib import Path
from torch.utils import data
import torch.distributed as distrib
from torch.utils.tensorboard import SummaryWriter
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DistributedSampler

# Data loader
from dataloader.SVI_Sate_base_loader import DatasetLoader

from models.s2dbnet import S2DB_Net

# Utilities
from mmengine.config import Config
from utils.semmap_loss import SemmapLoss
from metric import averageMeter
from metric.iou import IoU
from utils.logger import get_logger


def train(rank, world_size, cfg):
    device = torch.device("cuda", rank)
    torch.cuda.set_device(device)
    torch.manual_seed(cfg.get("seed", 1337))
    torch.cuda.manual_seed(cfg.get("seed", 1337))
    np.random.seed(cfg.get("seed", 1337))
    random.seed(cfg.get("seed", 1337))

    # Initialize distributed training
    master_port = int(os.environ.get("MASTER_PORT", 8750))
    master_addr = os.environ.get("MASTER_ADDR", "127.0.0.1")
    tcp_store = torch.distributed.TCPStore(
        master_addr, master_port, world_size, rank == 0
    )
    torch.distributed.init_process_group(
        'nccl', store=tcp_store, rank=rank, world_size=world_size
    )

    if rank == 0:
        writer = SummaryWriter(log_dir=cfg["logdir"])
        logger = get_logger(cfg["logdir"])

    t_loader = DatasetLoader(cfg["data"], split=cfg['data']['train_split'])
    v_loader = DatasetLoader(cfg['data'], split=cfg["data"]["val_split"])

    t_sampler = DistributedSampler(t_loader)
    v_sampler = DistributedSampler(v_loader, shuffle=False)

    if rank == 0:
        print(f"Training samples: {len(t_loader.files_sate)}, validation samples: {len(v_loader.files_sate)}")

    trainloader = data.DataLoader(
        t_loader,
        batch_size=cfg["training_setting"]["batch_size"] // world_size,
        num_workers=cfg["training_setting"]["n_workers"],
        drop_last=True,
        pin_memory=True,
        sampler=t_sampler,
        multiprocessing_context='fork',
    )

    valloader = data.DataLoader(
        v_loader,
        batch_size=cfg["training_setting"]["batch_size"] // world_size,
        num_workers=cfg["training_setting"]["n_workers"],
        pin_memory=True,
        drop_last=True,
        sampler=v_sampler,
        multiprocessing_context='fork',
    )

    cfg_model = cfg['model']
    model = S2DB_Net(cfg_model, device)
    model = model.to(device)

    model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[rank], find_unused_parameters=True)

    model_parameters = filter(lambda p: p.requires_grad, model.parameters())
    params = sum([np.prod(p.size()) for p in model_parameters])


    # Setup optimizer, lr_scheduler and loss function
    optimizer_params = {k: v for k, v in cfg["training_setting"]["optimizer"].items() if k != "name"}
    optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), **optimizer_params)

    if rank == 0:
        logger.info("Using optimizer {}".format(optimizer))

    lr_decay_lambda = lambda epoch: cfg['training_setting']['scheduler']['lr_decay_rate'] ** (
                epoch // cfg["training_setting"]['scheduler']['lr_epoch_per_decay'])
    scheduler = LambdaLR(optimizer, lr_lambda=lr_decay_lambda)

    # 初始化训练和验证指标。
    obj_running_metrics = IoU(cfg['model']['n_obj_classes'])
    obj_running_metrics_val = IoU(cfg['model']['n_obj_classes'])
    obj_running_metrics.reset()
    obj_running_metrics_val.reset()
    val_loss_meter = averageMeter()
    time_meter = averageMeter()

    # setup Loss
    loss_fn = SemmapLoss()
    loss_fn = loss_fn.to(device=device)

    if rank == 0:
        logger.info("Using loss {}".format(loss_fn))

    start_iter = 0
    start_epoch = 0
    best_iou = -100.0

    if cfg["training_setting"]["resume"] is not None:
        if os.path.isfile(cfg["training_setting"]["resume"]):
            if rank == 0:
                logger.info(
                    "Loading model and optimizer from checkpoint '{}'".format(cfg["training_setting"]["resume"])
                )
            checkpoint = torch.load(cfg["training_setting"]["resume"], map_location="cpu")
            model_state = checkpoint["model_state"]
            model.load_state_dict(model_state)
            optimizer.load_state_dict(checkpoint["optimizer_state"])
            scheduler.load_state_dict(checkpoint["scheduler_state"])
            start_epoch = checkpoint["epoch"]
            start_iter = checkpoint["iter"]
            best_iou = checkpoint['best_iou']
        else:
            raise FileNotFoundError(cfg.training_setting.resume)

    elif cfg['training_setting']['load_model'] is not None:
        checkpoint = torch.load(cfg["training_setting"]["load_model"], map_location="cpu")
        model_state = checkpoint['model_state']
        model.load_state_dict(model_state)
        if rank == 0:
            logger.info("Loaded model weights from '%s'", cfg["training_setting"]["load_model"])

    if rank == 0:
        print("Trainable parameters:", params)
        logger.info("Starting S2DB_Net training")

    iter = start_iter
    torch.autograd.set_detect_anomaly(True)


    for epoch in range(start_epoch, cfg["training_setting"]["epochs"], 1):

        t_sampler.set_epoch(epoch)

        for batch in trainloader:

            iter += 1
            start_ts = time.time()
            img_sate_norm, img_svi_norm, semmap_gt, file_sate = batch

            model.train()
            optimizer.zero_grad()
            svi_pred, sate_pred, semmap_pred, observed_masks = model(
                img_svi_norm.to(device), img_sate_norm.to(device)
            )
            semmap_gt = semmap_gt.long().to(device)
            
            if observed_masks.any():

                loss_svi = loss_fn(semmap_gt, svi_pred, observed_masks)
                loss_sate = loss_fn(semmap_gt, sate_pred, observed_masks)
                loss_fusion = loss_fn(semmap_gt, semmap_pred, observed_masks)

                loss = (loss_svi + loss_sate + loss_fusion) / 3
 
                loss.backward()
                optimizer.step()

                semmap_pred = semmap_pred.permute(0, 2, 3, 1)

                masked_semmap_gt = semmap_gt[observed_masks]
                masked_semmap_pred = semmap_pred[observed_masks]
                
                obj_gt = masked_semmap_gt.detach()
                obj_pred = masked_semmap_pred.data.max(-1)[1].detach()
                obj_running_metrics.add(obj_pred, obj_gt)

                if rank == 0:
                    grad_norm_svi_backbone = 0
                    grad_norm_svi_neck = 0
                    grad_norm_svi_processer = 0
                    grad_norm_svi_total = 0
                    grad_norm_sate_total = 0

                    for p in model.module.svi_encoder_backbone.parameters():
                        if p.grad is not None:
                            grad_norm_svi_backbone += p.grad.data.norm(2).item() ** 2

                    for p in model.module.svi_encoder_neck.parameters():
                        if p.grad is not None:
                            grad_norm_svi_neck += p.grad.data.norm(2).item() ** 2

                    for p in model.module.svi_encoder_processer.parameters():
                        if p.grad is not None:
                            grad_norm_svi_processer += p.grad.data.norm(2).item() ** 2

                    # 街景分支的梯度 L2 范数涵盖 backbone、neck 和 processer 三个模块。
                    grad_norm_svi_total = (grad_norm_svi_backbone + grad_norm_svi_neck + grad_norm_svi_processer) ** 0.5

                    # 卫星分支只统计 sate_encoder_backbone 的梯度 L2 范数。
                    for p in model.module.sate_encoder_backbone.parameters():
                        if p.grad is not None:
                            grad_norm_sate_total += p.grad.data.norm(2).item() ** 2
                    grad_norm_sate_total = grad_norm_sate_total ** 0.5

                    writer.add_scalar("gradients/svi_backbone_l2_norm", grad_norm_svi_backbone ** 0.5, iter)
                    writer.add_scalar("gradients/svi_neck_l2_norm", grad_norm_svi_neck ** 0.5, iter)
                    writer.add_scalar("gradients/svi_processer_l2_norm", grad_norm_svi_processer ** 0.5, iter)
                    writer.add_scalar("gradients/svi_total_l2_norm", grad_norm_svi_total, iter)
                    writer.add_scalar("gradients/sate_total_l2_norm", grad_norm_sate_total, iter)

            time_meter.update(time.time() - start_ts)

            if (iter % cfg["training_setting"]["print_interval"] == 0):
                conf_metric = obj_running_metrics.conf_metric.conf
                conf_metric = torch.FloatTensor(conf_metric)
                conf_metric = conf_metric.to(device)
                distrib.all_reduce(conf_metric)
                distrib.all_reduce(loss)
                distrib.all_reduce(loss_svi)
                distrib.all_reduce(loss_sate)
                distrib.all_reduce(loss_fusion)

                loss /= world_size
                loss_svi /= world_size
                loss_sate /= world_size
                loss_fusion /= world_size

                if (rank == 0):
                    conf_metric = conf_metric.cpu().numpy()
                    conf_metric = conf_metric.astype(np.int32)
                    tmp_metrics = IoU(cfg['model']['n_obj_classes'])
                    tmp_metrics.reset()
                    tmp_metrics.conf_metric.conf = conf_metric
                    per_class_IoU, mIoU, acc, _, mRecall, _, mPrecision = tmp_metrics.value()

                    writer.add_scalar("train_metrics/mIoU", mIoU, iter)
                    writer.add_scalar("train_metrics/mRecall", mRecall, iter)
                    writer.add_scalar("train_metrics/mPrecision", mPrecision, iter)
                    writer.add_scalar("train_metrics/Overall_Acc", acc, iter)
                    writer.add_scalar("train_loss/loss", loss, iter)
                    writer.add_scalar("train_loss/loss_svi", loss_svi, iter)
                    writer.add_scalar("train_loss/loss_sate", loss_sate, iter)
                    writer.add_scalar("train_loss/loss_fusion", loss_fusion, iter)
                    for class_idx, class_iou in enumerate(per_class_IoU):
                        writer.add_scalar(f"train_metrics/Class_{class_idx}_IoU", class_iou, iter)


                    fmt_str = "Iter: {:d} == Epoch [{:d}/{:d}] == Loss: {:.4f} == mIoU: {:.4f} == mRecall:{:.4f} == mPrecision:{:.4f} == Overall_Acc:{:.4f} == lr:{:.4f} == Time: {:.4f}s"
                    logger.info(
                        fmt_str.format(iter, epoch, cfg["training_setting"]["epochs"], loss.item(), mIoU, mRecall, mPrecision, acc,
                                       optimizer.param_groups[0]["lr"], time_meter.avg))


        scheduler.step()
        if (epoch + 1) % cfg["training_setting"]["val_interval"] == 0:
            if rank == 0:
                logger.info("Val on epoch {}".format(epoch + 1))
            val_loss_meter = averageMeter()
            val_metrics = IoU(cfg['model']['n_obj_classes'])
            val_metrics.reset()

            model.eval()
            with torch.no_grad():
                for val_batch in valloader:
                    img_sate_norm, img_svi_norm, semmap_gt, file_sate = val_batch

                    semmap_pred, observed_masks = model(img_svi_norm.to(device), img_sate_norm.to(device))

                    semmap_gt = semmap_gt.long().to(device)

                    if observed_masks.any():
                        loss = loss_fn(semmap_gt, semmap_pred, observed_masks)
                        val_loss_meter.update(loss.item())

                        semmap_pred = semmap_pred.permute(0, 2, 3, 1)
                        masked_semmap_gt = semmap_gt[observed_masks]
                        masked_semmap_pred = semmap_pred[observed_masks]

                        obj_gt = masked_semmap_gt.detach()
                        obj_pred = masked_semmap_pred.data.max(-1)[1].detach()
                        val_metrics.add(obj_pred, obj_gt)

                # 计算验证集指标
                val_conf_metric = val_metrics.conf_metric.conf
                val_conf_metric = torch.FloatTensor(val_conf_metric).to(device)
                distrib.all_reduce(val_conf_metric)
                val_conf_metric = val_conf_metric.cpu().numpy()
                val_conf_metric = val_conf_metric.astype(np.int32)

                tmp_metrics = IoU(cfg['model']['n_obj_classes'])
                tmp_metrics.reset()
                tmp_metrics.conf_metric.conf = val_conf_metric
                per_class_val_IoU, val_mIoU, val_acc, _, val_mRecall, _, val_mPrecision = tmp_metrics.value()

                # 记录验证集指标
                if rank == 0:
                    writer.add_scalar("val_metrics/mIoU", val_mIoU, iter)
                    writer.add_scalar("val_metrics/mRecall", val_mRecall, iter)
                    writer.add_scalar("val_metrics/mPrecision", val_mPrecision, iter)
                    writer.add_scalar("val_metrics/Overall_Acc", val_acc, iter)
                    for class_idx, class_iou in enumerate(per_class_val_IoU):
                        writer.add_scalar(f"val_metrics/Class_{class_idx}_IoU", class_iou, iter)

                    improved = val_mIoU > best_iou
                    best_iou = max(best_iou, val_mIoU)
                    state = {
                        "epoch": epoch + 1,
                        "best_iou": best_iou,
                        "iter": iter,
                        "model_state": model.state_dict(),
                        "optimizer_state": optimizer.state_dict(),
                        "scheduler_state": scheduler.state_dict(),
                        "latest_iou": val_mIoU,
                    }
                    if improved:
                        torch.save(state, Path(cfg.checkpoint_dir) / "best.pkl")
                    torch.save(state, Path(cfg.checkpoint_dir) / "latest.pkl")

        val_loss_meter.reset()
        obj_running_metrics_val.reset()
        obj_running_metrics.reset()


    if rank == 0:
        writer.close()
    distrib.destroy_process_group()

if __name__ == "__main__":

    # 输入参数
    parser = argparse.ArgumentParser(description="config")
    parser.add_argument(
        "--config",
        required=True,
        help="Configuration file to use",
    )

    parser.add_argument(
        "--out_dir",
        type=str,
        default="./output",
        help="Output directory for logs and checkpoints",
    )


    # 解析参数，读取配置文件
    args = parser.parse_args()
    cfg = Config.fromfile(args.config)
    world_size = cfg.training_setting.world_size
    if not 1 <= world_size <= torch.cuda.device_count():
        raise ValueError(f"训练需要 {world_size} 张 GPU，当前可见 {torch.cuda.device_count()} 张")
    if cfg.training_setting.batch_size != world_size:
        raise ValueError("每张 GPU 使用一个样本，请将 batch_size 和 world_size 设为相同值")

    name_expe = cfg['name_experiment']

    run_id = datetime.datetime.now().strftime('%Y-%m-%d-%H-%M-%S')

    logdir = os.path.join(args.out_dir, "runs", name_expe, str(run_id))
    chkptdir = os.path.join(args.out_dir, "checkpoints", name_expe, str(run_id))


    cfg['checkpoint_dir'] = chkptdir
    cfg['logdir'] = logdir
    

    print("RUNDIR: {}".format(logdir))
    Path(logdir).mkdir(parents=True, exist_ok=True)
    cfg.dump(os.path.join(logdir, "config.py"))

    print("CHECKPOINTDIR: {}".format(chkptdir))
    Path(chkptdir).mkdir(parents=True, exist_ok=True)

    mp.spawn(train,
             args=(world_size, cfg),
             nprocs=world_size,
             join=True)
