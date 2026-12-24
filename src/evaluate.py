import argparse
from pathlib import Path

import torch
from mmengine.config import Config
from PIL import Image
from torch.utils.data import DataLoader
from tqdm import tqdm

from dataloader.SVI_Sate_base_loader import DatasetLoader
from metric.iou import IoU
from models.s2dbnet import S2DB_Net


@torch.no_grad()
def evaluate(cfg, checkpoint, output):
    device = torch.device("cuda")
    dataset = DatasetLoader(cfg.data, split=cfg.data.val_split)
    loader = DataLoader(dataset, batch_size=1, num_workers=cfg.training_setting.n_workers)
    cfg.model.svi_backbone.pretrained = None
    cfg.model.sate_backbone.init_cfg = None
    model = S2DB_Net(cfg.model, device).to(device)
    state = torch.load(checkpoint, map_location="cpu")["model_state"]
    model.load_state_dict({key.removeprefix("module."): value for key, value in state.items()})
    model.eval()

    output.mkdir(parents=True, exist_ok=True)
    metrics = IoU(cfg.model.n_obj_classes)
    for sate, svi, target, names in tqdm(loader):
        logits, mask = model(svi.to(device), sate.to(device))
        prediction = logits.argmax(dim=1).cpu()
        mask = mask.cpu()
        metrics.add(prediction[mask], target.long()[mask])
        Image.fromarray((prediction[0] * 255).byte().numpy()).save(output / names[0])

    iou, miou, acc, recalls, recall, precisions, precision = metrics.value()
    lines = [f"mIoU {miou:.4f}  accuracy {acc:.4f}  mRecall {recall:.4f}  mPrecision {precision:.4f}"]
    for i, name in enumerate(("background", "pavement")):
        p, r = precisions[i], recalls[i]
        f1 = 2 * p * r / (p + r) if p + r else 0.0
        lines.append(f"{name}  IoU {iou[i]:.4f}  recall {r:.4f}  precision {p:.4f}  F1 {f1:.4f}")
    report = "\n".join(lines)
    print(report)
    (output / "evaluation_log.txt").write_text(report + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate S2DB-Net")
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--out_dir", type=Path, default=Path("output"))
    args = parser.parse_args()
    cfg = Config.fromfile(args.config)
    evaluate(cfg, args.checkpoint, args.out_dir / "vis" / cfg.name_experiment)
