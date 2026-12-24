<h2 align="center">S²DB-Net: Urban sidewalk detection via a cross-view joint segmentation method using satellite and street-view imagery</h2>
<p align="center">
  <b>ISPRS Journal of Photogrammetry and Remote Sensing</b> | 2026
  <br>
  <a href="https://www.sciencedirect.com/science/article/pii/S0924271626003503?ref=pdf_download&fr=RR-2&rr=a219d519092ceb6d">[Paper]</a> |
  <a href="https://github.com/EdgedEnd/S2DB-Net">[Code]</a> |
  <a href="https://huggingface.co/datasets/edged/CV-Sidewalk">[Dataset]</a> |
  <a href="docs/installation.md">[Installation]</a>
</p>

![Architecture](figs/S2DB-Net.png)

## 📣 News

- **[2026/12/24] Code release.** We have open-sourced the [S²DB-Net model](src/models/s2dbnet.py), [training script](src/train.py), [evaluation script](src/evaluate.py) and [city configurations](src/configs) for New York City, Berlin and Seattle.
- **[2026/12/24] Dataset release.** [CV-Sidewalk](https://huggingface.co/datasets/edged/CV-Sidewalk) is now publicly available on Hugging Face with 53,225 samples from New York City, Berlin and Seattle.
- **[2026/7/22]** Our paper is now officially online in ISPRS Journal of Photogrammetry and Remote Sensing.

## 📝 Abstract

Urban sidewalks are essential infrastructure for pedestrian mobility, and accurate acquisition of sidewalk geographic data is crucial for sustainable urban development. However, existing sidewalk detection methods based on satellite images commonly suffer from occlusions caused by street trees, buildings, and other urban structures, leading to discontinuities and omissions in the detection results. To address this issue, we propose S²DB-Net, a satellite and street-view dual-branch network informed by cross-view imaging geometry and geospatial alignment mechanism for urban sidewalk detection. Considering the imaging geometry differences between street-view and satellite images, we introduce an Implicit Perspective Transformation (IPT) module that transforms features from the street-view perspective to a bird's eye view (BEV) perspective via feature sampling and aggregation, aiming to align the feature spatial distributions across different perspectives and enhance fusion performance. Furthermore, leveraging the inherent geographic range consistency between perspectives, we design an auxiliary loss supervision structure, which mitigates the model's over-reliance on a single branch during the training process.

## 🚀 Quick Start

### Installation

The [installation guide](docs/installation.md) covers the Linux environment, GPU requirements, CUDA extension build and verification. Run the commands below from the repository root after installation.

### CV-Sidewalk

CV-Sidewalk pairs a satellite image and a street-view panorama of the same location with a binary sidewalk mask in the satellite view. The [dataset repository](https://huggingface.co/datasets/edged/CV-Sidewalk) provides the satellite images, masks and lists of matching panorama filenames. Obtain the panorama JPEGs separately from an authorized source.

### Dataset Preparation

Train one model per city using the [shared 256 × 256 BEV configuration](src/configs/_base_/s2dbnet.py). Set `data.root` to the city directory containing `train/` and `val/`. The default paths are [New York](src/configs/newyork.py) (`data/newyork`), [Berlin](src/configs/berlin.py) (`data/berlin`) and [Seattle](src/configs/seattle.py) (`data/seattle`).

Within each split, use the same identifier for all three files.

- `images/sate_pavement/<id>.png` — 256 × 256 RGB satellite image.
- `images/svi_pavement/<id>.jpg` — 1024 × 512 RGB panorama (width × height).
- `<gt_folder>/<id>.png` — 256 × 256 single-channel mask with 0 for background and 1 or 255 for sidewalk.

Set `data.gt_folder` to the mask directory name. New York and Berlin default to `gt_pavement_final`, and Seattle defaults to `gt_pavement`. For example, if you extract the Berlin files under `data/Berlin/` with masks in `gt_pavement/`, use this line in [berlin.py](src/configs/berlin.py).

```python
data = dict(root="data/Berlin", gt_folder="gt_pavement")
```

### Checkpoints

Training starts from two pretrained backbones. Place the VMamba-T checkpoint at `checkpoints/vssmtiny_dp01_ckpt_epoch_292.pth` and the MSCAN-B checkpoint at `checkpoints/mscan_b.pth`.

Evaluation only needs a trained S²DB-Net checkpoint for the selected city and the corresponding validation split. Public download links for the city checkpoints are pending. The paths below are local examples.

### Training

Choose one city per run. The default schedule trains for 40 epochs using four GPUs and one sample per GPU. AdamW starts at a learning rate of 0.00005 and the scheduler multiplies it by 0.7 every 10 epochs. The loss averages the street-view, satellite and fusion cross-entropy terms.

```bash
python src/train.py --config src/configs/newyork.py
python src/train.py --config src/configs/berlin.py
python src/train.py --config src/configs/seattle.py
```

To use one GPU, add `training_setting = dict(world_size=1, batch_size=1)` to the city file. This changes the global batch size. The training script starts one process per GPU.

Run `tensorboard --logdir output/runs` to monitor training. Each run stores its resolved configuration with the logs and writes `best.pkl` (highest validation mIoU) and `latest.pkl` under `output/checkpoints/<experiment>/<run>/`. To continue a run created by this training script, add the following override to the city configuration, replacing the path with your own.

```python
training_setting = dict(resume="output/checkpoints/S2DBNet_NewYork/<run>/latest.pkl")
```

### Evaluation

Use the checkpoint produced by the matching city configuration. Replace `<run>` with the timestamp of your training run.

```bash
python src/evaluate.py --config src/configs/newyork.py --checkpoint "output/checkpoints/S2DBNet_NewYork/<run>/best.pkl"
python src/evaluate.py --config src/configs/berlin.py --checkpoint "output/checkpoints/S2DBNet_Berlin/<run>/best.pkl"
python src/evaluate.py --config src/configs/seattle.py --checkpoint "output/checkpoints/S2DBNet_Seattle/<run>/best.pkl"
```

The evaluator writes binary PNG masks (0 for background and 255 for sidewalk) and `evaluation_log.txt` to `output/vis/<experiment>/`. The log reports mean IoU across classes, overall pixel accuracy, mean recall and mean precision, plus IoU, recall, precision and F1 for each class. Use a separate `--out_dir` for each checkpoint to keep predictions from multiple runs.

## 🤝 Citation

If you find this work useful, please cite our paper:

```bibtex
@article{lin2026urban,
  title={Urban sidewalk detection via a cross-view joint segmentation method using satellite and street-view imagery},
  author={Lin, Yi and Li, Weijia and Yu, Jinhua and Ye, Junyan and He, Jun and Zhang, Xiang},
  journal={ISPRS Journal of Photogrammetry and Remote Sensing},
  volume={240},
  pages={16--30},
  year={2026},
  publisher={Elsevier}
}
```

## 📄 License

The S²DB-Net source code is released under the [MIT License](LICENSE). See the [CV-Sidewalk dataset page](https://huggingface.co/datasets/edged/CV-Sidewalk) for data access and attribution information.

## 🙏 Acknowledgements

This work builds upon several excellent open-source projects:

- [OneBEV](https://github.com/JeffWang987/OneBEV) — BEV transformation baseline
- [OpenMMLab](https://github.com/open-mmlab) — Training framework (MMEngine, MMSegmentation)
