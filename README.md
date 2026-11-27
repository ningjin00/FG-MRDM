# FG-MRDM

**Frequency-Guided Mean-Reverting Diffusion Model for SAR Fusion-Based Cloud Removal**

Jin Ning, Lipeng Song, Wei Tan, Chengqiang Zhao, and Bin Duo

FG-MRDM reconstructs cloud-free optical satellite imagery from a cloudy optical image and a paired synthetic aperture radar (SAR) observation.

- **Frequency-Guided SAR Structural Diffusion Restoration (FSDR)** uses high-frequency SAR structure to modulate the diffusion mean.
- **Frequency-Aware SAR Denoising Structural Guidance (DSG)** combines SAR and optical features to form the denoising condition.
- **Bottleneck Skip Fusion (BSF)** uses the decoder features and noise condition to select encoder skip features.

This repository accompanies the FG-MRDM manuscript. The source code and pretrained checkpoints will be released here once the release files are finalized; run the installation, training, and evaluation commands below from the repository root once the source files are available.

## Repository layout

```text
FG-MRDM/
├── run.py                       # Training and evaluation entry point
├── configs/
│   ├── smile/                   # SMILE-CR training and evaluation YAMLs
│   ├── sen12/                   # SEN12MS-CR training and evaluation YAMLs
│   └── profiles.json            # Dataset-specific launcher settings
├── implementations/
│   ├── shared/                  # Diffusion model, FSDR, DSG, BSF, and loss
│   ├── smile/                   # SMILE-CR data loader and entry points
│   └── sen12/                   # SEN12MS-CR data loader and entry points
├── scripts/                     # Environment and component checks
├── docs/                        # Data setup, configuration, and code map
├── checkpoints/                 # Checkpoint placement instructions
├── requirements-torch.txt
├── requirements.txt
└── LICENSE
```

Both dataset profiles use the shared model implementation. Their data adapters and input and output channel counts follow the respective sensors.

## Installation

The reference environment uses Linux, Python 3.10, and the CUDA 12.8 wheels for PyTorch 2.9.0 and torchvision 0.24.0. The package versions are recorded in `environment/reference_versions.json`.

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-torch.txt
python -m pip install -r requirements.txt
python scripts/check_environment.py
```

Select the PyTorch wheels that match your GPU and driver if you use a different CUDA setup.

## Prepare the datasets

Obtain the imagery from the dataset providers and keep the original train, validation, and test splits.

| Dataset | Inputs and target | Patches used by the loader |
| --- | --- | --- |
| [SMILE-CR](https://www.kaggle.com/datasets/yuxiawhu/smile-cr) · [CRformer paper](https://doi.org/10.1016/j.jag.2024.103793) | Two Sentinel-1 SAR channels and six Landsat-8 optical bands | Four non-overlapping 128 × 128 patches covering the upper-left 256 × 256 region of each 512 × 512 image |
| [SEN12MS-CR](https://patricktum.github.io/cloud_removal/sen12mscr/) | Two Sentinel-1 SAR channels and thirteen Sentinel-2 optical bands | Native 256 × 256 patches |

### SMILE-CR

Each split has the same four folders. The cloudy optical image, SAR image, cloud-free optical reference, and mask for a sample share a TIFF basename.

```text
SMILE-CR/
├── TrainData/
│   ├── CloudLandsat_2020/*.tif
│   ├── Sentinel-1_2020-De/*.tif
│   ├── Landsat-8_2020/*.tif
│   └── Mask/*.tif
├── ValData/                      # Same four subdirectories
└── TestData/                     # Same four subdirectories
```

The dataset adapter retains the spatial variation of the supplied SAR values in `[0, 1]` before rescaling the model inputs. It reads the four crop origins `(0,0)`, `(0,128)`, `(128,0)`, and `(128,128)` in row and column order.

### SEN12MS-CR

Keep the original seasonal directories and region-of-interest (ROI) subdirectories. The three modalities are organized by season and ROI, as shown for spring.

```text
SEN12MS-CR/
├── ROIs1158_spring_s1/
│   └── s1_<roi>/*.tif
├── ROIs1158_spring_s2/
│   └── s2_<roi>/*.tif
└── ROIs1158_spring_s2_cloudy/
    └── s2_cloudy_<roi>/*.tif
```

The same layout applies to summer (`ROIs1868`), fall (`ROIs1970`), and winter (`ROIs2017`). Keep the original TIFF names so the loader can match the corresponding files. The loader selects the split by ROI. See `docs/DATA.md` for the full folder layout.

On first use, the loader writes a split index named `all_<split>_paths.pkl` in the SEN12MS-CR root. Use a writable root and rebuild the index if you move the dataset, since its entries contain absolute paths.

## Training

Point `--data-root` to the corresponding dataset root and choose a new or empty output directory. Both supplied training YAMLs set the training batch size to 4.

```bash
python run.py --dataset smile --mode train \
  --data-root /path/to/SMILE-CR --output outputs/smile_train

python run.py --dataset sen12 --mode train \
  --data-root /path/to/SEN12MS-CR --output outputs/sen12_train
```

These commands start fresh training. The default YAMLs are `configs/smile/train.yaml` and `configs/sen12/train.yaml`. Use `--config` to supply a different YAML or `--dry-run` to inspect how the launcher resolves the command without starting training.

## Checkpoints

Use a checkpoint and configuration that match the selected dataset. Place it in `checkpoints/` or another local directory and pass its path with `--checkpoint`. Checkpoint download links will be listed here when available.

## Evaluation

The commands below show example local checkpoint paths. The default evaluation configurations are `configs/smile/evaluate.yaml` and `configs/sen12/evaluate.yaml`.

```bash
python run.py --dataset smile --mode evaluate \
  --data-root /path/to/SMILE-CR --checkpoint checkpoints/fgmrdm_smile.ckpt \
  --output outputs/smile_eval

python run.py --dataset sen12 --mode evaluate \
  --data-root /path/to/SEN12MS-CR --checkpoint checkpoints/fgmrdm_sen12.ckpt \
  --output outputs/sen12_eval
```

The supplied evaluation YAMLs enable EMA and use five sampling steps. The launcher defaults to seed 3407 and an evaluation batch size of 1. Use `--max-samples 4` to check the first four patches or `--indices 0,1` to export PNGs for the first two samples. The default `--max-samples 0` evaluates the full test split.

Use `--dry-run` to inspect an evaluation command once the dataset directory and checkpoint file are in place.

Both evaluators score all optical bands and save the following files.

| Output | Contents |
| --- | --- |
| `invocation.json` | Launcher command, configuration path, and runtime options |
| `metrics.json` | Summary PSNR, SSIM, MAE, SAM in degrees, and RMSE |
| `per_sample_metrics.csv` | Sample identifiers and per-patch scores |
| `qualitative_smile/` or `qualitative_sen12/` | PNG exports for the requested indices |

In `metrics.json`, `PSNR` is calculated from the squared error pooled over the evaluated pixels. `Mean_patch_PSNR` is the arithmetic mean of the individual patches' PSNR values. Keep the checkpoint, effective YAML, sample list, and metric output together to reproduce a run. The supplied profiles set `anchor_gamma` (`lambda_f`) to 0.37 and `anchor_threshold_k` (`k_s`) to 0.87. To reproduce a particular archived run, supply that run's matching configuration with `--config`.

## Citation

```bibtex
@unpublished{ning_fg_mrdm,
  title  = {Frequency-Guided Mean-Reverting Diffusion Model for {SAR} Fusion-Based Cloud Removal},
  author = {Ning, Jin and Song, Lipeng and Tan, Wei and Zhao, Chengqiang and Duo, Bin},
  note   = {Manuscript}
}
```

## Acknowledgments and license

FG-MRDM builds on [EMRDM](https://github.com/Ly403/EMRDM), [k-diffusion](https://github.com/crowsonkb/k-diffusion), and [generative-models](https://github.com/Stability-AI/generative-models). The upstream code also retains material credited to [utae-paps](https://github.com/VSainteuf/utae-paps). The SEN12MS-CR data loader draws on [UnCRtainTS](https://github.com/PatrickTUM/UnCRtainTS) and [SEN12MS-CR-TS](https://github.com/PatrickTUM/SEN12MS-CR-TS). The source tree retains the GNU Affero General Public License v3.0 and upstream notices in `LICENSE`, `THIRD_PARTY_NOTICES.md`, and `licenses/`.

This work was supported by the National Natural Science Foundation of China under Grant 42501487.

## Contact

For questions about the project, contact [Bin Duo](mailto:duobin@cdut.edu.cn) or [Jin Ning](mailto:ningjin@cdut.edu.cn).
