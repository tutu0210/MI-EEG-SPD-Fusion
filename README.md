# MI-EEG-SPD-Fusion

Source code for **Motor Imagery EEG Decoding by Fusing Pretrained Spatiotemporal Representations and SPD Manifold Representations**.

The framework combines a pretrained MIRepNet encoder for spatiotemporal EEG representations with a trainable projection of log-covariance features for symmetric positive definite (SPD) manifold representations. During training, the discriminative feedback modulation module (DFMM) uses the scores from two auxiliary classifiers to scale the branch gradients. The fusion classifier uses both representations to predict the motor imagery class.

## Data and pretrained weights

| Dataset | Task used in the study | Subjects | Data source |
| --- | --- | ---: | --- |
| Jeong2020 | Forward arm reach, cup grasp, and leftward wrist rotation | 25 | [GigaScience Database](https://doi.org/10.5524/100788), `EEG_ConvertedData.tar.gz` |
| AlexMI | Right hand and both feet | 8 | [Zenodo](https://doi.org/10.5281/zenodo.806022) |

Download the datasets separately. The AlexMI experiments use only the right-hand and both-feet imagery trials. Obtain the pretrained checkpoint from the [MIRepNet project](https://github.com/staraink/MIRepNet) and place it at `weight/MIRepNet.pth`, or pass its path with `--pretrain_path`.

## Environment

Use Python with PyTorch, NumPy, SciPy, scikit-learn, and einops for the main training scripts. The `AlexMI2.py` conversion script also uses MNE.

```bash
python -m pip install torch numpy scipy scikit-learn einops mne
```

## Prepare the inputs

For each dataset, place the preprocessed trials in `X.npy` with shape `[trials, channels, samples]`. Store one class label and one positive integer subject ID per trial in `labels.npy` and `subjects.npy`, respectively, using the same trial order in all arrays. Use the channel order described in the paper and retain 20 channels for Jeong2020 and 16 for AlexMI.

The default input directories are `data/3ClassMI` and `data/AlexMI2`. The raw archives use different formats and need preprocessing before training. For AlexMI FIF recordings, `AlexMI2.py` provides a conversion example that writes MATLAB arrays. Set the local paths and `FS_OUT = 250` for the study's sampling rate, then export the preprocessed trials, labels, and subject IDs to the NumPy files above.

Generate `riem_features.npy` from the trial arrays before running a fusion experiment.

```bash
python prepare_riem_features.py --data_dir data/3ClassMI
python prepare_riem_features_alexmi2.py --data_dir data/AlexMI2
```

## Run the full model

Run the corresponding script from the repository root after preparing the input arrays and checkpoint. These commands use the scripts' default within-subject five-fold settings. Run either script with `--help` to see the available options.

```bash
python c_finetune_3_riem_train80_ogm_5fold_eafix.py --data_dir data/3ClassMI --pretrain_path weight/MIRepNet.pth
python c_finetune_alexmi2_riem_train80_ogm_5fold_eafix.py --data_dir data/AlexMI2 --pretrain_path weight/MIRepNet.pth
```

The training scripts write fold results, out-of-fold predictions, and subject-level summaries to the run directory. Set `--output_dir` to choose a destination and `--aux_weight` to vary the auxiliary loss weight. The `model/` directory contains model components, `utils/` contains supporting code, and `jiaocha/` contains separate comparison experiments.

