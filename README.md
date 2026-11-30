# CNN-VO: Displacement prediction using CNN from event cameras

A convolutional network that estimates camera motion from event-camera data. Given the events recorded over a short time window, it predicts the camera's 6-DoF displacement over that window: a 3D translation and a 3D rotation.

Training and evaluation use the [RPG Event Camera Dataset](https://rpg.ifi.uzh.ch/davis_data.html)
(DAVIS240C, 240×180 pixels, with motion-capture ground truth).

<img src="notebook_figures/cell011_fig1.png" alt="Predictions on boxes_6dof" width="600">

*Predicted (red) vs. true (blue) displacement on the test part of `boxes_6dof`, window lengths 3 and 5.*

## How it works

1. **Sampling** (`make_samples_disp.py`): the event stream of each sequence is cut into windows that span `k` consecutive ground-truth intervals, with one window starting at every ground-truth pose. The events of a window are center-cropped to 180×180 and converted into a voxel grid with 10 time bins (using  [Tonic](https://github.com/neuromorphs/tonic)). The target for each window is:
   - translational displacement `p[i+k] - p[i]` (dx, dy, dz) in the world frame, in meters
   - rotational displacement `log(R[i]ᵀ R[i+k])` (rx, ry, rz) as a rotation vector in the body frame at the start of the window, in radians

<img src="notebook_figures/rpg_boxes_6dof.gif" alt="Greyscale image" width="600">

*Greyscale image of `boxes_6dof`*

<img src="notebook_figures/rpg_boxes_6dof_windowlength3_6dofdisp_180x180_events_t0s_step5.gif" alt="Greyscale image" width="600">
  
*Event accumulation of `boxes_6dof` with `k=3`*

<img src="notebook_figures/rpg_boxes_6dof_windowlength5_6dofdisp_180x180_events_t0s_step5.gif" alt="Greyscale image" width="600">
  
*Event accumulation of `boxes_6dof` with `k=5`*


2. **Data loading** (`cnnvo/data.py`): each sequence is split 70/30 into      training and test samples. By default, the split is random: the window start poses are shuffled (one fixed seed per sequence, so window lengths 3 and 5 split alike) and 70% go to training. Because neighbouring windows overlap, a test sample usually shares events  with training samples. Setting `shuffle=False` gives the time-based split instead: the first 70% of each sequence for training, the last 30% for testing, and samples that would cross the boundary dropped, so the two sets share no events. The first time a sample file is used, it is converted into a cache of individually compressed samples. Batches can then read any sample directly instead of decompressing the whole file. Each training batch contains samples from every sequence, in proportion to its size.
3. **Model** (`cnnvo/model.py`): four 3×3 convolution layers (16, 32, 64 and 128 channels), global average pooling and two fully connected layers with dropout. The 10 time bins are the input channels. Each voxel grid is divided by its own RMS before it goes into the network, and targets are normalized with training-set statistics.
4. **Training** (`cnnvo/training.py`, `cnn_6dof.ipynb`): MSE loss, AdamW (lr 1e-3, weight decay 1e-4) with a cosine learning rate schedule, 30 epochs, batch size 32. A checkpoint is saved after every epoch.

## Results

Test set: a random 30% of each of 12 sequences (`boxes`, `dynamic`, `poster` and `shapes`, each recorded with
`translation`, `rotation` and `6dof` motion), using window lengths of 3 and 5, about 85,000 samples in all. The
figures below are for epoch 30 of the run in `cnn_6dof_output.ipynb`.

| | dx | dy | dz | rx | ry | rz |
|---|---|---|---|---|---|---|
| R² | 0.533 | 0.557 | 0.700 | 0.892 | 0.921 | 0.882 |
| MAE | 4.2 mm | 3.7 mm | 4.3 mm | 0.0064 rad | 0.0059 rad | 0.0113 rad |

Mean R² is 0.748. Mean MAE is 4.1 mm for translation and 0.0079 rad for rotation. Final MSE on normalized targets
is 0.31 for training (measured with dropout on) and 0.25 for testing.

An earlier run used the time-based split (test set = last 30% of each sequence) with otherwise the same setup:

| Split | R² dx / dy / dz | R² rx / ry / rz | MAE translation | MAE rotation | Train / test MSE |
|---|---|---|---|---|---|
| Time-based | 0.343 / 0.389 / 0.593 | 0.882 / 0.916 / 0.841 | 6.7 mm | 0.012 rad | 0.30 / 0.91 |
| Random | 0.533 / 0.557 / 0.700 | 0.892 / 0.921 / 0.882 | 4.1 mm | 0.0079 rad | 0.31 / 0.25 |

### Discussion

- **Rotation is predicted much better than translation**, with both splits and also for the velocity targets (`make_samples_vel.py`). A likely reason is that rotation needs fewer points of reference: the image motion caused by a rotation does not depend on scene depth, while that caused by a translation does, and a single camera cannot observe depth directly.
- **The time-based split does not represent the whole sequence.** Motion in these sequences gets faster over time, so the last 30% contains faster motion than most of the training set (see the ground-truth plots). This explains most of the gap between training MSE (0.30) and test MSE (0.91) with that split. The random split removes the gap.
- **Errors are largest along the main motion of a sequence.** Per-sequence results (time-based split) show a higher rotational MAE in the `rotation` sequences and a higher translational MAE in the `translation` and `6dof` sequences. Along an axis that barely moves, R² can be negative even when the absolute error is small (for example dx–dz in the `rotation` sequences and rz in the `translation` sequences), because there is little variance to explain.
- - **Network accuracy heavily depends on the object**, particularly the linear displacement that probably needs various depths as reference to predict accurately.

### Next steps

- Test on unseen data: train on a small part (about 20%) of each sequence and evaluate on the rest, and evaluate on sequences that are left out of training entirely.

## Setup

Requirements: Linux, an NVIDIA GPU with CUDA 12, [pixi](https://pixi.sh), and a LaTeX installation (the plots use
`text.usetex`). Python 3.14 is required: the cache uses the standard library's `compression.zstd`.

```bash
git clone https://github.com/alqassam1998/cnnvo.git
cd cnnvo
pixi install
```

### Download the data

Download the sequences from the [RPG Event Camera Dataset](https://rpg.ifi.uzh.ch/davis_data.html) (text
format) and extract each one into `datasets/rpg_<sequence>/`:

```
datasets/
├── rpg_boxes_6dof/
│   ├── events.txt
│   └── groundtruth.txt
├── rpg_boxes_rotation/
└── ...
```

The notebook uses these 12 sequences: `boxes`, `dynamic`, `poster` and `shapes`, each with
`_6dof`, `_rotation` and `_translation`. Together they take about 24 GB.

### Build the samples

```bash
for seq in boxes dynamic poster shapes; do
  for motion in 6dof rotation translation; do
    for w in 3 5; do
      pixi run python make_samples_disp.py datasets/rpg_${seq}_${motion} --windowlength $w --crop 180 180
    done
  done
done
```

This writes `samples/rpg_<sequence>_windowlength<k>_6dofdisp_180x180.npz`. Expect a lot of disk space: the sample files take about 45 GB, and the cache built from them on first use takes another 48 GB. Loading the largest `events.txt` files also needs a lot of RAM.

## Training

Open `cnn_6dof.ipynb` with the pixi environment as the kernel and run it from top to bottom. It loads the samples, trains the network, saves checkpoints to `checkpoints/<date-time>/epoch_<n>.pt`, and plots the training curves and the test predictions for each sequence. The split, the sequences and the window lengths are set in the first cells.

## Repository layout

```
├── cnn_6dof.ipynb          # training and results
├── cnnvo/
│   ├── data.py             # train/test split, sample cache, Dataset, batch sampler
│   ├── model.py            # CNN and input normalization
│   └── training.py         # train/evaluate loops, checkpoints, metrics
├── make_samples_disp.py    # events + ground truth -> voxel grids and displacement targets
├── make_samples_vel.py     # same, with linear / angular velocity targets
├── pixi.toml, pixi.lock    # environment
```

## Acknowledgements

The dataset comes from:

> E. Mueggler, H. Rebecq, G. Gallego, T. Delbruck, D. Scaramuzza. *The Event-Camera Dataset and Simulator:
> Event-based Data for Pose Estimation, Visual Odometry, and SLAM.* International Journal of Robotics Research,
> 36(2), 2017.
