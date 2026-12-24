# Real-Time Small QR Code Decoding under a Per-Frame Deadline on an Embedded CPU--NPU Platform

Code, trained models, and per-frame logs accompanying the *Journal of Systems Architecture* manuscript by Qiong Ma and He Hu (School of Information, Renmin University of China). Contact: Qiong Ma, alexma3026@gmail.com; He Hu, hehu@ruc.edu.cn.

Repository: https://github.com/alexma3026-ship-it/modarnet

## Quick Verification (PC only, no board needed)

Requires Python 3.9+ with `numpy`; `modarnet.py` also needs `torch` (and `onnx`, `onnxscript` for ONNX export).

```bash
# Scheduling: timing-model fit, cross-batch forecast, online replay
python scheduling/evaluate_scheduling.py

# Section 7: comparison with orig, step yields, NPU wait, skip-R estimate, intervals
python scheduling/live_checks.py

# Tables 3 and 4: recount reads from per-crop results
python evaluation/summarize_crops.py

# Table 5: recount BarBeR on-board INT8 reads, 4 folds, 3 seeds for two networks
python barber/summarize_barber.py

# ModARNet parameter counts and branch-fusion check
python modarnet/modarnet.py --check

# Re-export the deployed network from its training checkpoint
python modarnet/modarnet.py --ckpt models/checkpoints/ours_l1_nocond_gain.pt --out modarnet.onnx

# Compile the pure-C rectification
gcc -O2 -std=c99 -Wall -Wextra -c homography/qr_rectify.c -o qr_rectify.o
```

`evaluate_scheduling.py` draws step times by Monte Carlo, so its last digit depends on the random stream. The default seed prints an MAE of 4.9 pp and a correlation of 0.963. Twelve seeds give an MAE of 4.8--5.2 pp and a correlation of 0.963--0.965. The paper reports 5.0 pp and 0.964.

## Contents

| Folder | Contents |
| --- | --- |
| `homography/` | Dependency-free C99 12-corner rectification used in the preview service |
| `modarnet/` | Standalone ModARNet and single-scale ablation, RKNN export script, deployed ONNX/RKNN model, multi-seed summaries |
| `scheduling/` | Per-frame logs of the 12 live sessions and the P2 timing session, the `orig` frames of the 12 sessions (`logs/orig_live.csv`), and the two evaluation scripts |
| `models/table3_4/` | ONNX and RK3568 INT8 RKNN files of the retrained networks and ModARNet variants |
| `models/checkpoints/` | PyTorch weights of the ModARNet variants and the single-scale network, including repeated seeds |
| `models/barber/` | BarBeR-trained models: 8 networks x 4 folds (seed 0), plus seeds 1 and 2 for ModARNet and ECBSR-M4C16 |
| `evaluation/crops/` | Per-crop decode outcomes for each network |
| `evaluation/data/` | The synthetic `hard_test` crops and payloads |
| `evaluation/replay/` | Per-frame board replay logs with step times (original ESPCN and deployed ModARNet) |
| `evaluation/npu_latency.csv` | On-board `rknn_run` latency per network |
| `barber/` | Per-fold board results, per-image NPU latency (microseconds), and training curves for seeds 1 and 2 |
| `source/` | Research scripts as used for simulation, training, export, board runs, and analysis |

### File naming

- `ours_l1_nocond_gain` is the deployed ModARNet (the same weights as `modarnet/models/`). `ours_l1_gray_gain` uses continuous-gray targets. `ours_l1_single112` is the equal-parameter single-scale network. The suffix `_gain` means brightness augmentation, and `_s1`, `_s2`, `_s3` are repeated seeds.
- Results without a suffix are FP32, `_int8` is the RKNN simulator, and `_board_int8` is the RK3568 board.
- `calc11_espcn` is the original side-path ESPCN.
- In `evaluation/`, `v003` is the calibration video, `v002` is the test video, and `calc10` is an earlier synthetic set.
- In `scheduling/logs/`, mode `rect` is the paper's `seq` schedule. Empty time fields mean the step did not run.
- The session IDs `P2_defocus` and `P3_defocus` are the paper's *Blurred code* sessions. The screen showed a code image that was blurred before display. The IDs are kept so the evaluation scripts still match the log files.

## Notes on `source/`

These scripts are kept in their original folder layout as a record of the exact procedure. They are not packaged for one-command retraining: some paths point to the authors' machines, comments are partly in Chinese, and they need the following external items.

- Baseline network code from the Mosaic-SR and ADNet repositories (ECBSR, IMDN, FSRCNN, ESPCN, QRCNN, eSR, LENet).
- The BarBeR dataset, from its original authors.
- `rknn-toolkit2` 1.5 for INT8 conversion, and an RK3568 board for board runs.

Entry points: `calc16/makedata.py` (preview simulator and training sets), `calc16/train_sr.py` and `calc28/multiseed_t4.py` (Tables 3 and 4), `calc28/barber/train_barber_gpu.py` and `calc25/` (Table 5), `calc16/c/replay.cpp` (board replay), `calc26/` and `calc27/` (criterion and scheduling analysis).

## Not Included

- Camera preview images and videos, and the raw device logs. The per-frame fields used in the scheduling analysis are in `scheduling/logs/`.
- The `SinkNode::DeliverBuffer` camera HAL hook, which links against vendor camera headers distributed under board-vendor SDK terms.
- WeChat model weights and the per-frame logs of the live WeChat and EgoQR comparisons.
- Decoded output images of the BarBeR board runs (about 2 GB for seeds 1 and 2 alone).

## Terms

This repository is released under the MIT License in `LICENSE`. Third-party code, datasets, and SDKs keep their own licences.
