# Pretrained Weights

Place your pretrained backbone weights here.

## vHeat-Small

Download vHeat-Small pretrained weights and save as:
```
pretrained/vHeat_small.pth
```

## Expected Structure

```
mtf_net/
├── pretrained/
│   └── vHeat_small.pth   <- Place weights here
├── models/
├── utils/
├── configs/
└── train.py
```

## Training with Pretrained Weights

```bash
python train.py \
    --data_root ../data/RGBD-Mirror \
    --pretrained_path ./pretrained/vHeat_small.pth \
    --use_pretrained
```