import torch

ckpt = torch.load('vHeat_small.pth', map_location='cpu')
sd = ckpt['model']

print("=== Model keys (first 50) ===")
keys = list(sd.keys())[:50]
for k in keys:
    print(f"  {k}: {sd[k].shape}")

print(f"\n... Total {len(sd)} keys")

# 채널 구조 파악
print("\n=== Channel structure ===")
for k in sd.keys():
    if 'patch_embed' in k or 'layer' in k.split('.')[0] or 'norm' in k:
        if 'weight' in k and len(sd[k].shape) >= 1:
            print(f"  {k}: {sd[k].shape}")