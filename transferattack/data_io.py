"""Original dataset order, preprocessing, and model identities."""
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image
import timm
import torch
import torchvision.models as tv

from agent.utils import wrap_model

IMAGENET_MODELS = ('resnet50', 'vgg19', 'mobilenet_v2', 'vit_base_patch16_224',
                   'swin_tiny_patch4_window7_224', 'deit_base_patch16_224')
PAPER_MODELS = ('resnet50', 'vgg19', 'vit_base_patch16_224', 'swin_tiny_patch4_window7_224')
TIMM_TAGS = {'vit_base_patch16_224': 'vit_base_patch16_224.augreg2_in21k_ft_in1k',
             'swin_tiny_patch4_window7_224': 'swin_tiny_patch4_window7_224.ms_in1k',
             'deit_base_patch16_224': 'deit_base_patch16_224.fb_in1k'}


class Images:
    def __init__(self, root, dataset):
        self.root, self.dataset = Path(root), dataset
        if dataset == 'imagenet':
            with (self.root / 'labels.csv').open(encoding='utf-8-sig', newline='') as f:
                self.rows = list(csv.DictReader(f))
            self.names = [r['filename'] for r in self.rows]
            if len(set(self.names)) != len(self.names) or any(Path(n).name != n for n in self.names):
                raise ValueError('Image names must be unique, flat filenames')
        else:
            raise ValueError('This release contains the ImageNet-compatible main experiment only')

    def __len__(self):
        return len(self.names)

    def __getitem__(self, i):
        if self.dataset == 'imagenet':
            with Image.open(self.root / 'images' / self.names[i]) as im:
                a = np.array(im.resize((224, 224)).convert('RGB')).astype(np.float32) / 255
            return torch.from_numpy(a).permute(2, 0, 1), int(self.rows[i]['label'])
        raise ValueError('Unsupported dataset')


def load_model(name, dataset, weights_dir, device):
    weights_dir = Path(weights_dir)
    if dataset == 'imagenet':
        if name in TIMM_TAGS:
            local = weights_dir / 'imagenet' / name
            checkpoint = next((local / f for f in ('model.safetensors', 'pytorch_model.bin', 'model.pth') if (local / f).is_file()), None)
            overlay = {'file': str(checkpoint)} if checkpoint else None
            model = timm.create_model(TIMM_TAGS[name], pretrained=True, pretrained_cfg_overlay=overlay)
        else:
            enums = {'resnet50': tv.ResNet50_Weights.IMAGENET1K_V2,
                     'vgg19': tv.VGG19_Weights.IMAGENET1K_V1,
                     'mobilenet_v2': tv.MobileNet_V2_Weights.IMAGENET1K_V2}
            model = getattr(tv, name)(weights=enums[name])
        wrapped = wrap_model(model)
    else:
        raise ValueError('Unsupported dataset')
    wrapped = wrapped.to(device).eval()
    for p in wrapped.parameters():
        p.requires_grad_(False)
    return wrapped
