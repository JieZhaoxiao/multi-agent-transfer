import csv
import gc
import json
from pathlib import Path

import numpy as np
from PIL import Image
from skimage.metrics import structural_similarity
import torch

from .data_io import IMAGENET_MODELS, PAPER_MODELS, load_model


def image_quality(clean, adv):
    difference = adv.astype(np.float32) / np.float32(255) - clean.astype(np.float32) / np.float32(255)
    mse = max(float(np.mean(difference * difference)), 1e-12)
    return [float(structural_similarity(adv, clean, data_range=255., channel_axis=-1)),
            float(np.linalg.norm(difference.ravel())), float(10 * np.log10(1 / mse)),
            float(np.abs(difference).sum()), float(np.abs(difference).max())]


def evaluate(config, dataset, output, device):
    output = Path(output)
    if any(not (output / n).is_file() for n in dataset.names):
        raise RuntimeError('Generation is incomplete: every selected input needs an adversarial PNG')
    result = dict(Attack=output.name, Source=config['source_model'], Images=len(dataset))
    if config.get('decision_model'):
        result['Decision_model'] = config['decision_model']
    result_dir = Path(config['results_dir'])
    result_dir.mkdir(parents=True, exist_ok=True)
    predictions_dir = result_dir / 'evaluations'
    predictions_dir.mkdir(exist_ok=True)
    for name in IMAGENET_MODELS:
        model = load_model(name, config['dataset'], config['weights_dir'], device)
        predicted, labels = [], []
        with torch.inference_mode():
            for start in range(0, len(dataset), config['evaluation_batch_size']):
                stop = min(len(dataset), start + config['evaluation_batch_size'])
                images = []
                for i in range(start, stop):
                    with Image.open(output / dataset.names[i]) as im:
                        a = np.asarray(im.resize((224, 224)).convert('RGB')).astype(np.float32) / 255
                    images.append(torch.from_numpy(a).permute(2, 0, 1))
                    labels.append(dataset[i][1])
                predicted.extend(model(torch.stack(images).to(device)).argmax(1).cpu().tolist())
        result[name] = sum(p != y for p, y in zip(predicted, labels)) * 100. / len(labels)
        np.savez_compressed(predictions_dir / (name + '.npz'), filenames=np.asarray(dataset.names),
                            labels=np.asarray(labels), predictions=np.asarray(predicted))
        print(f'EVALUATED {name}: {result[name]:.2f}%', flush=True)
        del model
        gc.collect()
        if str(device).startswith('cuda'):
            torch.cuda.empty_cache()
    values = []
    for n in dataset.names:
        with Image.open(dataset.root / 'images' / n) as im:
            clean = np.asarray(im.convert('RGB').resize((224, 224)))
        with Image.open(output / n) as im:
            adv = np.asarray(im.convert('RGB').resize((224, 224)))
        values.append(image_quality(clean, adv))
    values = np.asarray(values, dtype=np.float64)
    result.update(zip(('SSIM', 'L2', 'PSNR', 'L1', 'Linf'), values.mean(0).tolist()))
    np.savez_compressed(result_dir / 'quality.npz', filenames=np.asarray(dataset.names), values=values)
    target_ids = [n for n in IMAGENET_MODELS if n != config['source_model']]
    paper_ids = [n for n in PAPER_MODELS if n != config['source_model']]
    result.update(Avg_blackbox5=float(np.mean([result[n] for n in target_ids])),
                  Avg_paper3=float(np.mean([result[n] for n in paper_ids])),
                  Avg_all6=float(np.mean([result[n] for n in IMAGENET_MODELS])))
    (result_dir / 'result.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    with (result_dir / 'result.csv').open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(result)); writer.writeheader(); writer.writerow(result)
    return result


def main():
    import argparse
    from .data_io import Images

    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description='Evaluate PNG image sets without an API key.')
    parser.add_argument('--source', choices=('resnet', 'vit'), default='vit')
    parser.add_argument('--data-dir', type=Path, default=root / 'data')
    parser.add_argument('--output-dir', type=Path, default=root / 'output')
    parser.add_argument('--results-dir', type=Path, default=root / 'transferattack/results')
    parser.add_argument('--weights-dir', type=Path, default=root / 'weights')
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--device', default='cuda:0')
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error('--batch-size must be positive')
    if not args.output_dir.is_dir():
        parser.error('The adversarial image directory does not exist')
    dataset = Images(args.data_dir, 'imagenet')
    if any((args.output_dir / name).is_file() for name in dataset.names):
        image_sets = [args.output_dir]
    else:
        image_sets = sorted(p for p in args.output_dir.iterdir() if p.is_dir() and any(p.glob('*.png')))
    if not image_sets:
        parser.error('No adversarial PNG image sets were found')
    for output in image_sets:
        config = dict(dataset='imagenet',
                      source_model={'resnet': 'resnet50', 'vit': 'vit_base_patch16_224'}[args.source],
                      weights_dir=str(args.weights_dir), evaluation_batch_size=args.batch_size,
                      results_dir=str(args.results_dir / output.name))
        print(json.dumps(evaluate(config, dataset, output, args.device), indent=2))


if __name__ == '__main__':
    main()
