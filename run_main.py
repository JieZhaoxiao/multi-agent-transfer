import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import random

ROOT = Path(__file__).resolve().parent


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + f'.{os.getpid()}.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False), encoding='utf-8')
    temporary.replace(path)


def read_config(data_dir=None, output_dir=None, source=None):
    from api.settings import MODEL
    config = dict(
        dataset='imagenet', source_model='resnet50',
        decision_provider='qwen', decision_model=MODEL,
        data_dir='data', weights_dir='weights',
        output_dir='output/{source}_{provider}',
        records_dir='agent/records/{source}_{provider}',
        results_dir='transferattack/results/{source}_{provider}',
        batch_size=8, evaluation_batch_size=64, seed=20261106,
        max_updates=10, target_stop_asr=95.0,
        initial_parameters=dict(Np=20, Ne=10, epsilon_255=16, mdcs_gamma=1.8, rho=0.9),
    )
    if source:
        config['source_model'] = {'resnet': 'resnet50', 'vit': 'vit_base_patch16_224'}[source]
    if config['dataset'] != 'imagenet' or config['source_model'] not in ('resnet50', 'vit_base_patch16_224'):
        raise ValueError('Main experiment supports Res-50 and ViT-B on ImageNet-compatible')
    expected = dict(Np=20, Ne=10, epsilon_255=16, mdcs_gamma=1.8, rho=0.9)
    if config['initial_parameters'] != expected or config['max_updates'] != 10 or config['batch_size'] != 8 or config['target_stop_asr'] != 95:
        raise ValueError('Use the paper main-experiment settings')
    for key, override in [('data_dir', data_dir), ('output_dir', output_dir), ('weights_dir', None), ('records_dir', None), ('results_dir', None)]:
        value = override or config[key]
        if key in ('output_dir', 'records_dir', 'results_dir') and not override:
            short = 'resnet' if config['source_model'] == 'resnet50' else 'vit'
            value = value.format(source=short, provider=config['decision_provider'])
        value = Path(value)
        config[key] = str((value if value.is_absolute() else ROOT / value).resolve())
    return config


def generate(config, dataset, output, device, shard, num_shards):
    import numpy as np
    from PIL import Image
    import torch
    from transferattack.data_io import PAPER_MODELS, load_model
    from agent.attack import TriAgentMDCSOPS
    from api.backend import ChatBackend
    from agent.controller import ThreeAgentController

    output = Path(output)
    state = Path(config['records_dir'])
    for name in ('batches', 'workers'):
        (state / name).mkdir(parents=True, exist_ok=True)
    worker_dir = state / 'workers' / f'{shard:03d}'
    worker_dir.mkdir(exist_ok=True)
    lock = worker_dir / 'active.lock'
    try:
        handle = lock.open('x')
    except FileExistsError:
        raise RuntimeError(f'A worker lock exists: {lock}. Check its owner before removing a stale lock.')
    handle.write(str(os.getpid())); handle.close()
    try:
        source = load_model(config['source_model'], 'imagenet', config['weights_dir'], device)
        targets = {n: load_model(n, 'imagenet', config['weights_dir'], device)
                   for n in PAPER_MODELS if n != config['source_model']}
        @torch.inference_mode()
        def monitor(images, labels):
            images, labels = images.to(device), labels.to(device)
            return {n: float((m(images).argmax(1) != labels).float().mean().item() * 100.) for n, m in targets.items()}
        controller = ThreeAgentController(ChatBackend(config['decision_provider'], config['decision_model']),
                                           model=config['decision_model'], audit_path=worker_dir / 'api_decisions.jsonl')
        class MainAttack(TriAgentMDCSOPS):
            def load_model(self, model_name):
                return source
        attacker = MainAttack(controller, monitor=monitor, model_name=config['source_model'])
        for batch in range(shard, math.ceil(len(dataset) / 8), num_shards):
            begin, stop = batch * 8, min((batch + 1) * 8, len(dataset))
            names = dataset.names[begin:stop]
            path = state / 'batches' / f'batch_{batch:05d}.json'
            input_hashes = {n: digest(dataset.root / 'images' / n) for n in names}
            if path.exists():
                old = json.loads(path.read_text(encoding='utf-8'))
                if old['filenames'] != names or old['input_sha256'] != input_hashes:
                    raise RuntimeError('A completed batch has different inputs')
                if any(not (output / n).is_file() or digest(output / n) != old['output_sha256'][n] for n in names):
                    raise RuntimeError('A completed batch output changed')
                continue
            seed = config['seed'] + batch
            random.seed(seed); np.random.seed(seed % (2**32)); torch.manual_seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed)
            rows = [dataset[i] for i in range(begin, stop)]
            images = torch.stack([r[0] for r in rows])
            labels = torch.tensor([r[1] for r in rows], dtype=torch.long)
            adv, records = attacker.run_batch(images, labels, dict(source_model=config['source_model'],
                batch_size=len(rows), completed_rounds=0, batch_index=batch, filenames=names))
            for image, name in zip(adv, names):
                array = np.rint(np.clip(image.permute(1, 2, 0).numpy(), 0, 1) * 255).astype(np.uint8)
                Image.fromarray(array).save(output / name)
            atomic_json(path, dict(global_batch_index=batch, seed=seed, filenames=names,
                input_sha256=input_hashes, output_sha256={n: digest(output / n) for n in names}, records=records))
            print(f'SAVED batch {batch+1}/{math.ceil(len(dataset)/8)}, rounds={len(records)}', flush=True)
    finally:
        lock.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', choices=('resnet', 'vit'), help='Override the source classifier')
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--data-dir')
    parser.add_argument('--output-dir')
    parser.add_argument('--stage', choices=('all', 'generate', 'evaluate'), default='all')
    parser.add_argument('--shard-index', type=int, default=0)
    parser.add_argument('--num-shards', type=int, default=1)
    parser.add_argument('--check-only', action='store_true', help='Validate local input and configuration without an API/model request')
    args = parser.parse_args()
    if args.num_shards < 1 or not 0 <= args.shard_index < args.num_shards:
        parser.error('Invalid shard indices')
    if args.num_shards > 1 and args.stage == 'all':
        parser.error('Use --stage generate for parallel shards, then --stage evaluate once')
    config = read_config(args.data_dir, args.output_dir, args.source)
    import numpy as np
    import torch
    from transferattack.data_io import Images
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(False)
    dataset = Images(config['data_dir'], config['dataset'])
    missing = [n for n in dataset.names if not (dataset.root / 'images' / n).is_file()]
    if missing:
        raise FileNotFoundError(f'{len(missing)} input images are missing; first: {missing[0]}')
    if args.check_only:
        print(json.dumps(dict(state='inputs_ready', images=len(dataset), config=config), indent=2)); return
    output = Path(config['output_dir']); output.mkdir(parents=True, exist_ok=True)
    source_hashes = {str(p.relative_to(ROOT)): digest(p) for p in sorted(ROOT.rglob('*.py')) if 'output' not in p.relative_to(ROOT).parts}
    manifest = dict(config=config, labels_sha256=digest(dataset.root / 'labels.csv'), code_sha256=source_hashes)
    state = Path(config['records_dir']); state.mkdir(parents=True, exist_ok=True)
    manifest_path = state / 'manifest.json'
    if manifest_path.exists() and json.loads(manifest_path.read_text(encoding='utf-8')) != manifest:
        raise RuntimeError('Inputs, configuration or code changed; use a new output directory')
    if not manifest_path.exists():
        atomic_json(manifest_path, manifest)
    if args.stage in ('generate', 'all'):
        generate(config, dataset, output, args.device, args.shard_index, args.num_shards)
    if args.stage in ('evaluate', 'all'):
        import gc
        gc.collect()
        if str(args.device).startswith('cuda'):
            torch.cuda.empty_cache()
        from transferattack.evaluation import evaluate
        print(json.dumps(evaluate(config, dataset, output, args.device), indent=2))


if __name__ == '__main__':
    main()
