"""Run the lab on Modal. Use scripts/modal.sh, which loads the credentials from .env:

    scripts/modal.sh run modal_app.py::prepare --month 2013-01
    scripts/modal.sh run --detach modal_app.py::train --config configs/smoke.json
    scripts/modal.sh run modal_app.py::benchmark
    scripts/modal.sh volume ls chess-base-lab runs

Everything lives on the Modal Volume "chess-base-lab": /data/<month>/ and /runs/<config name>/. Only public
Lichess data goes there. Every function has a timeout, so a stuck job cannot run up a bill.
"""
import json
import os

import modal

app = modal.App('chess-base-lab')
vol = modal.Volume.from_name('chess-base-lab', create_if_missing=True)
V = '/vol'
image = (modal.Image.debian_slim(python_version='3.12')
         .pip_install('torch==2.14.1', 'numpy==2.5.3', 'chess==2.0.0', 'zstandard==0.26.0')
         .add_local_python_source('chesslab'))

PRICE = {'L4': 0.000206, 'A10': 0.000275, 'A100-40GB': 0.000608, 'H100': 0.001192}   # $/s, GPU only, 2026-12-16


@app.function(image=image, volumes={V: vol}, cpu=8, memory=8192, timeout=60 * 60)
def prepare_month(month):
    from chesslab.data import prepare
    out = f'{V}/data/{month}'
    if os.path.exists(f'{out}/meta.json'):
        return json.load(open(f'{out}/meta.json')) | {'note': 'already prepared'}
    meta = prepare(month, out, workers=8)
    vol.commit()
    return meta


@app.function(image=image, volumes={V: vol}, gpu='A10', cpu=2, timeout=30 * 60)
def train_run(name, config, stop_at=None):
    from chesslab.train import train
    config = dict(config)
    month = config.pop('month')
    return train(config, f'{V}/data/{month}', f'{V}/runs/{name}', stop_at, on_save=vol.commit)


@app.function(image=image, cpu=2, timeout=10 * 60)
def measure_speed(models, batch=64, length=512, steps=60):
    """Training speed on random tokens, after compiling and warming up."""
    import time

    import torch

    from chesslab.model import ChessGPT, ModelConfig
    from chesslab.train import DEFAULTS, autocast, make_optimizer
    torch.set_float32_matmul_precision('high')
    out = {}
    for label, shape in models.items():
        model = ChessGPT(ModelConfig(**shape)).cuda()
        optimizer, forward = make_optimizer(model, DEFAULTS), torch.compile(model)
        x = torch.randint(0, model.config.vocab, (batch, length + 1), device='cuda')
        for i in range(steps + 20):
            if i == 20:
                torch.cuda.synchronize()
                t0 = time.time()
            with autocast('cuda'):
                loss = forward(x[:, :-1], x[:, 1:])
            loss.backward()
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        out[label] = {'parameters': model.size(), 'tokens_per_s': round(steps * batch * length / (time.time() - t0))}
    return out


@app.local_entrypoint()
def prepare(month: str = '2013-01'):
    print(json.dumps(prepare_month.remote(month), indent=1))


@app.local_entrypoint()
def train(config: str, gpu: str = 'A10', stop_at: int = 0, minutes: int = 30):
    name = os.path.splitext(os.path.basename(config))[0]
    run = train_run.with_options(gpu=gpu, timeout=minutes * 60)
    print(json.dumps(run.remote(name, json.load(open(config)), stop_at or None), indent=1))


@app.local_entrypoint()
def benchmark(gpus: str = 'L4,A10,A100-40GB,H100'):
    models = json.load(open('configs/sizes.json'))
    calls = {g: measure_speed.with_options(gpu=g).spawn(models) for g in gpus.split(',')}
    for g, call in calls.items():
        for label, r in call.get().items():
            cost = 1e9 / r['tokens_per_s'] * PRICE[g]
            print(f"{g:10} {label:4} {r['parameters'] / 1e6:5.1f}M  {r['tokens_per_s']:>10,} tokens/s"
                  f"  ${cost:.2f} per billion tokens")
