"""Run the lab on Modal. Use scripts/modal.sh, which loads the credentials from .env:

    scripts/modal.sh run modal_app.py::prepare --month 2013-01
    scripts/modal.sh run --detach modal_app.py::train --config configs/smoke.json   # then it is safe to disconnect
    scripts/modal.sh run modal_app.py::status --name smoke
    scripts/modal.sh run modal_app.py::download --name smoke                        # into runs/smoke/
    scripts/modal.sh run modal_app.py::benchmark
    scripts/modal.sh volume ls chess-base-lab runs

Everything lives on the Modal Volume "chess-base-lab": /data/<month>/ and /runs/<config name>/. Only public
Lichess data goes there. Every function has a timeout, so a stuck job cannot run up a bill.
"""
import json
import os
import signal
import time

import modal

app = modal.App('chess-base-lab')
vol = modal.Volume.from_name('chess-base-lab', create_if_missing=True)
V = '/vol'
image = (modal.Image.debian_slim(python_version='3.12')
         .pip_install('torch==2.14.1', 'numpy==2.5.3', 'chess==2.0.0', 'zstandard==0.26.0')
         .add_local_python_source('chesslab'))

PRICE = {'L4': 0.000206, 'A10': 0.000275, 'A100-40GB': 0.000608, 'H100': 0.001192}   # $/s, GPU only, 2026-12-16


def _months(month):
    """A config's "month" is one month or a list of them, in time order."""
    return [month] if isinstance(month, str) else month


def data_dir(month, limit=None):
    return f'{V}/data/{month}' + (f'-first-{limit}' if limit else '')


@app.function(image=image, volumes={V: vol}, cpu=8, memory=8192, timeout=90 * 60)
def prepare_month(month, limit=None):
    from chesslab.data import prepare
    out = data_dir(month, limit)
    if os.path.exists(f'{out}/meta.json'):
        return json.load(open(f'{out}/meta.json')) | {'note': 'already prepared'}
    meta = prepare(month, out, workers=8, limit=limit)
    vol.commit()
    return meta


@app.function(image=image, volumes={V: vol}, gpu='A10', cpu=2, memory=16384, timeout=30 * 60)
def train_run(name, config, stop_at=None):
    from chesslab.train import train
    config = dict(config)
    data = [data_dir(m) for m in _months(config.pop('month'))]
    val_month, val_games = config.pop('val_month', None), config.pop('val_games', None)
    val = data_dir(val_month, val_games) if val_month else None
    return train(config, data, f'{V}/runs/{name}', stop_at, on_save=vol.commit, val_dir=val)


@app.function(image=image, volumes={V: vol}, timeout=6 * 60 * 60)
def prepare_and_train(name, config, gpu, minutes, stop_at=None):
    """Data preparation, then training, with nothing needed from the machine that started it."""
    needed = [prepare_month.spawn(m) for m in _months(config['month'])]
    if config.get('val_month'):
        needed.append(prepare_month.spawn(config['val_month'], config.get('val_games')))
    for call in needed:
        print(json.dumps(call.get()), flush=True)
    # If Modal restarts this container, rejoin the training already under way instead of starting a second one.
    me = modal.current_function_call_id()
    note = f'{V}/runs/{name}/train_call.json'
    vol.reload()
    saved = json.load(open(note)) if os.path.exists(note) else {}
    if saved.get('parent') == me:
        call = modal.FunctionCall.from_id(saved['call'])
    else:
        call = train_run.with_options(gpu=gpu, timeout=minutes * 60).spawn(name, config, stop_at)
        os.makedirs(os.path.dirname(note), exist_ok=True)
        json.dump({'parent': me, 'call': call.object_id}, open(note, 'w'))
        vol.commit()
    return call.get()


@app.function(image=image, cpu=2, timeout=10 * 60)
def measure_speed(models, batch=64, length=512, steps=60):
    """Training speed on random tokens, after compiling and warming up."""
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


def _state(name):
    """'none', 'running', 'done' or 'failed', with the result or error, for the last job started under this name."""
    path = f'runs/{name}/run.json'
    if not os.path.exists(path):
        return 'none', None, {}
    record = json.load(open(path))[-1]
    try:
        return 'done', modal.FunctionCall.from_id(record['call']).get(timeout=0), record
    except TimeoutError:
        return 'running', None, record
    except Exception as e:
        return 'failed', repr(e), record


@app.function(image=image, volumes={V: vol}, timeout=5 * 60)
def inspect_run(name, lines):
    """The last metrics lines and the files with their sizes, read inside Modal, not through a download."""
    run = f'{V}/runs/{name}'
    if not os.path.exists(f'{run}/metrics.jsonl'):
        return [], {}
    return (open(f'{run}/metrics.jsonl').read().splitlines()[-lines:],
            {f: os.path.getsize(f'{run}/{f}') for f in sorted(os.listdir(run))})


def _too_slow(signum, frame):
    raise SystemExit('Modal sent no file in time. The files are safe on the volume: try again later.')


@app.local_entrypoint()
def train(config: str, gpu: str = 'A10', stop_at: int = 0, minutes: int = 30):
    """Start a run and return at once. Use with `modal run --detach`, or the job stops when this command ends."""
    name = os.path.splitext(os.path.basename(config))[0]
    assert _state(name)[0] != 'running', f'{name} is already running'
    settings = json.load(open(config))
    call = prepare_and_train.spawn(name, settings, gpu, minutes, stop_at or None)
    path = f'runs/{name}/run.json'
    os.makedirs(os.path.dirname(path), exist_ok=True)
    log = json.load(open(path)) if os.path.exists(path) else []
    log.append({'call': call.object_id, 'app': app.app_id, 'gpu': gpu, 'minutes': minutes, 'config': settings,
                'started': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())})
    json.dump(log, open(path, 'w'), indent=1)
    print(f'started {name} on Modal ({call.object_id}); this machine can disconnect')


@app.local_entrypoint()
def status(name: str, lines: int = 5):
    state, result, record = _state(name)
    print(f"{name}: {state} (started {record.get('started')}, {record.get('gpu')})", result or '')
    metrics, files = inspect_run.remote(name, lines)
    print('\n'.join(metrics) or 'no training metrics yet: still preparing data, or waiting for a GPU')
    print(f'{len(files)} files on the volume, {sum(files.values()) / 1e6:.0f} MB')


@app.local_entrypoint()
def download(name: str, last_only: bool = False):
    """Fetch the metrics and checkpoints, and check that each checkpoint loads. Nothing is deleted on Modal.

    With --last-only the step_*.pt snapshots stay on Modal, which saves most of the disk space."""
    import torch
    assert _state(name)[0] != 'running', f'{name} is still running'
    signal.signal(signal.SIGALRM, _too_slow)
    for entry in vol.listdir(f'runs/{name}'):
        signal.alarm(180)
        local = f'runs/{name}/{os.path.basename(entry.path)}'
        if last_only and os.path.basename(local).startswith('step_'):
            continue
        with open(local + '.part', 'wb') as f:
            vol.read_file_into_fileobj(entry.path, f)
        if local.endswith('.pt'):
            print(local, 'step', torch.load(local + '.part', map_location='cpu', weights_only=True)['step'])
        os.replace(local + '.part', local)
    signal.alarm(0)
    print(f'downloaded to runs/{name}/')


@app.local_entrypoint()
def benchmark(gpus: str = 'L4,A10,A100-40GB,H100'):
    models = json.load(open('configs/sizes.json'))
    calls = {g: measure_speed.with_options(gpu=g).spawn(models) for g in gpus.split(',')}
    for g, call in calls.items():
        for label, r in call.get().items():
            cost = 1e9 / r['tokens_per_s'] * PRICE[g]
            print(f"{g:10} {label:4} {r['parameters'] / 1e6:5.1f}M  {r['tokens_per_s']:>10,} tokens/s"
                  f"  ${cost:.2f} per billion tokens")
