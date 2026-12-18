"""The training loop. Runs the same on a laptop CPU (tests) and a rented GPU."""
import json
import math
import os
import time
from contextlib import nullcontext

import torch

from .data import Games
from .evaluate import LegalityTest
from .model import ChessGPT, ModelConfig

DEFAULTS = {'seed': 0, 'batch': 64, 'length': 512, 'steps': 1000, 'lr': 1e-3, 'warmup': 100, 'weight_decay': 0.1,
            'eval_every': 100, 'eval_batches': 10, 'legal_games': 200, 'compile': False, 'overfit': False,
            'train_fraction': 1.0}


def learning_rate(step, c):
    """Linear warmup, then cosine decay to a tenth of the peak."""
    if step < c['warmup']:
        return c['lr'] * (step + 1) / c['warmup']
    progress = (step - c['warmup']) / max(1, c['steps'] - c['warmup'])
    return c['lr'] * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1, progress))))


def make_optimizer(model, c):
    decay = [p for p in model.parameters() if p.dim() >= 2]
    rest = [p for p in model.parameters() if p.dim() < 2]
    return torch.optim.AdamW([{'params': decay, 'weight_decay': c['weight_decay']},
                              {'params': rest, 'weight_decay': 0.0}], lr=c['lr'], betas=(0.9, 0.95))


def autocast(device):
    return torch.autocast('cuda', dtype=torch.bfloat16) if device == 'cuda' else nullcontext()


def train(config, data_dir, run_dir, stop_at=None, on_save=lambda: None, val_dir=None):
    """Train to config['steps'], or pause at `stop_at`. Picks up from run_dir/last.pt if there is one.

    Validation games come from `val_dir`, or from the end of `data_dir` if that is not given.
    Besides every `eval_every` steps, it evaluates and keeps a snapshot at steps 1, 2, 4, 8, ...: most of the
    learning happens early.
    """
    c = DEFAULTS | config
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    torch.manual_seed(c['seed'])
    torch.set_float32_matmul_precision('high')
    os.makedirs(run_dir, exist_ok=True)

    if val_dir:
        train_set, val_set = Games(data_dir, 'all', fraction=c['train_fraction']), Games(val_dir, 'all')
    else:
        train_set, val_set = Games(data_dir, 'train', fraction=c['train_fraction']), Games(data_dir, 'val')
    # The same measurement on games the model trains on: if this falls while val_loss does not, it is memorizing.
    seen_batches = [train_set.batch(c['batch'], c['length'], 10 ** 6 + 1, i) for i in range(c['eval_batches'])]
    val_batches = [val_set.batch(c['batch'], c['length'], 10 ** 6, i) for i in range(c['eval_batches'])]
    legality = LegalityTest(val_set, c['legal_games'], c['length'])

    model = ChessGPT(ModelConfig(**c['model'])).to(device)
    optimizer = make_optimizer(model, c)
    start, checkpoint = 0, f'{run_dir}/last.pt'
    if os.path.exists(checkpoint):
        saved = torch.load(checkpoint, map_location=device, weights_only=True)
        if saved['config'] != c:
            raise ValueError(f'{run_dir} was started with a different config; use a new run name')
        model.load_state_dict(saved['model'])
        optimizer.load_state_dict(saved['optimizer'])
        start = saved['step']
        print(f'resumed at step {start}', flush=True)
    forward = torch.compile(model) if c['compile'] else model

    def log(entry):
        with open(f'{run_dir}/metrics.jsonl', 'a') as f:
            f.write(json.dumps(entry) + '\n')
        print(json.dumps(entry), flush=True)

    def evaluate():
        model.eval()
        with torch.no_grad(), autocast(device):
            def mean_loss(batches):
                losses = [model(*(torch.from_numpy(a).to(device) for a in b)).item() for b in batches]
                return round(sum(losses) / len(losses), 4)
            out = {'val_loss': mean_loss(val_batches), 'seen_loss': mean_loss(seen_batches)} | legality(model, device)
        model.train()
        return out

    if start == 0:
        log({'step': 0, 'parameters': model.size(), 'train_games': len(train_set.starts),
             'train_tokens': len(train_set.tokens), 'random_match': round(legality.random_match, 4)} | evaluate())
    end = min(c['steps'], stop_at or c['steps'])
    entry, t0, since = {}, time.time(), start
    for step in range(start, end):
        for group in optimizer.param_groups:
            group['lr'] = learning_rate(step, c)
        x, y = train_set.batch(c['batch'], c['length'], c['seed'], 0 if c['overfit'] else step)
        x, y = torch.from_numpy(x).to(device), torch.from_numpy(y).to(device)
        with autocast(device):
            loss = forward(x, y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)

        done = step + 1
        doubling = done & (done - 1) == 0
        if done % c['eval_every'] == 0 or done == end or doubling:
            entry = {'step': done, 'loss': round(loss.item(), 4)}      # .item() waits for the GPU to finish
            speed = (done - since) * c['batch'] * c['length'] / (time.time() - t0)
            entry |= {'lr': round(learning_rate(step, c), 6), 'tokens_per_s': round(speed)} | evaluate()
            log(entry)
            torch.save({'config': c, 'step': done, 'model': model.state_dict(),
                        'optimizer': optimizer.state_dict()}, checkpoint + '.tmp')
            os.replace(checkpoint + '.tmp', checkpoint)                # never leaves a half-written checkpoint
            if doubling:
                torch.save({'config': c, 'step': done, 'model': model.state_dict()}, f'{run_dir}/step_{done:06d}.pt')
            on_save()
            t0, since = time.time(), done
    return entry
