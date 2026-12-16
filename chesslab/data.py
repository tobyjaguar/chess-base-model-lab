"""Lichess PGN -> token arrays, and the batches drawn from them.

A prepared month is a folder:
  tokens.bin   uint16, all games end to end, each one BOS move move ... EOS
  starts.npy   int64, where each game begins in tokens.bin
  elo.npy      int16 (games, 2), white and black rating, 0 if unknown
  ids.npy      Lichess game ids, to keep puzzle source games out of training
  meta.json    counts
"""
import io
import json
import os
import re
import time
import urllib.request
from multiprocessing import Pool

import chess
import numpy as np

from .tokenizer import encode

URL = 'https://database.lichess.org/standard/lichess_db_standard_rated_{}.pgn.zst'
COMMENT = re.compile(r'\{[^}]*\}')
MOVE_NUMBER = re.compile(r'^\d+\.+$')
RESULTS = {'1-0', '0-1', '1/2-1/2', '*'}


def parse_game(headers, movetext, min_plies=10):
    """(tokens, white elo, black elo, id), or None if the game is too short or not standard chess."""
    if 'FEN' in headers or headers.get('Variant', 'Standard') != 'Standard':
        return None
    board, ucis = chess.Board(), []
    for word in COMMENT.sub(' ', movetext).split():
        if word in RESULTS or MOVE_NUMBER.match(word) or word[0] == '$':
            continue
        ucis.append(board.push_san(word.rstrip('?!')).uci())
    if len(ucis) < min_plies:
        return None
    elo = [int(headers[k]) if headers.get(k, '').isdigit() else 0 for k in ('WhiteElo', 'BlackElo')]
    return encode(ucis), elo[0], elo[1], headers.get('Site', '').rsplit('/', 1)[-1]


def read_pgn(lines):
    """Yield (headers, movetext) for each game."""
    headers, moves = {}, []
    for line in lines:
        line = line.strip()
        if line.startswith('[') and not moves:
            key, _, value = line[1:-1].partition(' ')
            headers[key] = value.strip('"')
        elif line:
            moves.append(line)
        elif moves:
            yield headers, ' '.join(moves)
            headers, moves = {}, []
    if moves:
        yield headers, ' '.join(moves)


def _parse_chunk(chunk):
    out, bad = [], 0
    for headers, moves in chunk:
        try:
            out.append(parse_game(headers, moves))
        except ValueError:                   # a move that does not parse
            bad += 1
    return out, bad


def _chunks(items, n):
    chunk = []
    for item in items:
        chunk.append(item)
        if len(chunk) == n:
            yield chunk
            chunk = []
    if chunk:
        yield chunk


def prepare(month, out, workers=8):
    """Download one month, stream-decompress it, and write the token arrays."""
    import zstandard
    t0 = time.time()
    os.makedirs(out, exist_ok=True)
    starts, elos, ids = [], [], []
    position = seen = skipped = bad = 0
    request = urllib.request.Request(URL.format(month), headers={'User-Agent': 'python'})
    with urllib.request.urlopen(request) as raw, open(f'{out}/tokens.bin', 'wb') as f, Pool(workers) as pool:
        text = io.TextIOWrapper(zstandard.ZstdDecompressor().stream_reader(raw, read_across_frames=True),
                                encoding='utf-8')
        for games, n_bad in pool.imap(_parse_chunk, _chunks(read_pgn(text), 500)):
            bad += n_bad
            seen += len(games) + n_bad
            for game in games:
                if game is None:
                    skipped += 1
                    continue
                tokens, white, black, gid = game
                np.array(tokens, dtype=np.uint16).tofile(f)
                starts.append(position)
                elos.append((white, black))
                ids.append(gid)
                position += len(tokens)
    np.save(f'{out}/starts.npy', np.array(starts, dtype=np.int64))
    np.save(f'{out}/elo.npy', np.array(elos, dtype=np.int16))
    np.save(f'{out}/ids.npy', np.array(ids, dtype='S8'))
    meta = {'month': month, 'games_seen': seen, 'games_kept': len(starts), 'too_short': skipped,
            'unparseable': bad, 'tokens': position, 'seconds': round(time.time() - t0, 1)}
    json.dump(meta, open(f'{out}/meta.json', 'w'), indent=1)     # written last: its presence means "complete"
    return meta


class Games:
    """A prepared month split by time: the last `val_fraction` of games is the validation set."""

    def __init__(self, path, split, val_fraction=0.02):
        tokens = np.fromfile(f'{path}/tokens.bin', dtype=np.uint16)
        starts = np.load(f'{path}/starts.npy')
        cut = int(len(starts) * (1 - val_fraction))
        if split == 'train':
            self.tokens, self.starts = tokens[:starts[cut]], starts[:cut]
        else:
            self.tokens, self.starts = tokens[starts[cut]:], starts[cut:] - starts[cut]

    def game(self, i):
        end = self.starts[i + 1] if i + 1 < len(self.starts) else len(self.tokens)
        return self.tokens[self.starts[i]:end].astype(np.int64)

    def batch(self, size, length, seed, step):
        """Rows that each begin at the start of a random game and run on into the games after it.

        A row must not begin mid-game: the model could not know where the pieces are. The draw depends only on
        (seed, step), so a resumed run sees the same batches as one that never stopped.
        """
        rng = np.random.default_rng((seed, step))
        usable = np.searchsorted(self.starts, len(self.tokens) - length - 1, side='right')
        begin = self.starts[rng.integers(0, usable, size)]
        rows = self.tokens[begin[:, None] + np.arange(length + 1)].astype(np.int64)
        return rows[:, :-1], rows[:, 1:]
