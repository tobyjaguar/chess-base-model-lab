import json

import chess
import numpy as np
import pytest
import torch

from chesslab.data import Games, parse_game, read_pgn
from chesslab.model import ChessGPT, ModelConfig
from chesslab.tokenizer import BOS, EOS, MOVES, TOKEN, decode, encode
from chesslab.train import train

PGN = '''[Event "Rated Blitz game"]
[Site "https://lichess.org/abcd1234"]
[WhiteElo "1500"]
[BlackElo "?"]

1. e4 { [%eval 0.2] } 1... e5 2. Nf3?! Nc6 3. Bc4 Bc5 4. O-O Nf6 5. d3 d6 $6 6. c3 O-O 1-0

[Event "Too short"]
[Site "https://lichess.org/zzzz9999"]

1. e4 e5 0-1
'''
TINY = {'model': {'layers': 1, 'heads': 2, 'width': 32}, 'batch': 4, 'length': 64, 'steps': 20, 'warmup': 2,
        'eval_every': 10, 'eval_batches': 1, 'legal_games': 2}


def random_games(n, seed=0):
    rng, games = np.random.default_rng(seed), []
    for _ in range(n):
        board, ucis = chess.Board(), []
        while len(ucis) < 40 and not board.is_game_over():
            moves = list(board.legal_moves)
            ucis.append(moves[rng.integers(len(moves))].uci())
            board.push_uci(ucis[-1])
        games.append(encode(ucis))
    return games


@pytest.fixture(scope='module')
def month(tmp_path_factory):
    path, games = tmp_path_factory.mktemp('month'), random_games(200)
    np.concatenate(games).astype(np.uint16).tofile(path / 'tokens.bin')
    np.save(path / 'starts.npy', np.cumsum([0] + [len(g) for g in games[:-1]]))
    return str(path)


def test_vocabulary_covers_every_legal_move():
    assert len(MOVES) == len(set(MOVES)) == 1968
    for game in random_games(50, seed=1):
        board = chess.Board()
        for uci in decode(game):
            assert all(m.uci() in TOKEN for m in board.legal_moves)
            board.push_uci(uci)


def test_pgn_parsing():
    (h1, m1), (h2, m2) = read_pgn(PGN.splitlines())
    tokens, white, black, gid = parse_game(h1, m1)
    assert decode(tokens)[:7] == ['e2e4', 'e7e5', 'g1f3', 'b8c6', 'f1c4', 'f8c5', 'e1g1']
    assert (len(tokens), tokens[0], tokens[-1], white, black, gid) == (14, BOS, EOS, 1500, 0, 'abcd1234')
    assert parse_game(h2, m2) is None


def test_rows_start_at_a_game_and_targets_are_shifted(month):
    x, y = Games(month, 'train').batch(8, 64, seed=0, step=3)
    assert (x[:, 0] == BOS).all() and (x[:, 1:] == y[:, :-1]).all()


def test_splits_do_not_overlap(month):
    a, b = Games(month, 'train', 0.1), Games(month, 'val', 0.1)
    assert len(a.starts) == 180 and len(b.starts) == 20
    assert b.tokens[0] == BOS and a.tokens[-1] == EOS


def test_fraction_keeps_the_earliest_games(month):
    whole, part = Games(month, 'all'), Games(month, 'all', fraction=0.25)
    assert len(part.starts) == 50 and part.tokens[-1] == EOS
    assert (part.tokens == whole.tokens[:len(part.tokens)]).all()


def test_months_join_end_to_end(month):
    one, two = Games(month, 'all'), Games([month, month], 'all')
    assert len(two.starts) == 400 and len(two.tokens) == 2 * len(one.tokens)
    assert (two.game(200) == one.game(0)).all() and (two.game(399) == one.game(199)).all()


def test_model_cannot_see_the_future():
    model = ChessGPT(ModelConfig(layers=2, heads=2, width=32)).eval()
    x = torch.randint(0, 1968, (1, 20))
    changed = x.clone()
    changed[0, 10:] = torch.randint(0, 1968, (10,))
    with torch.no_grad():
        a, b = model(x), model(changed)
    assert torch.allclose(a[:, :10], b[:, :10], atol=1e-5) and not torch.allclose(a[:, 10:], b[:, 10:], atol=1e-5)


def test_resuming_matches_an_uninterrupted_run(month, tmp_path):
    whole = train(TINY, month, str(tmp_path / 'whole'))
    train(TINY, month, str(tmp_path / 'parts'), stop_at=10)
    parts = train(TINY, month, str(tmp_path / 'parts'))
    assert whole['loss'] == parts['loss'] and whole['val_loss'] == parts['val_loss']
    steps = [json.loads(l)['step'] for l in open(tmp_path / 'parts' / 'metrics.jsonl')]
    assert steps == [0, 1, 2, 4, 8, 10, 16, 20]


def test_resuming_with_another_config_is_refused(month, tmp_path):
    train(TINY, month, str(tmp_path / 'run'), stop_at=10)
    with pytest.raises(ValueError):
        train(TINY | {'lr': 1e-4}, month, str(tmp_path / 'run'))
