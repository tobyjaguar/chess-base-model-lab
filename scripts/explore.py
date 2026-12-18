"""Look at a trained model: its opening choices, games it plays against itself, and positions unlike its training.

    .venv/bin/python scripts/explore.py runs/base_10m/last.pt
"""
import sys

import chess
import chess.pgn
import numpy as np
import torch

sys.path.insert(0, '.')
from chesslab.model import ChessGPT, ModelConfig
from chesslab.tokenizer import BOS, EOS, MOVES, TOKEN


def load(path):
    saved = torch.load(path, map_location='cpu', weights_only=True)
    model = ChessGPT(ModelConfig(**saved['config']['model'])).eval()
    model.load_state_dict(saved['model'])
    return model, saved['step']


@torch.no_grad()
def next_move_probs(model, rows):
    return model(torch.tensor(rows))[:, -1].float().softmax(-1)


def name(token):
    return 'game over' if token == EOS else MOVES[token]


def openings(model):
    for label, moves in (('First move', []), ('After 1. e4', ['e2e4']), ('After 1. e4 e5 2. Nf3', ['e2e4', 'e7e5', 'g1f3'])):
        probs = next_move_probs(model, [[BOS] + [TOKEN[m] for m in moves]])[0]
        board = chess.Board()
        for m in moves:
            board.push_uci(m)
        top = probs.topk(5)
        print(f'{label}: ' + ', '.join(f'{board.san(chess.Move.from_uci(MOVES[t]))} {p:.0%}'
                                        for p, t in zip(top.values.tolist(), top.indices.tolist())))


def self_play(model, games=200, max_plies=300, seed=0):
    """The model plays both sides, picking each move at random in proportion to its own probabilities."""
    torch.manual_seed(seed)
    boards = [chess.Board() for _ in range(games)]
    rows = [[BOS] for _ in range(games)]
    ended = [None] * games
    for _ in range(max_plies):
        live = [i for i in range(games) if ended[i] is None]
        if not live:
            break
        picks = torch.multinomial(next_move_probs(model, [rows[i] for i in live]), 1)[:, 0].tolist()
        for i, t in zip(live, picks):
            board = boards[i]
            if t == EOS:
                ended[i] = 'stopped at checkmate' if board.is_checkmate() else \
                           'stopped at a draw' if board.is_game_over() else 'stopped mid-game (as if resigning)'
            elif t == BOS or chess.Move.from_uci(MOVES[t]) not in board.legal_moves:
                ended[i] = 'illegal move'
            else:
                board.push_uci(MOVES[t])
                rows[i].append(t)
                if board.is_game_over():
                    ended[i] = 'played on to checkmate' if board.is_checkmate() else 'played on to a draw'
                    # a real game record ends here; the model should now say "game over"
    ended = [e or 'still going at the limit' for e in ended]
    plies = [len(r) - 1 for r in rows]
    print(f'{games} games against itself, {sum(plies):,} moves in all, average {np.mean(plies):.0f} plies')
    for kind in sorted(set(ended), key=ended.count, reverse=True):
        print(f'  {ended.count(kind):4d}  {kind}')
    illegal = ended.count('illegal move')
    print(f'  illegal moves: {illegal} in {sum(plies) + illegal:,} ({illegal / (sum(plies) + illegal):.2%})')
    mates = [i for i, e in enumerate(ended) if 'checkmate' in e]
    if mates:
        i = min(mates, key=lambda i: abs(plies[i] - 60))
        game = chess.pgn.Game.from_board(boards[i])
        print('\nOne of its games that ends in checkmate:\n' + str(game.mainline_moves()) + ' ' + boards[i].result())


@torch.no_grad()
def random_games(model, games=300, plies=80, seed=0):
    """Positions from games of random legal moves: nothing like human play, so memory of real games cannot help."""
    rng = np.random.default_rng(seed)
    hits = {}
    for _ in range(games):
        board, row, legal = chess.Board(), [BOS], []
        while len(row) <= plies and not board.is_game_over():
            moves = list(board.legal_moves)
            legal.append({TOKEN[m.uci()] for m in moves})
            move = moves[rng.integers(len(moves))]
            row.append(TOKEN[move.uci()])
            board.push(move)
        best = model(torch.tensor([row[:-1]]))[0, :, :len(MOVES)].argmax(-1).tolist()
        for ply, (b, ok) in enumerate(zip(best, legal)):
            hits.setdefault(min(ply // 20, 3), []).append(b in ok)
    print('Top move legal in games of random moves: ' + ', '.join(
        f'plies {k * 20}-{k * 20 + 19 if k < 3 else "80"} {np.mean(v):.1%}' for k, v in sorted(hits.items()))
        + f', overall {np.mean(sum(hits.values(), [])):.1%}')


if __name__ == '__main__':
    model, step = load(sys.argv[1])
    print(f'{sys.argv[1]}: step {step}, {model.size() / 1e6:.1f}M parameters\n')
    openings(model)
    print()
    self_play(model)
    print()
    random_games(model)
