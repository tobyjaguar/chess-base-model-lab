"""How well does the model play? Scored on real held-out games, one question per position."""
import chess
import numpy as np
import torch

from .tokenizer import MOVES, TOKEN


class LegalityTest:
    """At every position of some held-out games: is the model's favourite move legal, and is it the one played?

    The model sees only the moves so far. Legal moves are worked out once, here, and never shown to it.
    """

    def __init__(self, games, count, length):
        self.items, chance = [], []
        for i in range(min(count, len(games.starts))):
            tokens = games.game(i)[:-1][:length]             # BOS and the moves
            legal = np.zeros((len(tokens) - 1, len(MOVES)), dtype=bool)
            board = chess.Board()
            for ply, t in enumerate(tokens[1:]):
                ids = [TOKEN[m.uci()] for m in board.legal_moves]
                legal[ply, ids] = True
                chance.append(1 / len(ids))
                board.push_uci(MOVES[t])
            self.items.append((torch.from_numpy(tokens), torch.from_numpy(legal)))
        self.random_match = float(np.mean(chance))           # what picking a random legal move would score

    @torch.no_grad()
    def __call__(self, model, device):
        hits = {'legal': [], 'match': [], 'mass': []}
        plies = []
        for tokens, legal in self.items:
            tokens, legal = tokens.to(device), legal.to(device)
            logits = model(tokens[None, :-1])[0].float()
            probs = logits.softmax(-1)[:, :len(MOVES)]       # includes the chance given to "game over"
            best = probs.argmax(-1)
            hits['legal'].append(legal.gather(1, best[:, None])[:, 0].float().cpu())
            hits['match'].append((best == tokens[1:]).float().cpu())
            hits['mass'].append(((probs * legal).sum(-1) / probs.sum(-1)).cpu())
            plies.append(torch.arange(len(best)))
        legal, plies = torch.cat(hits['legal']), torch.cat(plies)
        out = {'legal': legal.mean(), 'legal_mass': torch.cat(hits['mass']).mean(),
               'match': torch.cat(hits['match']).mean()}
        for low, high in ((0, 10), (10, 40), (40, 80), (80, 10 ** 6)):
            here = (plies >= low) & (plies < high)
            if here.any():
                out[f'legal_ply_{low}+'] = legal[here].mean()
        return {k: round(float(v), 4) for k, v in out.items()}
