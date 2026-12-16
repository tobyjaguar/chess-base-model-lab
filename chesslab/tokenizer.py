"""One token per chess move, in UCI form (from-square, to-square, optional promotion)."""
import chess


def _all_moves():
    """Every move any piece could ever make: queen lines and knight jumps, plus pawn promotions."""
    empty = chess.Board(None)
    moves = []
    for a in chess.SQUARES:
        for piece in (chess.QUEEN, chess.KNIGHT):
            empty.set_piece_at(a, chess.Piece(piece, chess.WHITE))
            moves += [chess.Move(a, b).uci() for b in empty.attacks(a)]
            empty.remove_piece_at(a)
        for start_rank, end_rank in ((6, 7), (1, 0)):
            if chess.square_rank(a) != start_rank:
                continue
            for f in range(max(0, chess.square_file(a) - 1), min(7, chess.square_file(a) + 1) + 1):
                b = chess.square(f, end_rank)
                moves += [chess.Move(a, b, promotion=p).uci()
                          for p in (chess.QUEEN, chess.ROOK, chess.BISHOP, chess.KNIGHT)]
    return sorted(moves)


MOVES = _all_moves()
BOS, EOS = len(MOVES), len(MOVES) + 1        # start and end of a game
VOCAB_SIZE = len(MOVES) + 2
TOKEN = {m: i for i, m in enumerate(MOVES)}


def encode(ucis):
    return [BOS] + [TOKEN[u] for u in ucis] + [EOS]


def decode(tokens):
    return [MOVES[t] for t in tokens if t < len(MOVES)]
