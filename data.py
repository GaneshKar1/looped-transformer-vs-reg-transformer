"""Variable-chain task: follow a chain of assignments to find a digit.

Example (hops = 3), shown as text:
    c=b  x=7  b=a  a=4  y=x  ...  ?=c      -> label 4
because c = b = a = 4.

Each assignment "lhs = rhs" is ONE position with two token ids, shape (2,).
The model embeds both and adds them. So one hop is one attention lookup:
"find the position whose lhs is my rhs". The last position is the query,
written as the assignment "? = c".

The assignments are shuffled, so the model must follow pointers.
"hops" is the chain length. More hops = a harder problem.
Every example has the same number of assignments (n_pairs), so the
input length is fixed and only the difficulty changes. Many short
distractor chains keep the "guess a digit that appears" baseline low.
"""

import random

import torch

N_DIGITS = 10


class ChainTask:
    def __init__(self, n_pairs: int = 64, n_vars: int = 80, max_distractor_len: int = 8):
        assert n_vars >= n_pairs, "each assignment needs its own variable name"
        self.n_pairs = n_pairs
        self.n_vars = n_vars
        self.max_distractor_len = max_distractor_len
        # Token ids: 0..9 digits, 10..10+n_vars-1 variables, then QUERY ("?").
        self.var_offset = N_DIGITS
        self.query_tok = N_DIGITS + n_vars
        self.vocab_size = self.query_tok + 1
        self.seq_len = n_pairs + 1
        self.n_classes = N_DIGITS

    def _chain(self, names, rng):
        """Assignments for one chain: names[0]=digit, names[i]=names[i-1]."""
        pairs = [(self.var_offset + names[0], rng.randrange(N_DIGITS))]
        for prev, cur in zip(names, names[1:]):
            pairs.append((self.var_offset + cur, self.var_offset + prev))
        return pairs, pairs[0][1]

    def sample(self, hops: int, rng: random.Random):
        """Returns (pairs, label). pairs is a list of seq_len (lhs, rhs) ids."""
        assert 1 <= hops <= self.n_pairs
        names = rng.sample(range(self.n_vars), self.n_pairs)
        main, label = self._chain(names[:hops], rng)
        query = names[hops - 1]

        # Fill the rest with distractor chains of random length.
        pairs = list(main)
        rest = names[hops:]
        while rest:
            k = min(len(rest), rng.randint(1, self.max_distractor_len))
            chain, _ = self._chain(rest[:k], rng)
            pairs.extend(chain)
            rest = rest[k:]
        rng.shuffle(pairs)
        pairs.append((self.query_tok, self.var_offset + query))
        return pairs, label

    def batch(self, batch_size: int, hops, rng: random.Random, all_positions: bool = False):
        """hops: an int, or a (lo, hi) range sampled uniformly per example.
        Returns x of shape (B, seq_len, 2) and y of shape (B,): the query answer.
        With all_positions=True, y has shape (B, seq_len): the answer for every
        assignment (what its lhs variable resolves to), query answer last."""
        xs, ys = [], []
        for _ in range(batch_size):
            h = hops if isinstance(hops, int) else rng.randint(hops[0], hops[1])
            x, y = self.sample(h, rng)
            xs.append(x)
            ys.append(solve_all(x) if all_positions else y)
        return torch.tensor(xs, dtype=torch.long), torch.tensor(ys, dtype=torch.long)


def solve_all(pairs):
    """The digit each position resolves to. The query position is last."""
    table = dict(pairs[:-1])
    memo = {}

    def resolve(v):
        path = []
        while v >= N_DIGITS and v not in memo:
            path.append(v)
            v = table[v]
        d = memo.get(v, v)
        for p in path:
            memo[p] = d
        return d

    return [resolve(rhs) for _, rhs in pairs]


def solve(pairs):
    """Reference solver: follow the chain from the query. Used for tests."""
    table = dict(pairs[:-1])
    v = pairs[-1][1]
    while v >= N_DIGITS:
        v = table[v]
    return v


if __name__ == "__main__":
    import statistics

    task = ChainTask()
    rng = random.Random(0)
    for h in (1, 4, 8, 16):
        guess = []
        for _ in range(2000):
            x, y = task.sample(h, rng)
            assert solve(x) == y == solve_all(x)[-1] and len(x) == task.seq_len
            digits = {rhs for _, rhs in x if rhs < N_DIGITS}
            guess.append(1 / len(digits))
        print(f"hops {h:2d}: labels correct, 'guess a present digit' baseline = {statistics.mean(guess):.3f}")
