"""Variable-chain task: follow a chain of assignments to find a digit.

Example (hops = 3), shown as text:
    c=b  x=7  b=a  a=4  y=x  ...  SEP  c      -> label 4
because c = b = a = 4.

The assignments are shuffled, so the model must follow pointers.
"hops" is the chain length. More hops = a harder problem.
Every example has the same number of assignments (n_pairs), so the
sequence length is fixed and only the difficulty changes.
"""

import random

import torch

N_DIGITS = 10


class ChainTask:
    def __init__(self, n_pairs: int = 32, n_vars: int = 48, max_distractor_len: int = 16):
        assert n_vars >= n_pairs, "each assignment needs its own variable name"
        self.n_pairs = n_pairs
        self.n_vars = n_vars
        self.max_distractor_len = max_distractor_len
        # Token ids: 0..9 digits, 10..10+n_vars-1 variables, then SEP.
        self.var_offset = N_DIGITS
        self.sep = N_DIGITS + n_vars
        self.vocab_size = self.sep + 1
        self.seq_len = 2 * n_pairs + 2
        self.n_classes = N_DIGITS

    def _chain(self, names, rng):
        """Assignments for one chain: names[0]=digit, names[i]=names[i-1]."""
        pairs = [(names[0], rng.randrange(N_DIGITS), True)]
        for prev, cur in zip(names, names[1:]):
            pairs.append((cur, prev, False))
        return pairs, pairs[0][1]

    def sample(self, hops: int, rng: random.Random):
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

        tokens = []
        for lhs, rhs, rhs_is_digit in pairs:
            tokens.append(self.var_offset + lhs)
            tokens.append(rhs if rhs_is_digit else self.var_offset + rhs)
        tokens += [self.sep, self.var_offset + query]
        return tokens, label

    def batch(self, batch_size: int, hops, rng: random.Random):
        """hops: an int, or a (lo, hi) range sampled uniformly per example."""
        xs, ys = [], []
        for _ in range(batch_size):
            h = hops if isinstance(hops, int) else rng.randint(hops[0], hops[1])
            x, y = self.sample(h, rng)
            xs.append(x)
            ys.append(y)
        return torch.tensor(xs, dtype=torch.long), torch.tensor(ys, dtype=torch.long)


if __name__ == "__main__":
    task = ChainTask()
    x, y = task.sample(3, random.Random(0))
    print(len(x), x, "->", y)
