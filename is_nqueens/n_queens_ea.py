"""
Intteligent Systems Task 5 support module
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from PIL import Image


class Queen:
    """
    Class representing a queen with position on the board.
    """
    def __init__(self, pos_1=None, pos_2=None):
        if pos_1 is not None:
            self.move(pos_1, pos_2)

    def strikes(self, other):
        """
        Pairwise check for striking
        """
        if (self.pos == other.pos).any():
            return True
        d = np.abs(self.pos-other.pos)
        if d[0] == d[1]:
            return True
        return False

    def move(self, pos_1, pos_2=None):
        """
        Move Queen to new position
        """
        if pos_2 is None:
            self.pos = np.array(pos_1, np.int32)
        else:
            self.pos = np.array([pos_1, pos_2], np.int32)
        self.x = self.pos[0]
        self.y = self.pos[1]

    def __eq__(self, other):
        return (self.pos == other.pos).all()

    def __str__(self):
        return f"Queen({self.x}, {self.y})"

    def __repr__(self):
        return f"({self.x}, {self.y})"

    def render(self, ax, n):
        """
        Render Queen to image
        """
        ax.imshow(Image.open("queen_chess.png"), extent=(self.x-0.5, self.x+0.5, self.y-0.5, self.y+0.5))
       
        # horizontal and vertical lines
        lines = [
            ((self.x-0.5, self.y), (-0.5, self.y)),
            ((self.x+0.5, self.y), (n-0.5, self.y)),
            ((self.x, self.y-0.5), (self.x, -0.5)),
            ((self.x, self.y+0.5), (self.x, n-0.5))
        ]

        # lines going from top left to bottom right
        if self.x+self.y < n:
            lines += [
                ((self.x+0.5, self.y-0.5), (self.x+self.y+0.5, -0.5)),
                ((self.x-0.5, self.y+0.5), (-0.5, self.x+self.y+0.5))
            ]
        else:
            lines += [
                ((self.x-0.5, self.y+0.5), (self.x+self.y-n+0.5, n-0.5)),
                ((self.x+0.5, self.y-0.5), (n-0.5, self.x+self.y-n+0.5))
            ]
        

        # lines going from bottom left to top right
        if self.x < self.y:
            lines += [
                ((self.x-0.5, self.y-0.5), (-0.5, self.y-self.x-0.5)),
                ((self.x+0.5, self.y+0.5), (n-0.5-self.y+self.x, n-0.5))
            ]
        else:
            lines += [
                ((self.x-0.5, self.y-0.5), (self.x-self.y-0.5, -0.5)),
                ((self.x+0.5, self.y+0.5), (n-0.5, n-0.5-self.x+self.y))
            ]
        return [Line2D(*zip(*coords), linestyle="--", color="red") for coords in lines]


class Board:
    """
    Chess Board to contain Queens
    """
    def __init__(self, size, queens):
        assert size >= 4, "The N Queens problem is only non-trivial solvable with at least 4 Queens"
        self.size = size
        for queen in queens:
            if not issubclass(Queen, queen.__class__):
                raise ValueError(f"Non-Queen passed to board: {type(queen)}:{queen}")
        self.queens = queens

    def lower_bound(self):
        """
        Return lower indicies of board fields
        """
        return (0, 0)

    def upper_bound(self):
        """
        Return upper indicies of board fields
        """
        return (self.size-1, self.size-1)

    def conflicts(self):
        """
        Count conflicts through Queen strikes
        """
        conflict_sum = 0
        for queen1 in self.queens:
            for queen2 in self.queens:
                if queen1 is queen2:
                    continue
                if queen1.strikes(queen2):
                    conflict_sum += 1
        return conflict_sum

    def filled(self):
        """
        Check if the right amount of Queens is on the board
        """
        return len(self.queens) == self.size

    def __iter__(self):
        return iter(self.queens)

    def __getitem__(self, i):
        return self.queens[i]

    def __setitem__(self, i, queen):
        if not issubclass(Queen, queen.__class__):
            raise ValueError(f"Non-Queen passed to board: {type(queen)}:{queen}")
        self.queens[i] = queen

    def __eq__(self, other):
        if self.size != other.size:
            return False
        for queen_a, queen_b in zip(self.queens, other.queens):
            if queen_a != queen_b:
                return False
        return True

    def render(self):
        """
        Render the board with the Queens
        """
        n = self.size
        fig = plt.figure(figsize=(5, 5))
        ax = plt.gca()
        ax.set_xlim(-0.5, n-0.5)
        ax.set_ylim(-0.5, n-0.5)
        ax.set_xticks(np.arange(0, n))
        ax.set_yticks(np.arange(0, n))
        ax.add_artist(ax.vlines(np.arange(1, n)-0.5, -0.5, n+0.5, colors="black"))
        ax.add_artist(ax.hlines(np.arange(1, n)-0.5, -0.5, n+0.5, colors="black"))
        for queen in self.queens:
            for artist in queen.render(ax, self.size):
                ax.add_artist(artist)
        return fig


class BaseIndividual:
    """
    Base class for implementation of EA Individuals
    """
    def __init__(self, n):
        self.fitness = n**2+1
        self.encoding = None

    def decode(self):
        """
        decode individual to board representation
        """
        raise NotImplementedError("Not yet implemented")

    def __eq__(self, other):
        if self.encoding is None:
            raise NotImplementedError("Not yet implemented")
        return (self.encoding == other.encoding).all()

    def __lt__(self, other):
        if self.encoding is None:
            raise NotImplementedError("Not yet implemented")
        return self.fitness < other.fitness

    def __str__(self):
        if self.encoding is None:
            raise NotImplementedError("Not yet implemented")
        return repr(self)

    def __repr__(self):
        return f"{self.encoding}:{self.fitness}"


class BaseNQueensEA:
    """
    Base class for N-Queens problems solving ea
    """
    def __init__(self, n, mu, lambda_, ind_type):
        """
        n: board size
        mu: Factor to scale population
        lambda: Factor to scale amount of children
        ind_types: Class representing individuals
        """
        self.n = n
        self.mu = mu*n
        self.lambda_ = int(np.ceil(n*mu*lambda_))
        self.lambda_ += self.lambda_ % 2
        self.i = 0
        self.r = 1
        self.s = 1
        self.ind_type = ind_type
        self.population = [self.ind_type(self.n) for _ in range(self.mu)]
        for individual in self.population:
            individual.fitness = self.assess(individual.decode())
        self.best_index = np.argmin(self.population)
        self.best = self.population[self.best_index]

    def __str__(self):
        output = f"{self.n}-Queens EA:\n"
        output += "\tParameters:\n"
        output += f"\t\tμ\t\t: {self.mu}\n"
        output += f"\t\tλ\t\t: {self.lambda_}\n"
        output += "\tIndividuals:\n"
        for individual in self.population:
            output += f"\t\t{individual}\n"
        return output

    def assess(self, queens):
        """
        Assess the amount of conflicts of Queens on the board
        """
        return Board(self.n, queens).conflicts()

    def terminated(self):
        """
        Check for fulfillment of termination criterion
        """
        raise NotImplementedError("Not yet implemented")

    def mutate(self, individual):
        """
        Mutate one invidiual
        """
        raise NotImplementedError("Not yet implemented")

    def crossover(self, parents):
        """
        Recombine multiple parents to new individuals
        """
        raise NotImplementedError("Not yet implemented")

    def select_parents(self, lambda_):
        """
        Select parents from population. Return indices of selectes individuals
        """
        raise NotImplementedError("Not yet implemented")

    def select_env(self, mu):
        """
        Select individuals for next generation. Return indices of selectes individuals
        """
        raise NotImplementedError("Not yet implemented")

    def __bool__(self):
        return not self.terminated()

    def __call__(self, output=True):
        if self.r < 2 or self.s < 2:
            print("Warning: self.r and self.s not set to meaningfull (>=2) values!")
        parent_indices = self.select_parents(self.lambda_)
        children = []
        parents = np.array(self.population)[parent_indices]
        for i in range(int(np.ceil(self.lambda_/self.r))):
            children += list(self.crossover(parents[self.r*i: self.r*(i+1)]))
        for i, _ in enumerate(children):
            children[i] = self.mutate(children[i])
            children[i].fitness = self.assess(children[i].decode())
        self.population += children
        self.population = [self.population[i] for i in self.select_env(self.mu)]
        old_best = self.best
        self.best_index = np.argmin(self.population)
        self.best = self.population[self.best_index]
        if output:
            print(f"Generation {self.i} finished:")
            print(f"\tSolution: {self.best}")
            print(f"\tImprovement:\t{old_best.fitness-self.best.fitness}")
        self.i += 1
        return self.best


# Sanity check for queen strikes
if __name__ == "__main__":
    N = 8

    N = np.arange(-N, N, dtype=int)[:, np.newaxis]
    Z = np.zeros((2*N, 1), dtype=int)

    v = np.hstack([Z, N])
    h = np.hstack([N, Z])
    dP = np.hstack([N, N])
    dN = np.hstack([-N, N])

    o = np.vstack([v, h, dP, dN])

    test_all = set(map(tuple, np.vstack(np.mgrid[0:N, 0:N].T)))

    for x in range(0, N):
        for y in range(0, N):
            pos = np.array((x, y), dtype=int)[np.newaxis, :]
            striked_pos = o+pos
            x_filter = np.logical_and(striked_pos[:, 0] >= 0, striked_pos[:, 0] < N)
            y_filter = np.logical_and(striked_pos[:, 1] >= 0, striked_pos[:, 1] < N)
            filter_all = np.logical_and(x_filter, y_filter)
            striked_queens_pos = np.unique(striked_pos[filter_all], axis=0)
            a = Queen(x, y)
            for pos in striked_queens_pos:
                assert a.strikes(Queen(pos)), f"Queen invalidly not striked {a} vs. {Queen(pos)}"
            unstriked_queens_pos = test_all - set(map(tuple, striked_queens_pos))
            for pos in unstriked_queens_pos:
                assert not a.strikes(Queen(pos)), f"Queen invalidly striked {a} vs. {Queen(pos)}"
