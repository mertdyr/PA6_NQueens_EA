"""
Intelligent Systems practical task 5 tests
"""

from copy import deepcopy as copy


def check_individual(ind):
    """
    Check an individual for correctness

    Check if encoding is a permutation
    Check if fitness is positive or 0
    """
    ref = set(range(len(ind.encoding)))
    check1 = set(ind.encoding) == ref
    check2 = ind.fitness >= 0
    return check1 and check2


class BaseTest:
    """
    Base for all tests
    """
    def __init__(self, ea):
        self.ea = ea

    def __call__(self):
        print(self, end="")


class InitTest(BaseTest):
    """
    Test correct Initialization of Individuals
    """
    def __init__(self, ea, n):
        super().__init__(ea)
        self.n = n

    def __call__(self):
        super().__call__()
        individuals = [self.ea.ind_type(self.ea.n) for _ in range(self.n)]
        result = [check_individual(ind) for ind in individuals]
        if not all(result):
            failures = filter(lambda x: not x[1], zip(individuals, result))
            print("\n\tFailed Instances: ", list(zip(*failures))[0])
        print(f" -> {all(result)}")
        return all(result)

    def __str__(self):
        return f"Init Test ({self.n} Instances)"


class MutationTest(BaseTest):
    """
    Test Mutation Operator for correctness

    Check if produced individual is a permutation
    Check if mutants are different
    """
    def __init__(self, ea, ind):
        super().__init__(ea)
        self.ind = ea.ind_type(ind)

    def __call__(self):
        super().__call__()
        mutant = self.ea.mutate(copy(self.ind))
        check1 = check_individual(mutant)
        check2 = mutant != self.ind
        result = check1 and check2
        if not check1:
            print(f"\n\t {self.ind} -> {mutant}: invalid individual generated")
        if not check2:
            print(f"\n\t {self.ind} -> {mutant}: mutant identical")
        print(f" -> {result}")
        return result

    def __str__(self):
        return f"Mutation Test ({self.ind})"


class CrossoverTest(BaseTest):
    """
    Test Crossover Operator for correctness

    Check if produced children are correct permutations
    Check if produced children are different from parents
    Check if correct number of children are produced
    """
    def __init__(self, ea, ind1, ind2):
        super().__init__(ea)
        self.parents = [self.ea.ind_type(ind) for ind in (ind1, ind2)]

    def __call__(self):
        super().__call__()
        children = self.ea.crossover(self.parents)
        check1 = all(check_individual(ind) for ind in children)
        check2 = len(children) == 2
        check3 = all(ind not in self.parents for ind in children)
        result = check1 and check2 and check3
        if not check1:
            print(f"\n\t {self.parents} -> {children}: invalid individuals generated!")
        if not check2:
            print(f"\n\t {self.parents} -> {children}: wrong number of children generated!")
        if not check3:
            print(f"\n\t {self.parents} -> {children}: some children are identical to their parents!")
        print(f" -> {result}")
        return result

    def __str__(self):
        return f"Crossover Test {self.parents}"


class EATest(BaseTest):
    """
    Test EA for correct solving of the N-Queens Problem
    """
    def __call__(self):
        super().__call__()
        result = self.ea.population[0]
        while self.ea:
            result = self.ea(False)
            if result.fitness == 0:
                break
        if result.fitness != 0:
            print(f"\n\tBest result after {self.ea.max_i} {result}: EA did not solve the problem!")
        print(f" -> {result.fitness == 0}")
        return result.fitness == 0

    def __str__(self):
        return f"EA Test ({self.ea.n:2d} Queens)"


def run_tests(tests):
    """
    Run all passed tests
    """
    return [test() for test in tests]
