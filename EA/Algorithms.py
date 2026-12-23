import math
import random
import csv
import os

def do_crowding_distance(individuals, fixed = False):
    '''Crowding distance of Deb et al. (2002). The original implementation (fixed = False) adds the
    accumulated distance to itself on every objective pass, i.e. for two objectives it computes
    2 * d_1 + d_2 instead of d_1 + d_2; fixed = True computes the standard sum.

    individuals: the solutions of one nondominated front (NSGA-II only calls this for the front
                 that no longer fits completely into the next population).
    Returns the same list, sorted by the last objective, with the attribute cdistance set on every
    individual. A larger cdistance means the solution lies in a less crowded region of the front.'''
    m = len(individuals[0].fitness)   # number of objectives (2 for the moMST problem)
    n = len(individuals)              # number of solutions in this front

    # initialize crowding distances
    for i in range(n):
        individuals[i].cdistance = 0.0

    # determine min and max values for all objectives, used to normalize the distances so that
    # objectives with large cost values do not dominate the sum
    f_max = [max([ind.fitness[i] for ind in individuals]) for i in range(m)]
    f_min = [min([ind.fitness[i] for ind in individuals]) for i in range(m)]

    norm = [f_max[i] - f_min[i] for i in range(m)]
    # Workaround: sometimes we get an error because f_max[i] = f_min[i] and thus be have a zero division
    # (e.g. all solutions of the front have the same value in objective i); dividing by 1 then
    # leaves the (zero) differences of this objective unchanged
    for i in range(m):
        if norm[i] < 0.001:
            norm[i] = 1

    # one pass per objective: sort the front by objective i and add the normalized side length of
    # the cuboid around each solution, spanned by its two neighbors in this sorted order
    for i in range(m):
        individuals.sort(key = lambda e: e.fitness[i])
        # the extreme solutions of objective i are always kept, so they get an infinite distance;
        # inf stays inf in all later passes, since inf + x = inf
        individuals[0].cdistance = float('inf')
        individuals[n - 1].cdistance = float('inf')
        # inner solutions: distance between the left neighbor j - 1 and the right neighbor j + 1
        for j in range(1, n - 1):
            if fixed:
                # standard crowding distance: d_1 + d_2 + ... + d_m
                individuals[j].cdistance += (individuals[j + 1].fitness[i] - individuals[j - 1].fitness[i]) / norm[i]
            else:
                # original implementation, kept for reproducibility of earlier runs: the current
                # value is added to itself before adding d_i, so earlier objectives are weighted
                # more (for m = 2: 2 * d_1 + d_2)
                individuals[j].cdistance += individuals[j].cdistance + (individuals[j + 1].fitness[i] - individuals[j - 1].fitness[i]) / norm[i]

    return individuals

def dominates(x, y):
    '''Pareto dominance for minimization: True if the fitness vector x dominates y, i.e. x is not
    worse than y in any objective and strictly better in at least one.'''
    n = len(x)   # number of objectives
    assert len(x) == len(y)
    # not worse in every objective and strictly better in at least one
    return all([x[i] <= y[i] for i in range(n)]) and any([x[i] < y[i] for i in range(n)])

def do_fast_nondominated_sorting(individuals):
    """
    Fast non-dominated sorting algorithm proposed by Deb.

    Non-dominated sorting expects a set of points and returns a set of non-dominated layers. In short
    words this is done as follows: the non-dominated points of the entire set
    are determined and assigned rank 1. Afterwards all points with the current
    rank are removed, the rank is increased by one and the procedure starts again.
    This is done until the set is empty, i.e., each point is assigned a rank.

    Deb, K., Pratap, A., and Agarwal, S. A Fast and Elitist Multiobjective Genetic
    Algorithm: NSGA-II. IEEE Transactions on Evolutionary Computation, 6 (8) (2002),
    182-197.

    individuals: list of NSGA2Individual objects with evaluated fitness (in NSGA-II: R = P + Q).
    Returns a list of layers (fronts) F_1, F_2, ..., each a list of individuals. Note that the last
    entry of the returned list is always an empty layer, which marks the end of the loop below.
    Runtime: O(M N^2) for M objectives and N individuals, dominated by the pairwise comparison.
    """
    # layers[k] holds the individuals of front F_{k+1}, layers_indices[k] their positions in individuals
    layers = [[]]
    layers_indices = [[]]

    n = len(individuals)

    # stores the number of individuals by which a point is dominated
    dom_counter = [0] * n

    # non-domination rank
    ranks = [0] * n

    # list of point IDs a point dominates
    dom_elements = [[] for _ in range(n)]

    # iterate pairs of individuals and check dominance relation
    for i in range(n):
        for j in range(n):
            if dominates(individuals[i].fitness, individuals[j].fitness):
                dom_elements[i].append(j)
            elif dominates(individuals[j].fitness, individuals[i].fitness):
                dom_counter[i] += 1

        # all non-dominated individuals are assigned rank 1
        if dom_counter[i] == 0:
            ranks[i] = 1
            layers[0].append(individuals[i])
            layers_indices[0].append(i)

    # now determine the remaining ranks: removing front k lowers the dominance counter of every
    # point it dominates; points whose counter drops to 0 are only dominated by earlier fronts
    # and therefore form the next front k + 1
    k = 0
    while len(layers_indices[k]) > 0:
        layer2 = []           # individuals of the next front
        layer2_indices = []   # their indices
        for i in layers_indices[k]:
            for j in dom_elements[i]:
                dom_counter[j] = dom_counter[j] - 1
                # j is not dominated by any point outside the fronts found so far
                if dom_counter[j] == 0:
                    ranks[j] = k + 2
                    layer2.append(individuals[j])
                    layer2_indices.append(j)

        k += 1
        # an empty layer2 ends the while loop, so it stays as the last (empty) entry of layers
        layers.append(layer2)
        layers_indices.append(layer2_indices)

    return layers


class NSGA2Individual(object):

    def __init__(self, x):
        """
        NSGA-II individual object.

        Fields:
            x [any]: the individual itself (whatever encoding is used).
            fitness [list[float]]: the individuals' fitness vector.
            cdistance float: the individuals' crowding distance.
        """
        super().__init__()
        self.x = x
        self.fitness = None
        self.cdistance = 0.0
        # operator that produced the individual ('cx', 'mut' or None), used by adaptive_p_crossover
        self.origin = None

    def evaluate(self, objective_fun):
        """
        Calculate the individuals' objective function value.
        The value is cached: an individual is only evaluated once, later calls return the stored
        fitness without calling objective_fun again.
        """

        if self.fitness is None:
            self.fitness = objective_fun(self.x)
        return self.fitness

    def get_solution(self):
        '''Return the encoded solution (here: the spanning tree).'''
        return self.x

    def get_fitness(self):
        '''Return the fitness vector, or None if the individual has not been evaluated yet.'''
        return self.fitness


class NSGA2(object):

    def __init__(self,
        mu: int,
        lambdaa: int,
        initializer,
        objective_fun,
        max_evals: int,
        mutator = None,
        crossover = None,
        p_crossover: float | None = None,
        p_c: float | None = None,
        p_m: float | None = None,
        log_every: int | None = 10,
        on_generation = None,
        distinct_parents: bool = False,
        discard_clones: bool = False,
        max_attempts_factor: int = 100,
        fixed_crowding_distance: bool = False,
        eliminate_duplicates: bool = False,
        adaptive_p_crossover: bool = False,
        p_crossover_min: float = 0.1,
        adaptive_credit: str = 'count') -> None:
        """
        Simplified NSGA-II. This implementation deviates from the NSGA-II by Deb et al. in the following two points:
        * Parent selection is uniformly at random (i.e., not based on binary tournament selection and the partial
          crowding distance order).
        * It allows for a (mu + lambda) strategy with arbitrary integer lambda > 0.

        Reproduction: three mutually exclusive ways to combine a crossover and a mutation operator,
        selected by which of p_crossover / (p_c, p_m) is given:

        * p_crossover ("either/or"): each offspring is generated by crossover of two randomly sampled
          parents with probability p_crossover, and by mutation of a single randomly sampled parent
          with probability 1 - p_crossover. Never both for the same offspring. p_crossover may also be
          a function gen -> probability (e.g. a decaying schedule); it is then evaluated once at the
          start of every generation, with gen = 0 for the first offspring generation.
        * adaptive_p_crossover (requires a float p_crossover as start value): p_crossover is adapted after
          every survival selection in the spirit of NSGA-IIa (Nebro et al. 2013). The contribution of each
          operator is measured on the offspring of this generation that survive into the next population:
          - adaptive_credit = 'count' (NSGA-IIa): the number of survivors per operator,
            p_crossover = n_cx / (n_cx + n_mut).
          - adaptive_credit = 'rate': the survivors per offspring the operator produced, which removes the
            bias towards the operator that is currently used more often,
            p_crossover = r_cx / (r_cx + r_mut) with r_cx = n_cx / used_cx, r_mut = n_mut / used_mut.
          The result is clipped to [p_crossover_min, 1 - p_crossover_min] so that neither operator dies out.
          If no offspring survives (or, for 'rate', one operator was not used), p_crossover is kept. The
          value used in every generation goes to p_crossover_history, the tuples
          (n_cx, n_mut, used_cx, used_mut) to contribution_history.
        * p_c and p_m ("independent Bernoulli trials"): for each offspring, a base individual is first
          obtained by crossover of two randomly sampled parents with probability p_c, or otherwise (prob.
          1 - p_c) by copying a single randomly sampled parent unchanged. That base is then, independently,
          mutated with probability p_m (left as-is otherwise). So an offspring can end up as crossover-only,
          crossover-then-mutation, mutation-of-a-single-parent-only, or an untouched copy of one parent,
          unlike p_crossover, where exactly one of crossover/mutation always happens, never both, never
          neither.
        * Neither given: if a crossover operator is given, offspring are generated by crossing two randomly
          sampled parents; the result is additionally mutated if a mutator is given (i.e. equivalent to
          p_c = 1.0, p_m = 1.0 if both operators are given). If no crossover operator is given, offspring
          are generated by mutating a single randomly sampled parent (mutator required in that case).

        on_generation (optional): observer called as on_generation(gen, parents, offspring, survivors)
        once for the initial population (gen = 0, parents = offspring = None) and after every survival
        selection (parents = P_{gen-1}, offspring = Q_gen, survivors = P_gen). It must not consume
        random numbers, so a run with an observer stays identical to one without.

        Duplicate handling for crossover (both off by default, which keeps the original sampling and
        therefore the original random number stream; used for crossover-only runs and p_crossover):
        * distinct_parents: the second parent is redrawn until its tree (edge set) differs from the first
          parent's tree. If all trees in the population are identical, the pair is accepted as drawn.
        * discard_clones (requires distinct_parents): an offspring identical to one of its two parents is
          discarded without evaluation and does not count towards the lambda offspring; a new parent pair
          is drawn instead. After max_attempts_factor * lambda crossover calls in one generation, clones
          are accepted to guarantee termination.
        Counters are collected in self.repro_stats.

        Survival selection (both off by default, i.e. the original behaviour):
        * fixed_crowding_distance: standard crowding distance d_1 + ... + d_m instead of the original
          implementation's 2 * d_1 + d_2 (see do_crowding_distance).
        * eliminate_duplicates: before survival selection, every tree (edge set) that already occurs
          earlier in R = P + Q is removed (parents come first, so a clone of a surviving tree is the
          one removed). If fewer than mu distinct trees remain, removed duplicates are added back in
          their original order until R has mu elements.
        """
        super().__init__()

        # parameter checks: the reproduction modes exclude each other (see docstring)
        assert mu >= 5
        assert lambdaa >= 1
        assert mutator is not None or crossover is not None
        if p_crossover is not None:
            assert p_c is None and p_m is None
            assert crossover is not None and mutator is not None
            if not callable(p_crossover):
                assert 0.0 < p_crossover < 1.0
        if adaptive_p_crossover:
            assert p_crossover is not None and not callable(p_crossover)
            assert 0.0 <= p_crossover_min < 0.5
            assert adaptive_credit in ('count', 'rate')
            assert p_crossover_min <= p_crossover <= 1.0 - p_crossover_min
        if p_c is not None or p_m is not None:
            assert p_crossover is None
            assert p_c is not None and p_m is not None
            assert crossover is not None and mutator is not None
            assert 0.0 <= p_c <= 1.0
            assert 0.0 <= p_m <= 1.0
        if distinct_parents or discard_clones:
            assert crossover is not None and p_c is None and p_m is None
            assert p_crossover is not None or mutator is None
        if discard_clones:
            assert distinct_parents

        self.mu = int(mu)             # population size
        self.lambdaa = int(lambdaa)   # number of offspring per generation (lambda is a Python keyword)
        self.initializer = initializer
        self.objective_fun = objective_fun
        self.mutator = mutator
        self.crossover = crossover
        # a callable p_crossover is a schedule over the generations (see docstring)
        self.p_crossover_schedule = p_crossover if callable(p_crossover) else None
        self.p_crossover = p_crossover(0) if callable(p_crossover) else p_crossover
        self.p_crossover_history = []
        self.adaptive_p_crossover = adaptive_p_crossover
        self.p_crossover_min = p_crossover_min
        self.adaptive_credit = adaptive_credit
        self.contribution_history = []
        self.p_c = p_c
        self.p_m = p_m
        self.max_evals = max_evals

        # calculate number of generations: the initial population costs mu evaluations, every
        # generation lambda more (e.g. mu = lambda = 100 and max_evals = 10100 give 100 generations)
        self.max_gens = math.ceil((self.max_evals - self.mu) / self.lambdaa)

        self.log_every = log_every
        self.on_generation = on_generation

        self.distinct_parents = distinct_parents
        self.discard_clones = discard_clones
        self.max_attempts_factor = max_attempts_factor
        self.fixed_crowding_distance = fixed_crowding_distance
        self.eliminate_duplicates = eliminate_duplicates
        self.duplicates_removed = 0
        # counters of the duplicate handling in crossover_child
        self.repro_stats = dict(cx_calls = 0, parent_redraws = 0, no_distinct_partner = 0,
                                clones_discarded = 0, clones_accepted_at_cap = 0)

        # number of function evaluations
        self.evals = 0
        self.gens = 0

        # history: copies of the population every log_every generations (see run and write_result)
        self.pf = None
        self.history = []

    def sample_parents(self):
        '''Draw lambda parent indices uniformly at random (with replacement) for mutation.'''
        return [random.randint(0, self.mu - 1) for _ in range(self.lambdaa)]

    def sample_parent_pairs(self):
        '''Draw lambda parent index pairs uniformly at random (with replacement) for crossover.
        Both parents of a pair may be the same individual.'''
        return [(random.randint(0, self.mu - 1), random.randint(0, self.mu - 1)) for _ in range(self.lambdaa)]

    @staticmethod
    def tree_key(tree):
        '''Hashable key of a spanning tree: the set of its edges, each stored as (smaller node,
        larger node) so that the orientation of an edge does not matter. Two trees with the same
        edge set get the same key, regardless of their edge order.'''
        return frozenset((e.v, e.w) if e.v < e.w else (e.w, e.v) for e in tree.get_edges())

    def crossover_child(self, P, keys, attempts):
        '''One crossover offspring with the duplicate handling of distinct_parents / discard_clones.
        keys[i] is the edge set of P[i]; attempts counts crossover calls of this generation.'''
        st = self.repro_stats
        # repeat until an offspring is accepted (only loops more than once with discard_clones)
        while True:
            # draw both parents uniformly at random
            i = random.randint(0, self.mu - 1)
            j = random.randint(0, self.mu - 1)
            if keys[j] == keys[i]:
                if all(k == keys[i] for k in keys):
                    # the whole population consists of the same tree: no distinct partner exists,
                    # so the pair is accepted as drawn
                    st['no_distinct_partner'] += 1
                else:
                    # redraw the second parent until its tree differs from the first one
                    while keys[j] == keys[i]:
                        st['parent_redraws'] += 1
                        j = random.randint(0, self.mu - 1)
            child = self.crossover(P[i].x, P[j].x)
            st['cx_calls'] += 1
            attempts[0] += 1   # attempts is a one-element list so the count persists across calls
            if not self.discard_clones:
                return child
            # discard_clones: only accept the offspring if it differs from both parents
            ck = self.tree_key(child)
            if ck != keys[i] and ck != keys[j]:
                return child
            # safety cap: accept the clone after too many crossover calls in this generation
            if attempts[0] >= self.max_attempts_factor * self.lambdaa:
                st['clones_accepted_at_cap'] += 1
                return child
            st['clones_discarded'] += 1

    def adapt_p_crossover(self, Q, P):
        '''NSGA-IIa style update of p_crossover from the offspring Q that survived into P.'''
        # identify survivors by object identity, since different individuals can share a fitness
        survivors = {id(ind) for ind in P}
        # surviving offspring per operator
        n_cx = sum(1 for ind in Q if ind.origin == 'cx' and id(ind) in survivors)
        n_mut = sum(1 for ind in Q if ind.origin == 'mut' and id(ind) in survivors)
        # offspring produced per operator in this generation
        used_cx = sum(1 for ind in Q if ind.origin == 'cx')
        used_mut = len(Q) - used_cx
        self.contribution_history.append((n_cx, n_mut, used_cx, used_mut))
        if self.adaptive_credit == 'rate':
            # survival rate per operator; without offspring of one operator no rate exists,
            # so p_crossover is kept
            if used_cx == 0 or used_mut == 0:
                return
            n_cx, n_mut = n_cx / used_cx, n_mut / used_mut
        if n_cx + n_mut > 0:
            # share of crossover in the credit, clipped so that neither operator dies out
            p = n_cx / (n_cx + n_mut)
            self.p_crossover = min(1.0 - self.p_crossover_min, max(self.p_crossover_min, p))

    def run(self) -> list:
        '''Run NSGA-II until max_gens generations are done.
        Returns the final population P (mu individuals) and the history of logged populations.
        One generation: create lambda offspring Q from P, evaluate them, merge R = P + Q, sort R
        into nondominated fronts and fill the next P front by front; the front that no longer fits
        completely is cut by crowding distance.'''

        # initialise population
        P = [NSGA2Individual(self.initializer()) for _ in range(self.mu)]
        # print(f"Number of individuals in initial population: {len(P)}")

        # calculate fitness
        P_fitness = [x.evaluate(self.objective_fun) for x in P]
        self.evals = self.mu

        if self.on_generation is not None:
            self.on_generation(self.gens, None, None, P)

        if self.log_every is not None:
            if (self.gens % self.log_every) == 0:
                self.history.append(P[:])

        # main loop
        while self.gens < self.max_gens:
            # update p_crossover for this generation (schedule) or record the current adaptive value
            if self.p_crossover_schedule is not None:
                self.p_crossover = self.p_crossover_schedule(self.gens)
                assert 0.0 < self.p_crossover < 1.0
                self.p_crossover_history.append(self.p_crossover)
            if self.adaptive_p_crossover:
                self.p_crossover_history.append(self.p_crossover)
            # generate offspring
            # print(f"|P_{self.gens}| = {len(P)}")

            # the branches below are the reproduction modes of the docstring; origins records
            # which operator produced each child ('cx' or 'mut'), needed for adaptive_p_crossover
            if self.distinct_parents:
                # crossover with duplicate handling (crossover_child), else mutation
                keys = [self.tree_key(ind.x) for ind in P]   # edge sets of the current parents
                attempts = [0]
                children, origins = [], []
                for _ in range(self.lambdaa):
                    if self.p_crossover is None or random.random() < self.p_crossover:
                        children.append(self.crossover_child(P, keys, attempts))
                        origins.append('cx')
                    else:
                        i = random.randint(0, self.mu - 1)
                        children.append(self.mutator(P[i].x))
                        origins.append('mut')
            elif self.p_crossover is not None:
                # "either/or" hybrid: crossover with probability p_crossover, mutation otherwise
                children, origins = [], []
                for _ in range(self.lambdaa):
                    if random.random() < self.p_crossover:
                        i, j = random.randint(0, self.mu - 1), random.randint(0, self.mu - 1)
                        children.append(self.crossover(P[i].x, P[j].x))
                        origins.append('cx')
                    else:
                        i = random.randint(0, self.mu - 1)
                        children.append(self.mutator(P[i].x))
                        origins.append('mut')
            elif self.p_c is not None:
                # independent trials: crossover (p_c) or copy, then mutation with probability p_m
                children = []
                for _ in range(self.lambdaa):
                    if random.random() < self.p_c:
                        i, j = random.randint(0, self.mu - 1), random.randint(0, self.mu - 1)
                        child = self.crossover(P[i].x, P[j].x)
                    else:
                        i = random.randint(0, self.mu - 1)
                        child = P[i].x.copy()
                    if random.random() < self.p_m:
                        child = self.mutator(child)
                    children.append(child)
            elif self.crossover is not None:
                # crossover only (pure CX), followed by mutation if a mutator is given
                pairs = self.sample_parent_pairs()
                children = [self.crossover(P[i].x, P[j].x) for i, j in pairs]
                if self.mutator is not None:
                    children = [self.mutator(child) for child in children]
            else:
                # mutation only (e.g. pure USGS-PRE)
                parents = [P[i] for i in self.sample_parents()]
                children = [self.mutator(x.x) for x in parents]

            # wrap the children as individuals and evaluate them (lambda evaluations)
            Q = [NSGA2Individual(child) for child in children]
            if self.adaptive_p_crossover:
                for ind, origin in zip(Q, origins):
                    ind.origin = origin
            Q_fitness = [x.evaluate(self.objective_fun) for x in Q]
            self.evals += self.lambdaa
            self.gens += 1

            # Combine population and offspring
            P_parents = P   # kept for the on_generation observer
            R = P + Q       # 2 * mu candidates for mu = lambda (elitist (mu + lambda) selection)
            if self.eliminate_duplicates:
                # keep the first occurrence of every edge set; parents come first in R, so a clone
                # of a parent is the copy that is removed. If fewer than mu unique trees remain,
                # duplicates are added back in their original order to fill R up to mu
                seen, unique, dups = set(), [], []
                for ind in R:
                    key = self.tree_key(ind.x)
                    (dups if key in seen else unique).append(ind)
                    seen.add(key)
                self.duplicates_removed += max(0, len(dups) - max(0, self.mu - len(unique)))
                R = unique + dups[:max(0, self.mu - len(unique))]
            # print(f"|R_{self.gens}| = {len(R)}")
            # print(len(R))

            # Now do the survival selection
            layers = do_fast_nondominated_sorting(R)
            #print(layers)

            # add complete fronts F_1, F_2, ... as long as they fit into the next population
            P = []
            i = 0
            while i < len(layers) and len(layers[i]) > 0 and ((len(P) + len(layers[i])) <= self.mu):
                P = P + layers[i] # append the entire layer
                i += 1

            # number of elements that need to be selected for to complete to next population
            if len(P) < self.mu:
                no_missing = self.mu - len(P)

                # now do crowding distance calculation on the i-th layer
                remaining = do_crowding_distance(layers[i], fixed = self.fixed_crowding_distance)
                # print(f"{self.gens}: |P| = {len(P)}, missing = {no_missing}, |remaining| = {len(remaining)}")

                # least crowded solutions first, so the selected part of the front stays spread out
                remaining.sort(key = lambda e: e.cdistance, reverse = True)

                P = P + remaining[0:no_missing]

            # credit the operators by how many of their offspring survived into P
            if self.adaptive_p_crossover:
                self.adapt_p_crossover(Q, P)

            if self.on_generation is not None:
                self.on_generation(self.gens, P_parents, Q, P)

            if self.log_every is not None:
                if (self.gens % self.log_every) == 0:
                    self.history.append(P[:])

        # note: if max_gens is a multiple of log_every, the final population was already logged in
        # the last loop iteration and is appended a second time here
        if self.log_every is not None:
            if (self.gens % self.log_every) == 0:
                self.history.append(P[:])

        self.final_population = P

        return P, self.history

    def write_result(self, outpath, total_time):
        '''Write the results of a finished run into outpath:
        trajectory.csv (fitness of every logged population), pf.csv (fitness of the final
        population) and runtime.csv (total_time of the run).'''
        # write trajectory/history; the generation is reconstructed from the position in history,
        # assuming one entry every log_every generations
        file = os.path.join(outpath, "trajectory.csv")
        with open(file, "w", newline = '') as csvfile:
            csvwriter = csv.writer(csvfile, delimiter = ",")
            csvwriter.writerow(["gen","c1","c2"])
            for i, pop in enumerate(self.history):
                gen = i * self.log_every
                for ind in pop:
                    csvwriter.writerow([str(gen)] + [str(x) for x in ind.fitness])

        # final approximation
        file = os.path.join(outpath, "pf.csv")
        with open(file, "w", newline = '') as csvfile:
            csvwriter = csv.writer(csvfile, delimiter = ",")
            csvwriter.writerow(["c1","c2"])
            for ind in self.final_population:
                csvwriter.writerow([str(x) for x in ind.fitness])

        # time
        file = os.path.join(outpath, "runtime.csv")
        with open(file, "w", newline = '') as csvfile:
            csvwriter = csv.writer(csvfile, delimiter = ",")
            csvwriter.writerow([str(total_time)])

