# AUTHOR: Gino Leone

"""
This file implements a classical genetic algorithm for solving linear diophantine equations
of the form a_1x_1 + a_2x_2 + ... a_nx_n = b where a_i and b are integers and x_i are
non-negative integers. The algorithm will use a population of potential candidate solutions
and will utilize selection, crossover and mutation to optimize the population towards the
set of integer solutions that satisfy the equation.
"""

import numpy as np
import matplotlib.pyplot as plt
import random

# Define the hyperparameters
POPULATION_SIZE = 10000
NUM_GENERATIONS = 100
CROSSOVER_RATE = 0.8
MUTATION_RATE = 0.1
TOURNAMENT_SIZE = 2
TOURNAMENT_P = .6

# Define the diophantine equation parameters
CHROMOSOME_LENGTH = 6 # Number of variables in the equation
COEFFICIENTS = np.array([12985, 32638, 86017, 196447, 509007, 1147333]) # Coefficients for each variable in the equation
b = 3332450 # Value for the right hand side of the equation


def initialize_population(population_size, chromosome_length, upper_limit) -> np.ndarray:
    """
    Initializes a population of individuals for the genetic algorithm.
    Each individual is represented as a single chromosome, which is a vector of
    non-negative integers. The population is randomly initialized with values between
    0 and a specified upper limit for each variable in the equation.
    :param population_size:
    :param chromosome_length: The number of variables in the equation
    :param upper_limit:
    :return: np.ndarray: A 2D array representing the initialized population of individuals.
    """
    # initialize 2d population array with random integers between 0 and upper_limit for each variable in the equation
    population = np.zeros((population_size, chromosome_length), dtype=int)
    for i in range(chromosome_length):
        upper_bound = b // COEFFICIENTS[i]
        column = np.random.randint(0, upper_bound + 1, size = population_size)
        population[:, i] = column
    return population
    return np.random.randint(0, upper_limit + 1, size=(population_size, chromosome_length))


def get_fitness(individuals, coefficients, b) -> np.ndarray:
    """
    Calculates the fitness of each individual in the population. The fitness
    is defined as the absolute difference between the left hand and right
    hand side of the equation.
    :param individuals:
    :param coefficients:
    :param b: The real solution to the equation
    :return: np.ndarray: A 1D array representing the fitness of each individual in the population.
    """
    # Calculate the candidate solution of the equation for each individual
    candidate_solutions = np.dot(individuals, coefficients)

    # Get the fitness of each individual
    # (absolute difference between candidate solution and the real solution)
    fitness = np.abs(candidate_solutions - b)
    return fitness


def stochastic_tournament_selection(population, fitness, tournament_size=TOURNAMENT_SIZE,
                         p_best=TOURNAMENT_P) -> np.ndarray:
    """
    Selects parents via probabilistic tournament selection. For each slot,
    tournament_size individuals are drawn at random (with replacement) and
    ranked by fitness (lowest residual is best). The best wins with
    probability p_best, the second best with p_best * (1 - p_best), and so on.
    Setting p_best = 1.0 recovers deterministic tournament selection.
    """
    pop_size = len(population)
    contestants = np.random.randint(0, pop_size, size=(pop_size, tournament_size))

    # Rank the contestants in each tournament from best (lowest residual) to worst
    order = np.argsort(fitness[contestants], axis=1)
    ranked = np.take_along_axis(contestants, order, axis=1)

    # Probability that the i-th best contestant wins: p * (1 - p)^i
    # The last rank gets the leftover probability so everything sums to 1
    probs = p_best * (1 - p_best) ** np.arange(tournament_size)
    probs[-1] = (1 - p_best) ** (tournament_size - 1)

    picks = np.random.choice(tournament_size, size=pop_size, p=probs)
    winners = ranked[np.arange(pop_size), picks]
    return population[winners]


def uniform_crossover(parent_1, parent2) -> tuple[np.ndarray, np.ndarray]:
    """
    Performs uniform crossover: each gene is taken from parent_1 or parent2 with
    equal probability, and the second offspring receives the opposite choice.
    """
    mask = np.random.rand(len(parent_1)) < 0.5
    offspring_1 = np.where(mask, parent_1, parent2)
    offspring_2 = np.where(mask, parent2, parent_1)
    return offspring_1, offspring_2


def scramble_mutation(individuals) -> list:
    """
    Randomly selects a subset of genes (in this case, a subset of the
    variables in the equation) and shuffles their values to create a new individual.
    :param individuals:
    :param mutation_rate:
    :return: a list of potentially mutated individuals
    """
    for individual in individuals:
        if random.random() < MUTATION_RATE:
            # Randomly select a subset of genes to shuffle
            num_genes_to_shuffle = random.randint(1, len(individual))
            genes_to_shuffle = random.sample(range(len(individual)), num_genes_to_shuffle)

            # Shuffle the selected genes
            shuffled_genes = np.random.permutation(individual[genes_to_shuffle])
            individual[genes_to_shuffle] = shuffled_genes

    return individuals


def run_genetic_algorithm():
    """
    Runs the genetic algorithm to find integer solutions to the specified linear
    diophantine equation
    """
    # Track the best fitness value in each generation
    best_fitness_history = []
    mean_fitness_history = []
    best_chromosomes = []

    # Initialize the population
    population = initialize_population(POPULATION_SIZE, CHROMOSOME_LENGTH, 400)
    for _ in range(NUM_GENERATIONS):

        # Calculate fitness of each individual in the population
        fitness = get_fitness(population, COEFFICIENTS, b)
        best_fitness_history.append(np.min(fitness))
        mean_fitness_history.append(np.mean(fitness))
        best_chromosomes.append(population[np.argmin(fitness)])

        parents = stochastic_tournament_selection(population, fitness, TOURNAMENT_SIZE)
        offspring = []

        # Shuffle the parents to create random pairs for crossover
        np.random.shuffle(parents)
        for i in range(0, len(parents), 2):

            # Apply crossover probability
            if np.random.rand() < CROSSOVER_RATE:
                candidate_1, candidate_2 = uniform_crossover(parents[i], parents[i+1])
            else:
                candidate_1, candidate_2 = parents[i], parents[i+1]

            offspring.extend([candidate_1, candidate_2])

        # Apply potential mutation to the offspring
        mutated_offspring = scramble_mutation(offspring)
        population = np.array(mutated_offspring)

    clean_history = [int(f) for f in best_fitness_history]
    min_loss_index = clean_history.index(min(clean_history))
    min_fitness_index = np.argmin(best_fitness_history)
    best_individual = best_chromosomes[min_loss_index]
    best_fitness = best_fitness_history[min_fitness_index]
    print(best_individual)
    print(best_fitness)
    # print(clean_history)
    #for chromosome in best_chromosomes:
        #print(chromosome)

    #return best_fitness_history, mean_fitness_history
    return best_fitness


def plot_fitness(best_history, mean_history=None):
    """
    Plots the best (and optionally mean) residual |a.x - b| against generation.
    """
    TITLE_SIZE = 18
    LABEL_SIZE = 14
    TICK_SIZE = 14
    LEGEND_SIZE = 14


    generations = np.arange(1, len(best_history) + 1)

    plt.figure(figsize=(8, 5))
    plt.plot(generations, best_history, label="Best fitness in population")
    if mean_history is not None:
        plt.plot(generations, mean_history, label="Mean fitness in entire population", alpha=0.7)

    # symlog handles a residual of exactly 0 (a true solution), which a plain log axis cannot show
    plt.yscale("symlog", linthresh=1)
    plt.xlabel("Generation", fontsize=LABEL_SIZE)
    plt.ylabel("Fitness |a·x − b| (log scale)", fontsize=LABEL_SIZE)
    plt.title("Genetic algorithm: loss vs generation", fontsize=TITLE_SIZE)
    plt.legend()
    plt.grid(True, which="both", alpha=0.3)
    plt.tight_layout()
    plt.show()


def main():
    for i in range(1000):
        best_fitness = run_genetic_algorithm()
        if best_fitness == 0:
            print(f"Found a solution at iteration {i + 1}")
            break

    #plot_fitness(best_history, mean_history)

if __name__ == "__main__":
    main()



"""
ARCHIVE




def one_point_crossover(parent1, parent2) -> tuple[np.ndarray, np.ndarray]:
    crossover_point = random.randint(1, len(parent1) - 1)
    offspring_1 = np.concatenate((parent1[:crossover_point], parent2[crossover_point:]))
    offspring_2 = np.concatenate((parent2[:crossover_point], parent1[crossover_point:]))
    return offspring_1, offspring_2
    
    def roulette_wheel_selection(population, fitness) -> np.ndarray:
 
    # Calculate the total fitness value of the entire population
    total_fitness = np.sum(fitness)
    pop_size = len(population)

    # Get the probability of selecting each individual
    # probabilities = fitness / total_fitness
    probabilities = (1 - (fitness / total_fitness)) / (pop_size - 1)

    # Select individuals based on their probabilities
    selected_indices = np.random.choice(np.arange(len(population)), size=len(population), p=probabilities)
    return population[selected_indices]


def tournament_selection(population, fitness, tournament_size=TOURNAMENT_SIZE) -> np.ndarray:
  
    pop_size = len(population)
    contestants = np.random.randint(0, pop_size, size=(pop_size, tournament_size))
    best_in_each = np.argmin(fitness[contestants], axis=1)
    winners = contestants[np.arange(pop_size), best_in_each]
    return population[winners]
"""
