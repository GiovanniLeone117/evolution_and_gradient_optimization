# AUTHOR: Gino Leone

"""
This file implements a classical genetic algorithm that optimizes variable solutions for
finding the roots of continuous 5th degree polynomials to 2 decimal precision in the form of
a_1x_1^5 + | - a_2x_2^4.... + | - ... a_nx_n^1 + | - c = 0 where a_n, x_n and c are all real numbers.
The algorithm will use a population of potential candidate solutions and will utilize selection,
and mutation to optimize the population towards the set of solutions that
satisfy the equation. Crossover will not be used in this implementation
"""

import numpy as np
import matplotlib.pyplot as plt
import random

POPULATION_SIZE = 10
NUM_GENERATIONS = 100
#CROSSOVER_RATE = 0.8 traditional gene crossover will not be used in this implementation
MUTATION_RATE = 0.1

# Define the polynomial parameters
COEFFICIENTS = np.array([1, -1, -5, 5, 4, -4]) # Coefficients for x in the equation
b = 0 # Value for the right hand side of the equation.
TOURNAMENT_SIZE = 5 # the number of individuals to be selected for the tournament selectiion process


def initialize_population(population_size, lower_limit, upper_limit, precision):
    """
    Initialize the population where a single gene represents a candidate variable solution to 4 decimal places
    and a chromosome represents the set of variables in the equation.
    :param population_size: the number of candidate solutions for x
    :param lower_limit: the lower bound of the search space for x
    :param upper_limit: the upper bound of the search space for x
    :param precision: the decimal precision of x
    :return: an array of candidate solutions for x as float values within 2 decimal precision
    """
    rng = np.random.default_rng()
    random_floats = rng.uniform(lower_limit, upper_limit, size=population_size)
    candidate_solutions = np.round(random_floats, precision)
    return candidate_solutions


def get_fitness(individuals, coefficients) -> np.ndarray:
    """
    Get all the fitness values for each individual x. The fitness function will be defined
    as the absolute difference between the left and right hand side of the equation
    :param canidate_solutions:
    :param coefficients:
    :return: a 1D array representing the fitness values for each individual candidate solution x
    """
    candidate_solutions = np.polyval(coefficients, individuals)
    fitness_values = abs(candidate_solutions - b)
    return fitness_values


def roulette_wheel_selection(population, fitness_values) -> np.ndarray:
    """
    Selects individuals from the population as parents for the next generations
    using roulette wheel selection. The probability of selecting an individual
    is directly proportional to its fitness. Individuals with lower fitness
    values (closer to the real solution) have a higher chance of being selected.
    :param population:
    :param fitness:
    :return:
    """
    # Calculate the total fitness value of the entire population
    total_fitness = np.sum(fitness_values)
    pop_size = len(population)

    # Get the probability of selecting each individual
    # probabilities = fitness / total_fitness
    probabilities = (1 - (fitness_values / total_fitness)) / (pop_size - 1)

    # Select individuals based on their probabilities
    selected_indices = np.random.choice(np.arange(len(population)), size=len(population), p=probabilities)
    return population[selected_indices]


def tournament_selection(population, fitness_values, tournament_size=TOURNAMENT_SIZE):
    """
    Selects the best individuals from the population based on a subset
    of randomly chosen individuals (the tournament). The individual with the best fitness
    in the tournament is selected for the next generation
    """
    pop_size = len(population)
    contestants = np.random.randint(0, pop_size, size=(pop_size, tournament_size))
    best_in_each = np.argmin(fitness_values[contestants], axis=1)
    winners = contestants[np.arange(pop_size), best_in_each]   # back to population indices
    return population[winners]


def creep_mutation(individuals):
    """
    Adds or subtracts a small two decimal value to the individual x candidate
    """
    for i in range(len(individuals)):
        if random.random() < MUTATION_RATE:
            #generate a random two decimal value between 0 and .20
            random_val = round(random.random() * .20, 2)
            if random.random() < 0.5:
                individuals[i] += random_val
            else:
                individuals[i] -= random_val

    return individuals


def run_genetic_algorithm():
    """
    Run the genetic algorithm for a specified number of generations.
    """

    # Track the best fitness value in each generation
    best_fitness_history = []
    mean_fitness_history = []
    best_chromosomes = []

    # Initialize the population
    population = initialize_population(POPULATION_SIZE, -10.00, 10.00, 2)
    for _ in range(NUM_GENERATIONS):
        # Calculate fitness of each individual in the population
        fitness = get_fitness(population, COEFFICIENTS)
        best_fitness_history.append(np.min(fitness))
        mean_fitness_history.append(np.mean(fitness))
        best_chromosomes.append(population[np.argmin(fitness)])
        #selected_individuals = roulette_wheel_selection(population, fitness)
        selected_individuals = tournament_selection(population, fitness)

        population = creep_mutation(selected_individuals)

    print("Fitness History:", [round(float(x), 2) for x in best_fitness_history])
    print("Chromosome", [round(float(x), 2) for x in best_chromosomes])

    return best_fitness_history, mean_fitness_history, best_chromosomes


def plot_fitness(best_history, mean_history=None):
    """
    Plots the best mean fitness |a.x - b| against generation.
    """
    TITLE_SIZE = 18
    LABEL_SIZE = 14


    generations = np.arange(1, len(best_history) + 1)

    plt.figure(figsize=(8, 5))
    plt.plot(generations, best_history, label="Best fitness in population")
    if mean_history is not None:
        plt.plot(generations, mean_history, label="Mean fitness in entire population", alpha=0.7)

    # Symlog handles a residual of exactly 0 (a true solution), which a plain log axis cannot show
    plt.yscale("symlog", linthresh=1)
    plt.xlabel("Generation", fontsize=LABEL_SIZE)
    plt.ylabel("Fitness |a·x − b| (log scale)", fontsize=LABEL_SIZE)
    plt.title("Genetic algorithm: loss vs generation", fontsize=TITLE_SIZE)
    plt.legend()
    plt.grid(True, which="both", alpha=0.3)
    plt.tight_layout()
    plt.show()


def main():
    """
    individuals = initialize_population(100, -7.50, 7.50, 2)
    print(individuals[0])
    fitness_values = get_fitness(individuals, COEFFICIENTS)
    pop = roulette_wheel_selection(individuals, fitness_values)
    print(pop)
    print("pop after mutation")
    pop_after_mutation = creep_mutation(pop)
    print(pop_after_mutation)
    """
    best_history, mean_history, best_individual = run_genetic_algorithm()
    plot_fitness(best_history, mean_history)


if __name__ == "__main__":
    main()



