# AUTHOR: Gino Leone

"""
This file implements different variants adaptive gradient descent algorithms for solving continuous 5th
degree polynomials in the form of p(x) = a_1x_1^5 + | - a_2x_2^4.... + | - ... a_nx_n^1 + | - c = 0
where a_n, x_n and c are all real numbers. The goal is to find the roots of the polynomial
where p(x) = 0. Continuous is defined as the polynomial being differentiable at all points in its domain.
"""

import numpy as np
import matplotlib.pyplot as plt
import math

# Coefficients for the quintic equation
COEFFICIENTS = [1, 0, 0, 0, -1, 0] # The real valued root solutions is x = -1.1
X = 0.6 # Initial guess for x

# solution = 1

# Converge if f(x) is this close to 0
tolerant_residual = 1e-5

# Converge if x is this close to the known root solution
ROOT = 1

# HYPERPARAMETERS
LEARNING_RATE = 0.001
NUM_ITERATIONS = 10000
BETA1 = 0.98 # This hyperparameter is used to calculate the weighted moving average of previous gradients
BETA2 = 0.90

OPTIMIZER = "ADAGRAD" # Options: "GD_MOMENTUM", "ADAM", "RMSPROP", "ADAGRAD"

PRINT_EVERY = 1000


def loss_calculation(x: float):
    """
    The loss function is defined as p(x) squared. Where p(x) is the quintic equation.
    :return: loss: the loss value for the current x
    """
    p_x = np.polyval(COEFFICIENTS, x)
    loss = p_x ** 2
    return loss, p_x


def gradient_calculation(x: float):
    """
    Using the chain rule, the derivative of the loss function with respect to x is defined as
    2 * p(x) * p'(x) where p'(x) is the derivative of the quintic equation. This function
    will calculate the gradient of the loss function with respect to x. Since this is a
    single dimensional optimization problem, the gradient is just defined as the derivative
    of the loss function with respect to x.
    """
    p_x = np.polyval(COEFFICIENTS, x)
    p_prime_x = np.polyval(np.polyder(COEFFICIENTS), x)

    # Bound the gradient to avoid exploding slopes
    gradient = 2 * p_x * p_prime_x
    # gradient = np.clip(gradient, -200, 200)
    return gradient


def first_moment_calculation(gradient, mt, iteration):
    """
    Calculate the weighted moving average of the previous gradients
    with bias correction (first moment)
    """
    new_mt = (BETA1 * mt) + (1 - BETA1) * gradient
    bias_corrected_mt = new_mt / (1 - BETA1**iteration)
    return bias_corrected_mt, new_mt


def second_moment_calculation(gradient, vt, iteration):
    """
    Calculate the weighted moving average of the previous squared gradients
    with bias correction (second moment)
    """
    new_vt = (BETA2 * vt) + (1 - BETA2) * (gradient ** 2)
    bias_corrected_vt = new_vt / (1 - BETA2**iteration)
    return bias_corrected_vt, new_vt


def update_x(current_x, gradient, first_moment, second_moment, squared_gradient_sum, epsilon = 1e-8):
    """
    Update the value of x by subtracting the product of the learning rate and momentum
    from the current x
    """
    # Use Adam parameter update rule
    if OPTIMIZER == "ADAM":
        return current_x - LEARNING_RATE * (first_moment / (math.sqrt(second_moment) + epsilon))

    # Use RMSProp parameter update rule
    elif OPTIMIZER == "RMSPROP":
        return current_x - LEARNING_RATE * (gradient / (math.sqrt(second_moment) + epsilon))

    # Use AdaGrad parameter update rule
    elif OPTIMIZER == "ADAGRAD":
        return current_x - LEARNING_RATE * (gradient / (math.sqrt(squared_gradient_sum) + epsilon))

    # Use momentum only to calculate the parameter update
    elif OPTIMIZER == "GD_MOMENTUM":
        return current_x - LEARNING_RATE * first_moment


def gradient_descent(x: float, uncorrected_mt, uncorrected_vt, squared_gradient_sum):
    """
    Run the gradient descent algorithm for a specified number of iterations.
    Each iteration will adjust the value of x to achieve optimization
    of the loss function.
    """
    x_history, loss_history, gradient_history = [], [], []


    for t in range(1, NUM_ITERATIONS):
        loss, p_x = loss_calculation(x)
        gradient = gradient_calculation(x)
        corrected_mt, uncorrected_mt = first_moment_calculation(gradient, uncorrected_mt, t)
        corrected_vt, uncorrected_vt = second_moment_calculation(gradient, uncorrected_vt, t)
        squared_gradient_sum += gradient * gradient

        #print(f"Iteration {t}: Loss = {loss}, Gradient = {gradient}, x = {x}, squared_gradient_sum = {squared_gradient_sum}, first_moment = {corrected_mt}, second_moment = {corrected_vt}")
        if t % PRINT_EVERY == 0:
            print(f"Iteration {t}: Loss = {loss}, Gradient = {gradient}, x = {x}, first_moment = {corrected_mt}, second_moment = {corrected_vt}")

        x = update_x(x, gradient, corrected_mt, corrected_vt, squared_gradient_sum)

        x_history.append(x)
        loss_history.append(loss)
        gradient_history.append(gradient)

        #if abs(p_x) <= tolerant_residual:
            #print("Converged")
            #break

        if abs(x - ROOT) <= 1e-6:
            print("Converged")
            break

    return np.array(x_history), np.array(loss_history), np.array(gradient_history)


def plot_iterations(x_hist, loss_hist, grad_hist,
                    optimizer_name="AdaGrad", details=None):
    """
    Plots the loss (p(x)^2) against iteration.
    :param optimizer_name: shown in the title, e.g. "Momentum", "AdaGrad", "Adam"
    :param details: text shown in parentheses after the name; defaults to the learning rate
    """
    # Font sizes (same as the genetic algorithm plot)
    TITLE_SIZE = 18
    LABEL_SIZE = 16
    TICK_SIZE = 14

    if details is None:
        details = f"learning rate = {LEARNING_RATE}"

    n = len(loss_hist)
    iters = np.arange(1, n + 1)
    idx = np.unique(np.logspace(0, np.log10(n), 2000).astype(int)) - 1

    residual = np.maximum(loss_hist, 1e-300)    # floor avoids log(0)

    plt.figure(figsize=(10, 6))
    plt.loglog(iters[idx], residual[idx], linewidth=2)
    plt.xlabel("Iteration (log scale)", fontsize=LABEL_SIZE)
    plt.ylabel("Loss p(x)^2 (log scale)", fontsize=LABEL_SIZE)
    plt.title(f"{optimizer_name} ({details})", fontsize=TITLE_SIZE)
    plt.tick_params(axis="both", which="major", labelsize=TICK_SIZE)
    plt.grid(True, which="both", alpha=0.3)
    plt.tight_layout()
    plt.show()


def main():

    """
    # Test one iteration
    loss = loss_calculation(X)
    gradient = gradient_calculation()
    print(loss, gradient)
    new_x = update_x(gradient, X)
    print(new_x)
    """
    x_hist, loss_hist, gradient_hist = gradient_descent(X, 0, 0, 0)
    plot_iterations(x_hist, loss_hist, gradient_hist)

if __name__ == "__main__":
    main()
