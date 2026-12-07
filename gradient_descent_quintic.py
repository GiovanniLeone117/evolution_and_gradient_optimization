# AUTHOR: Gino Leone

"""
This file implements a gradient descent algorithm for solving continuous 5th
degree polynomials in the form of p(x) = a_1x_1^5 + | - a_2x_2^4.... + | - ... a_nx_n^1 + | - c = 0
where a_n, x_n and c are all read numbers. The goal is to find the roots of the polynomial
where p(x) = 0. Continuous is defined as the polynomial being differentiable at all points in its domain.
"""
import numpy as np
import matplotlib.pyplot as plt

# Coefficients for the quintic equation
COEFFICIENTS = [1, -1, -5, 5, 4, -4] # The real valued root solutions is x = 1, x = -1, x = 0
X = 0.4 # Random initial guess for x

solution = 1
tolerant_residual = 1e-10

# Converge if x is this close to the known root solution
ROOT = 1

# HYPERPARAMETERS
#TODO this is a fixed learning rate, adjust it to be adaptive to the gradient to prevent overshooting the minimum of the loss function.
LEARNING_RATE = 0.001
NUM_ITERATIONS = 1000000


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
    gradient = np.clip(gradient, -200, 200)
    return gradient


def update_x(gradient, current_x):
    """
    Update the value of x by subtracting the product of the learning rate and gradient
    from the current x
    """
    return current_x - LEARNING_RATE * gradient


def gradient_descent(x: float):
    """
    Run the gradient descent algorithm for a specified number of iterations.
    Each iteration will adjust the value of x to achieve optimization
    of the loss function.
    """
    x_history, loss_history, gradient_history = [], [], []

    for i in range(NUM_ITERATIONS):
        loss, p_x = loss_calculation(x)
        gradient = gradient_calculation(x)

        if i % PRINT_EVERY == 0:
            print(f"Iteration {i + 1}: Loss = {loss}, Gradient = {gradient}, x = {x}")

        x = update_x(gradient, x)

        x_history.append(x)
        loss_history.append(loss)
        gradient_history.append(gradient)

        #if abs(p_x) <= tolerant_residual:
            #print("Converged")
            #break

        if abs(x - ROOT) <= 1e-6:
            print(f"Converged at iteration {i + 1}")
            break

    return np.array(x_history), np.array(loss_history), np.array(gradient_history)



def plot_iterations(x_hist, loss_hist, grad_hist,
                    optimizer_name="Classical gradient descent", details=None):
    """
    Plots the residual |p(x)| (square root of the loss) against iteration.
    A log-spaced subset of iterations is plotted, which keeps the figure light
    and still shows the early behavior.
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
    x_hist, loss_hist, gradient_hist = gradient_descent(X)
    plot_iterations(x_hist, loss_hist, gradient_hist)


if __name__ == "__main__":
    main()


