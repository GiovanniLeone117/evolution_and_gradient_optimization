# Evolution and Gradient Optimization

A comparative study of how evolutionary and gradient-based optimization algorithms converge on continuous and discrete problems.

## Overview

This project implements a genetic algorithm and several first-order gradient-based algorithms: classical gradient descent, gradient descent with momentum, AdaGrad, RMSProp, and Adam. It evaluates their convergence behavior on two types of problems:

- **Multivariable linear Diophantine equations** (discrete): find non-negative integers x₁ … xₙ such that a₁x₁ + a₂x₂ + … + aₙxₙ = b.
- **Single-variable quintic polynomials** (continuous): find the roots of p(x) = a₅x⁵ + a₄x⁴ + … + a₀ = 0.

| Algorithm family | Diophantine equations | Quintic polynomials |
|---|---|---|
| Genetic algorithm | ✓ | ✓ (to 2 decimal places) |
| Gradient-based (classical GD, momentum, AdaGrad, RMSProp, Adam) | | ✓ |

For the gradient-based methods, the loss is the squared residual p(x)², and for the genetic algorithms, fitness is the absolute difference between the left and right hand side of the equation. Convergence is shown by plotting the loss/fitness against iteration (or generation).

## Project Structure

| File | Description |
|---|---|
| `classical_ga_diophantine.py` | Genetic algorithm for linear Diophantine equations |
| `<your quintic GA file>.py` | Genetic algorithm for quintic roots |
| `gradient_descent_quintic.py` | Classical gradient descent for quintic roots |
| `adaptive_gd_quintic.py` | Momentum, AdaGrad, RMSProp, and Adam for quintic roots |

## Requirements

- Python 3
- NumPy
- Matplotlib

```
pip install numpy matplotlib
```

## Usage

Run any file directly, for example:

```
python gradient_descent_quintic.py
```

Each run produces a plot of the residual against iteration (or generation).

## Configuration

Settings are defined as variables near the top of each file.

**Equation**

- `COEFFICIENTS` holds the coefficients of the equation you want to experiment with.
  - Quintic files: list the coefficients from the highest power to the constant term. For example, x⁵ − x is `[1, 0, 0, 0, -1, 0]`.
  - Diophantine file: list the coefficients a₁ … aₙ.
- `b` is the right-hand-side constant of the equation.
- In `classical_ga_diophantine.py`, set `CHROMOSOME_LENGTH` to the number of coefficients (the number of variables).

**Gradient-based algorithms**

- In `gradient_descent_quintic.py` and `adaptive_gd_quintic.py`, set the starting point with the `X` variable.
- In `adaptive_gd_quintic.py`, choose the algorithm to run with the `OPTIMIZER` variable.

**Hyperparameters**

All other hyperparameters (learning rate, number of iterations or generations, population size, mutation rate, tournament size, and so on) can be adjusted in each file as you see fit.
