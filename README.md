# Physics-Informed Neural Network (PINN) for Pendulum Motion

A PyTorch implementation of a Physics-Informed Neural Network (PINN) designed to model unforced, undamped simple pendulum motion. The network learns angular displacement dynamics by simultaneously fitting noisy observation points and satisfying the underlying governing Ordinary Differential Equation (ODE).

---

## Overview

Traditional neural networks fit data purely through statistical regression, which can cause overfitting to noisy experimental measurements. This project incorporates physical laws into the loss function to regularize the network predictions.

The motion is governed by the linearized simple pendulum ODE (small-angle approximation):

$$\ddot{\theta}(t) + \frac{g}{L}\theta(t) = 0$$

Where:
* $\theta(t)$ is angular displacement (rad)
* $g = 9.81\text{ m/s}^2$ is gravitational acceleration
* $L = 1.0\text{ m}$ is the pendulum length
* $\omega_n = \sqrt{\frac{g}{L}}$ is the natural frequency

---

## Architecture & Loss Formulation

* **Model Structure:** Multi-Layer Perceptron (MLP) with 4 hidden layers, 32 units per layer, and $\tanh$ activation functions to ensure smooth higher-order derivatives.
* **Automatic Differentiation:** Second-order derivatives ($\ddot{\theta}$) are computed directly with respect to input time $t$ using `torch.autograd.grad`.
* **Composite Loss:**

$$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{exp}} + \lambda_{\text{ODE}} \cdot \mathcal{L}_{\text{ODE}}$$

$$\mathcal{L}_{\text{exp}} = \frac{1}{N} \sum_{i=1}^{N} \left(\hat{\theta}(t_i) - \theta_i\right)^2, \quad \mathcal{L}_{\text{ODE}} = \frac{1}{M} \sum_{j=1}^{M} \left( \ddot{\hat{\theta}}(t_j) + \frac{g}{L}\hat{\theta}(t_j) \right)^2$$

---

## Requirements

Install dependencies via `pip`:

```bash
pip install torch numpy matplotlib seaborn
