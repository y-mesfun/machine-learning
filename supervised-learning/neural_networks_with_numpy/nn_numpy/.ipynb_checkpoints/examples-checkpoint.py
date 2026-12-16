import numpy as np
from sklearn.datasets import fetch_california_housing, make_circles
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from nn_numpy import (
    NeuralNetwork,
    ce_loss,
    grad_ce_loss,
    grad_sigmoid,
    grad_tanh,
    mse_loss,
    sigmoid,
    tanh,
)


def init_mlp(layer_dims: list[int], scale_factor: float = 1.0) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Initialisiert Gewichte (Xavier-artig) und Biases für [in_dim, h1, ..., out_dim]."""
    weights = []
    biases = []
    for fan_in, fan_out in zip(layer_dims[:-1], layer_dims[1:]):
        w = np.random.randn(fan_out, fan_in) * np.sqrt(scale_factor / fan_in)
        b = np.zeros(fan_out)
        weights.append(w)
        biases.append(b)
    return weights, biases


def run_circles_example() -> None:
    np.random.seed(42)
    x, y = make_circles(n_samples=1000, factor=0.6, noise=0.05, random_state=42)
    y = y.reshape(-1, 1)
    x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.25, random_state=42)

    w, b = init_mlp([2, 30, 20, 12, 1], scale_factor=1.0)
    clf = NeuralNetwork(w, b, sigmoid, grad_sigmoid, ce_loss, grad_ce_loss, task="classification")

    print("--- Classification (make_circles) ---")
    clf.evaluate(x_test, y_test)
    clf.train(x_train, y_train, epochs=2000, lr=0.05, batch_size=64, log_every=500)
    clf.evaluate(x_test, y_test)


# def run_housing_example() -> None:
#     np.random.seed(42)
#     data = fetch_california_housing()
#     x, y = data.data, data.target.reshape(-1, 1)

#     x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)

#     scaler_x = StandardScaler()
#     scaler_y = StandardScaler()
#     x_train_s = scaler_x.fit_transform(x_train)
#     x_test_s = scaler_x.transform(x_test)
#     y_train_s = scaler_y.fit_transform(y_train)

#     w, b = init_mlp([x_train_s.shape[1], 32, 16, 1], scale_factor=1.0)
#     reg = NeuralNetwork(w, b, tanh, grad_tanh, mse_loss, grad_mse_loss, task="regression")

#     print("\n--- Regression (California Housing) ---")
#     reg.fit(x_train_s, y_train_s, epochs=300, lr=0.01, batch_size=128, log_every=100)

#     preds_test = scaler_y.inverse_transform(reg.forward(x_test_s))
#     mae = np.mean(np.abs(y_test - preds_test))
#     rmse = np.sqrt(np.mean((y_test - preds_test) ** 2))
#     print(f"Test MAE:  {mae:.4f}")
#     print(f"Test RMSE: {rmse:.4f}")


if __name__ == "__main__":
    run_circles_example()
#     run_housing_example()