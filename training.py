import pandas as pd
import numpy as np
import json

from matplotlib import pyplot as plt
from pandas import DataFrame
from numpy import ndarray

ITER = 1000
LEARNING_RATE = 0.1

def load_data(filename: str) -> tuple[ndarray, ndarray]:

    df: DataFrame = pd.read_csv(filename)

    if df.shape[1] != 2:
        raise ValueError(f"{filename} doit contenir 2 colonnes")
    
    x_train = df.iloc[:, 0].to_numpy(dtype=float)
    y_train = df.iloc[:, 1].to_numpy(dtype=float)

    if len(x_train) == 0:
        raise ValueError(f"{filename} ne contient aucune ligne")

    if not (np.isfinite(x_train).all() and np.isfinite(y_train).all()):
        raise ValueError(f"{filename} contient des valeurs NaN ou infinies")

    training_set = (x_train, y_train)
    return (training_set)

def f(t0, t1, x):
    y = t0 +  x * t1
    return y

def cost_rate(t0, t1, x_train, y_train):

    m = len(x_train)
    cost_sum = 0

    for i in range(m):

        fx = f(t0, t1, x_train[i])

        diff = (fx - y_train[i]) ** 2
        cost_sum += diff

    cost_rate = cost_sum / (2 * m)
    return (cost_rate)

def get_tmp_thetas(t0: float, t1: float, x_train: ndarray, y_train: ndarray):

    m = len(x_train)

    d_t0 = 0
    d_t1 = 0

    for i in range(m):
        fx = f(t0, t1, x_train[i])

        d_t0 += fx - y_train[i]
        d_t1 += (fx - y_train[i]) * x_train[i]

    d_t0 = LEARNING_RATE * d_t0 / m
    d_t1 = LEARNING_RATE * d_t1 / m

    tmp = (t0 - d_t0, t1 - d_t1)
    return tmp

def train(x_train: ndarray, y_train: ndarray):

    norm_t0: float = 0
    norm_t1: float = 0

    x_max = x_train.max()
    x_min = x_train.min()
    delta_x = x_max - x_min

    if delta_x == 0:
        raise ValueError("Not valid training set")

    x_norm = (x_train - x_min) / delta_x

    for i in range(ITER):
        norm_t0, norm_t1 = get_tmp_thetas(norm_t0, norm_t1, x_norm, y_train)

        if (i % 200 == 0):
            print("cost_rate: ", cost_rate(norm_t0, norm_t1, x_norm, y_train))

    t1 = norm_t1 / delta_x
    t0 = norm_t0 - x_min * t1

    return (t0, t1)

def save_param(t0: float, t1: float, filename: str):
    data = {
        "theta_0": t0,
        "theta_1": t1,
    }
    with open(filename, "w", encoding="utf-8") as file:
        json.dump(data, file, indent=2)

def display_graph(x_train: ndarray, y_train: ndarray, t0, t1):
    plt.scatter(x_train, y_train)
    plt.xlabel("Mealage (Km)")
    plt.ylabel("Price (Euros)")

    x_line = np.array([x_train.min(), x_train.max()], dtype=float)
    y_line = t0 + t1 * x_line
    plt.plot(x_line, y_line, color="red", linewidth=2, label="Régression linéaire")

    plt.savefig("regression.png", dpi=150, bbox_inches="tight")
    plt.close()

def main():

    try:
        x_train, y_train = load_data('data.csv')
        t0, t1 = train(x_train, y_train)
        save_param(t0, t1, 'thetas.json')
        display_graph(x_train, y_train, t0, t1)

    except Exception as e:
        print("error: ", e)

if __name__ == '__main__':
    main()

