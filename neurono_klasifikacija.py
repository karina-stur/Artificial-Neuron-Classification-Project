import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

np.random.seed(52)

# 1. DUOMENU GENERAVIMAS
class_A = np.column_stack((
    np.random.uniform(0, 2.5, 10),
    np.random.uniform(0, 2.5, 10)
))

class_B = np.column_stack((
    np.random.uniform(2.5, 5, 10),
    np.random.uniform(2.5, 5, 10)
))

data = np.vstack((class_A, class_B))
labels = np.array([0]*10 + [1]*10)

df = pd.DataFrame(data, columns=["x", "y"])
df["class"] = labels

X = df[["x", "y"]].values
y_true = df["class"].values

# 2. VARTOTOJO PASIRINKIMAS
chosen_activation = input(
    "Pasirinkite aktyvacijos funkcija ('slenkstine' arba 'sigmoidine'): "
).strip().lower()

if chosen_activation not in ["slenkstine", "sigmoidine"]:
    print("Neteisingas pasirinkimas! Naudojama numatytoji: 'slenkstine'.")
    chosen_activation = "slenkstine"

# 3. NEURONAS
def neuron_output(X, w, b, activation="slenkstine"):
    a = np.dot(X, w) + b

    if activation == "slenkstine":
        return (a >= 0).astype(int)

    elif activation == "sigmoidine":
        sigmoid = 1 / (1 + np.exp(-a))
        return np.round(sigmoid).astype(int)

    else:
        raise ValueError(
            "Aktyvacijos funkcija turi buti 'slenkstine' arba 'sigmoidine'."
        )

# 4. PATIKRA
def check_params(X, y, w, b, activation):
    y_pred = neuron_output(X, w, b, activation=activation)
    return np.array_equal(y_pred, y)

# 5. 3 SPRENDINIU RADIMAS
def find_three_solutions(X, y, activation, seed=0, max_iter=100000):
    np.random.seed(seed)
    solutions = []
    attempts = 0

    while len(solutions) < 3 and attempts < max_iter:
        w = np.random.uniform(-3, 3, 2)
        b = np.random.uniform(-10, 10)

        if check_params(X, y, w, b, activation):
            solutions.append((w, b))

        attempts += 1

    if len(solutions) < 3:
        print(f"Rasti tik {len(solutions)} sprendiniai aktyvacijai '{activation}'.")

    return solutions

# 6. SURANDAME SPRENDINIUS
solutions = find_three_solutions(X, y_true, activation=chosen_activation)

print(f"\n--- {chosen_activation.capitalize()} aktyvacija ---")

for i, (w, b) in enumerate(solutions, 1):
    y_pred = neuron_output(X, w, b, activation=chosen_activation)

    print(f"{i}) w={w}, b={b}")
    print("Tikros klases:", y_true)
    print("Prognozes:", y_pred)
    print(f"Tikslumas: {np.mean(y_pred == y_true) * 100:.2f}%\n")

# 7. VIZUALIZACIJA (tik slenkstinei)
if chosen_activation == "slenkstine":
    plt.figure(figsize=(6, 6))

    plt.scatter(class_A[:, 0], class_A[:, 1],
                color="blue", s=100, label="A klase (0)")
    plt.scatter(class_B[:, 0], class_B[:, 1],
                color="red", s=100, label="B klase (1)")

    x_vals = np.linspace(0, 5, 100)
    colors = ["black", "green", "orange"]

    for idx, (w, b) in enumerate(solutions):
        if w[1] != 0:
            y_vals = -(w[0] / w[1]) * x_vals - b / w[1]

            plt.plot(
                x_vals, y_vals,
                color=colors[idx],
                linestyle="--",
                label=f"Skiriancioji tiese {idx+1}"
            )

            x0 = 2.5
            y0 = -(w[0] / w[1]) * x0 - b / w[1]

            plt.arrow(
                x0, y0, w[0], w[1],
                color=colors[idx],
                width=0.03,
                head_width=0.2,
                length_includes_head=True
            )

    plt.xlabel("X")
    plt.ylabel("Y")
    plt.title("Tieses, skiriancios klases (slenkstine funkcija)")
    plt.legend()
    plt.grid(True)
    plt.gca().set_aspect('equal', adjustable='box')
    plt.axis("equal")
    plt.show()