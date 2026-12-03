from sklearn.neural_network import MLPClassifier

RANDOM_STATE = 37
HIDDEN_LAYER_SIZES = (64,)
ACTIVATION = "relu"
SOLVER = "adam"
ALPHA = 1e-4
LEARNING_RATE_INIT = 1e-3
MAX_ITER = 400


def build_mlp(
    hidden_layer_sizes: tuple[int, ...] = HIDDEN_LAYER_SIZES,
    activation: str = ACTIVATION,
    solver: str = SOLVER,
    alpha: float = ALPHA,
    learning_rate_init: float = LEARNING_RATE_INIT,
    max_iter: int = MAX_ITER,
    random_state: int = RANDOM_STATE,
) -> MLPClassifier:
    
    return MLPClassifier(
        hidden_layer_sizes=hidden_layer_sizes,
        activation=activation,
        solver=solver,
        alpha=alpha,
        learning_rate_init=learning_rate_init,
        max_iter=max_iter,
        random_state=random_state,
    )


if __name__ == "__main__":
    print(build_mlp())
