import numpy as np
import matplotlib.pyplot as plt
from abc import ABC, abstractmethod
from pathlib import Path


class CommonInterface(ABC):

    @abstractmethod
    def load(self, path):
        """Restore learned state from a file."""

    @abstractmethod
    def save(self, path):
        """Persist learned state to a file."""

    @abstractmethod
    def train(self, x, target):
        """Learn from one (input, target) pair; return the error for that pair."""

    @abstractmethod
    def output_for(self, x):
        """Return the output for one input without changing learned state."""


class NeuralNetInterface(CommonInterface):
    """Shared neural network operations shown in the class diagram."""

    @abstractmethod
    def init_weights(self):
        """Randomly initialize parameters and reset momentum."""

    @abstractmethod
    def zero_weights(self):
        """Set parameters and momentum to zero."""

    @staticmethod
    @abstractmethod
    def sigmoid(x):
        """Binary sigmoid activation."""


class NeuralNet(NeuralNetInterface):

    def __init__(self, num_inputs, num_hidden, num_outputs,
                 learning_rate=0.2, momentum=0.0, weight_range=0.5,
                 activation='binary'):
        
        self.num_inputs = num_inputs
        self.num_hidden = num_hidden
        self.num_outputs = num_outputs
        self.lr = learning_rate
        self.momentum = momentum
        self.activation = activation
        self.weight_range = weight_range

        if activation == 'binary':
            self._act = self.sigmoid
            self._act_deriv = self.sigmoid_derivative
        elif activation == 'bipolar':
            self._act = self.bipolar_sigmoid
            self._act_deriv = self.bipolar_sigmoid_derivative

        self.init_weights()

    def init_weights(self):
        num_inputs, num_hidden, num_outputs = self.num_inputs, self.num_hidden, self.num_outputs
        weight_range = self.weight_range

        # Weights: input -> hidden layer
        self.w_ih = np.random.uniform(-weight_range, weight_range, (num_hidden, num_inputs))
        self.b_h = np.random.uniform(-weight_range, weight_range, num_hidden)

        # Weights: hidden -> output layer
        self.w_ho = np.random.uniform(-weight_range, weight_range, (num_outputs, num_hidden))
        self.b_o = np.random.uniform(-weight_range, weight_range, num_outputs)


        self.prev_dw_ih = np.zeros_like(self.w_ih)
        self.prev_db_h = np.zeros_like(self.b_h)
        self.prev_dw_ho = np.zeros_like(self.w_ho)
        self.prev_db_o = np.zeros_like(self.b_o)

    def zero_weights(self):
        for name in ('w_ih', 'b_h', 'w_ho', 'b_o',
                     'prev_dw_ih', 'prev_db_h', 'prev_dw_ho', 'prev_db_o'):
            getattr(self, name).fill(0.0)

    _PARAMS = ('w_ih', 'b_h', 'w_ho', 'b_o',
               'prev_dw_ih', 'prev_db_h', 'prev_dw_ho', 'prev_db_o')

    def save(self, path):
        np.savez(path, **{name: getattr(self, name) for name in self._PARAMS})

    def load(self, path):
        with np.load(path) as data:
            for name in self._PARAMS:
                setattr(self, name, data[name].copy())

    def output_for(self, x):
        y = self.forward(np.asarray(x, dtype=float))[1]
        return float(y[0]) if self.num_outputs == 1 else y

    @staticmethod
    def sigmoid(x):
        # binary sigmoid, range [0, 1]
        return 1.0 / (1.0 + np.exp(-x))

    @staticmethod
    def sigmoid_derivative(y):
        # y is the sigmoid output: f'(x) = y (1 - y)
        return y * (1.0 - y)

    @staticmethod
    def bipolar_sigmoid(x):
        # bipolar sigmoid, range [-1, 1]:  f(x) = 2 / (1 + e^-x) - 1
        return 2.0 / (1.0 + np.exp(-x)) - 1.0

    @staticmethod
    def bipolar_sigmoid_derivative(y):
        # y is the bipolar sigmoid output: f'(x) = 0.5 (1 - y^2)
        return 0.5 * (1.0 - y ** 2)

    # Forward propagatoin
    def forward(self, x):
        s_h = self.w_ih @ x + self.b_h
        z = self._act(s_h)
        s_o = self.w_ho @ z + self.b_o
        y = self._act(s_o)
        return z, y

    def train(self, x, target):
        z, y = self.forward(x)
        error = 0.5 * np.sum((target - y) ** 2)

        delta_o = self._act_deriv(y) * (target - y)

        dw_ho = self.lr * np.outer(delta_o, z) + self.momentum * self.prev_dw_ho
        db_o = self.lr * delta_o + self.momentum * self.prev_db_o
        self.w_ho += dw_ho
        self.b_o += db_o
        self.prev_dw_ho = dw_ho
        self.prev_db_o = db_o

        delta_h = self._act_deriv(z) * (delta_o @ self.w_ho)

        dw_ih = self.lr * np.outer(delta_h, x) + self.momentum * self.prev_dw_ih
        db_h = self.lr * delta_h + self.momentum * self.prev_db_h
        self.w_ih += dw_ih
        self.b_h += db_h
        self.prev_dw_ih = dw_ih
        self.prev_db_h = db_h

        return error

    def train_epoch_batch(self, patterns, targets):
        total_dw_ho = np.zeros_like(self.w_ho)
        total_db_o = np.zeros_like(self.b_o)
        total_dw_ih = np.zeros_like(self.w_ih)
        total_db_h = np.zeros_like(self.b_h)

        for x, t in zip(patterns, targets):
            z, y = self.forward(x)

            delta_o = self._act_deriv(y) * (t - y)
            total_dw_ho += np.outer(delta_o, z)
            total_db_o += delta_o

            delta_h = self._act_deriv(z) * (delta_o @ self.w_ho)
            total_dw_ih += np.outer(delta_h, x)
            total_db_h += delta_h

        dw_ho = self.lr * total_dw_ho + self.momentum * self.prev_dw_ho
        db_o = self.lr * total_db_o + self.momentum * self.prev_db_o
        dw_ih = self.lr * total_dw_ih + self.momentum * self.prev_dw_ih
        db_h = self.lr * total_db_h + self.momentum * self.prev_db_h

        self.w_ho += dw_ho
        self.b_o += db_o
        self.w_ih += dw_ih
        self.b_h += db_h

        self.prev_dw_ho = dw_ho
        self.prev_db_o = db_o
        self.prev_dw_ih = dw_ih
        self.prev_db_h = db_h

    def train_batch(self, patterns, targets, max_epochs=5000, error_threshold=0.05):
        error_history = []
        for epoch in range(1, max_epochs + 1):
            self.train_epoch_batch(patterns, targets)

            err = self.total_squared_error(patterns, targets)
            error_history.append(err)

            if err < error_threshold:
                return error_history, epoch

        return error_history, None  

    def total_squared_error(self, patterns, targets):
        error = 0.0
        for x, t in zip(patterns, targets):
            _, y = self.forward(x)
            error += np.sum((t - y) ** 2)
        return 0.5 * error

    def train_online(self, patterns, targets, max_epochs=5000, error_threshold=0.05):
        error_history = []
        for epoch in range(1, max_epochs + 1):
            for x, t in zip(patterns, targets):
                self.train(x, t)

            err = self.total_squared_error(patterns, targets)
            error_history.append(err)

            if err < error_threshold:
                return error_history, epoch

        return error_history, None  


# Part 1(a): XOR problem, BINARY representation
def get_xor_binary_data():
    patterns = [np.array([0.0, 0.0]),
                np.array([0.0, 1.0]),
                np.array([1.0, 0.0]),
                np.array([1.0, 1.0])]
    targets = [np.array([0.0]),
               np.array([1.0]),
               np.array([1.0]),
               np.array([0.0])]
    return patterns, targets


# Part 1(b): XOR problem, BIPOLAR representation
def get_xor_bipolar_data():
    patterns = [np.array([-1.0, -1.0]),
                np.array([-1.0, 1.0]),
                np.array([1.0, -1.0]),
                np.array([1.0, 1.0])]
    targets = [np.array([-1.0]),
               np.array([1.0]),
               np.array([1.0]),
               np.array([-1.0])]
    return patterns, targets


class NeuralNetTester:
    """Runs paired online/batch trials: for each trial both methods start
    from the SAME initial weights (np.random.seed(trial))."""

    def __init__(self, num_inputs=2, num_hidden=4, num_outputs=1):
        self.architecture = (num_inputs, num_hidden, num_outputs)

    def _make_net(self, seed, learning_rate, momentum, activation):
        np.random.seed(seed)
        return NeuralNet(*self.architecture, learning_rate=learning_rate,
                         momentum=momentum, weight_range=0.5,
                         activation=activation)

    def run_trials(self, patterns, targets, num_trials=100, max_epochs=5000,
                   learning_rate=0.2, momentum=0.0, error_threshold=0.05,
                   activation='binary', batch=False):
        """Run num_trials trials of one method. Returns (histories, epochs);
        epochs[i] is None when trial i did not converge."""
        histories, epochs = [], []
        for trial in range(num_trials):
            net = self._make_net(trial, learning_rate, momentum, activation)
            train_method = net.train_batch if batch else net.train_online
            errors, converged_epoch = train_method(
                patterns, targets, max_epochs=max_epochs,
                error_threshold=error_threshold)
            histories.append(errors)
            epochs.append(converged_epoch)
        self.report(epochs, error_threshold, 'BATCH' if batch else 'ONLINE')
        return histories, epochs

    @staticmethod
    def report(epochs, error_threshold, label):
        conv = [e for e in epochs if e is not None]
        print(f"[{label}] Converged in {len(conv)} / {len(epochs)} trials")
        if conv:
            print(f"[{label}] Epochs to reach error < {error_threshold}: "
                  f"mean {np.mean(conv):.1f}, median {np.median(conv):.0f}, "
                  f"min {np.min(conv)}, max {np.max(conv)}")

    @staticmethod
    def compare(online_epochs, batch_epochs):
        pairs = [(o, b) for o, b in zip(online_epochs, batch_epochs)
                 if o is not None and b is not None]
        faster = sum(b < o for o, b in pairs)
        print(f"[PAIRED] Both converged in {len(pairs)} trials; "
              f"batch faster in {faster}, online faster in "
              f"{sum(o < b for o, b in pairs)}")

    @staticmethod
    def representative_trial(epochs, other_epochs=None):
        """Index of the trial closest to the median epoch count.
        With other_epochs (paired run), both methods must converge, be close to
        their own medians, and be ordered the same way as their medians."""
        idx = [i for i, e in enumerate(epochs) if e is not None
               and (other_epochs is None or other_epochs[i] is not None)]
        med = np.median([epochs[i] for i in idx])
        if other_epochs is None:
            return min(idx, key=lambda i: abs(epochs[i] - med))
        med2 = np.median([other_epochs[i] for i in idx])
        same_order = [i for i in idx
                      if np.sign(other_epochs[i] - epochs[i]) == np.sign(med2 - med)]
        idx = same_order or idx
        return min(idx, key=lambda i: abs(epochs[i] - med) / med
                   + abs(other_epochs[i] - med2) / med2)


def plot_error_curve(errors, title, filename):
    plt.figure(figsize=(8, 5))
    plt.plot(range(1, len(errors) + 1), errors)
    plt.axhline(y=0.05, color='r', linestyle='--', label='Error threshold = 0.05')
    plt.xlabel('Number of epochs')
    plt.ylabel('Half total squared error')
    plt.title(title)
    plt.legend()
    plt.grid(True)
    output_path = Path(__file__).resolve().parent / 'figures' / filename
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=150)
    plt.show()


def plot_online_vs_batch(online_errors, batch_errors, title, filename):
    plt.figure(figsize=(8, 5))
    plt.plot(range(1, len(online_errors) + 1), online_errors, label='Online update')
    plt.plot(range(1, len(batch_errors) + 1), batch_errors, label='Batch update')
    plt.axhline(y=0.05, color='r', linestyle='--', label='Error threshold = 0.05')
    plt.xlabel('Number of epochs')
    plt.ylabel('Half total squared error')
    plt.title(title)
    plt.legend()
    plt.grid(True)
    output_path = Path(__file__).resolve().parent / 'figures' / filename
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=150)
    plt.show()


if __name__ == "__main__":
    NUM_TRIALS = 100
    tester = NeuralNetTester(2, 4, 1)
    bin_patterns, bin_targets = get_xor_binary_data()
    bip_patterns, bip_targets = get_xor_bipolar_data()

    scenarios = [
        # (part, name, patterns, targets, activation, momentum)
        ('a', 'Binary XOR', bin_patterns, bin_targets, 'binary', 0.0),
        ('b', 'Bipolar XOR', bip_patterns, bip_targets, 'bipolar', 0.0),
        ('c', 'Bipolar XOR with Momentum (0.9)', bip_patterns, bip_targets, 'bipolar', 0.9),
    ]
    files = {'a': 'xor_binary', 'b': 'xor_bipolar', 'c': 'xor_bipolar_momentum'}

    for part, name, pats, tgts, act, mom in scenarios:
        print(f"\nPart 1({part}) / 1(d)-{part}: {name}")
        on_hist, on_ep = tester.run_trials(pats, tgts, num_trials=NUM_TRIALS,
                                           momentum=mom, activation=act)
        ba_hist, ba_ep = tester.run_trials(pats, tgts, num_trials=NUM_TRIALS,
                                           momentum=mom, activation=act, batch=True)
        tester.compare(on_ep, ba_ep)

        # Part 1(a)-(c): online curve of the trial closest to the online median
        k = tester.representative_trial(on_ep)
        print(f"Representative online trial (seed {k}): {on_ep[k]} epochs")
        plot_error_curve(on_hist[k],
                         f'Part 1({part}): {name} - Half Total Squared Error vs Epochs',
                         f'{files[part]}_error.png')

        # Part 1(d): paired trial, same initial weights, typical for both methods
        k = tester.representative_trial(on_ep, ba_ep)
        print(f"Representative paired trial (seed {k}): online {on_ep[k]}, batch {ba_ep[k]} epochs")
        plot_online_vs_batch(on_hist[k], ba_hist[k],
                             f'Part 1(d)-{part}: {name} - Online vs Batch '
                             f'(momentum = {mom})',
                             f'{files[part]}_online_vs_batch.png')