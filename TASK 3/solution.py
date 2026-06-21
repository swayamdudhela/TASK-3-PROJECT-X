import numpy as np

def generate_data():
    X = []
    y = []

    for num in range(64):
        bits = format(num, '06b')
        x = np.array([int(bit) for bit in bits], dtype=float)

      
        label = 1 if np.array_equal(x, x[::-1]) else 0

        X.append(x)
        y.append([label])

    return np.array(X), np.array(y)

class Network:
    def __init__(self):

        
        self.W1 = np.random.uniform(-0.3, 0.3, (6, 2))
        self.b1 = np.random.uniform(-0.3, 0.3, (1, 2))

       
        self.W2 = np.random.uniform(-0.3, 0.3, (2, 1))
        self.b2 = np.random.uniform(-0.3, 0.3, (1, 1))

        
        self.vW1 = np.zeros((6, 2))
        self.vb1 = np.zeros((1, 2))

        self.vW2 = np.zeros((2, 1))
        self.vb2 = np.zeros((1, 1))

        self.lr = 0.1
        self.alpha = 0.9

    def sigmoid(self, x):
        return 1.0 / (1.0 + np.exp(-x))

    def sigmoid_derivative(self, y):
        return y * (1 - y)

    def forward(self, x):

        x = x.reshape(1, 6)

        self.x = x

        self.z1 = x @ self.W1 + self.b1
        self.a1 = self.sigmoid(self.z1)

        self.z2 = self.a1 @ self.W2 + self.b2
        self.a2 = self.sigmoid(self.z2)

        return self.a2

    def backward(self, target):

        target = target.reshape(1, 1)

        # Eq.4
        dE_dy = self.a2 - target

        # Eq.5
        output_delta = dE_dy * self.sigmoid_derivative(self.a2)

        # Eq.6
        grad_W2 = self.a1.T @ output_delta
        grad_b2 = output_delta

        # Eq.7
        hidden_error = output_delta @ self.W2.T

        hidden_delta = hidden_error * self.sigmoid_derivative(self.a1)

        grad_W1 = self.x.T @ hidden_delta
        grad_b1 = hidden_delta

        # Eq.8 and Eq.9 (momentum)
        self.vW2 = self.alpha * self.vW2 - self.lr * grad_W2
        self.vb2 = self.alpha * self.vb2 - self.lr * grad_b2

        self.vW1 = self.alpha * self.vW1 - self.lr * grad_W1
        self.vb1 = self.alpha * self.vb1 - self.lr * grad_b1

        self.W2 += self.vW2
        self.b2 += self.vb2

        self.W1 += self.vW1
        self.b1 += self.vb1



def train(net, X, y, epochs=1500):

    loss_history = []

    for epoch in range(epochs):

        total_loss = 0

        for x, target in zip(X, y):

            output = net.forward(x)

            error = 0.5 * np.sum((output - target) ** 2)
            total_loss += error

            net.backward(target)

        loss_history.append(total_loss)

        if epoch % 100 == 0:
            print(f"Epoch {epoch:4d}   Loss = {total_loss:.6f}")

    return loss_history

def evaluate(net, X, y):

    correct = 0

    print("\nPredictions:\n")

    for x, target in zip(X, y):

        output = net.forward(x)

        prediction = 1 if output[0, 0] >= 0.5 else 0

        if prediction == target[0]:
            correct += 1

        bits = ''.join(str(int(v)) for v in x)

        print(
            bits,
            "Pred =", prediction,
            "Target =", int(target[0]),
            "Output =", round(output[0, 0], 4)
        )
    per=(correct/64)*100
    print("\nAccuracy =",per)

np.random.seed(42)

X, y = generate_data()

print("Total patterns:", len(X))
print("Positive examples:", np.sum(y))

net = Network()

train(net, X, y, epochs=1500)

evaluate(net, X, y)

print("\nHidden layer weights:\n")
print(net.W1)

print("\nOutput layer weights:\n")
print(net.W2)