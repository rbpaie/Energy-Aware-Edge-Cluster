import pickle
from sklearn.linear_model import LinearRegression

class EnergyModel:
    def __init__(self):
        self.model = LinearRegression()

    def train(self, X, y):
        self.model.fit(X, y)
        with open("energy_model.pkl", "wb") as f:
            pickle.dump(self.model, f)

    def load(self):
        with open("energy_model.pkl", "rb") as f:
            self.model = pickle.load(f)

    def predict(self, X):
        return self.model.predict(X)
