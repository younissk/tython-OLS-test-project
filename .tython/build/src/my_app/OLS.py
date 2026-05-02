from tython_std.matrix import Matrix
from dataclasses import dataclass

@dataclass(frozen=True)
class Model:
    fit: '(X:Matrix,y:Matrix)->Matrix'
    predict: '(x:Matrix)->Matrix'

class OLS:

    def __init__(self) -> None:
        pass

    def fit(self, X: Matrix, y: Matrix) -> Matrix:
        self.beta = (X.transpose() @ X).inverse() @ X.transpose() @ y
        return self.beta

    def predict(self, x: Matrix) -> Matrix:
        return x @ self.beta
