from tython_std.matrix import Matrix
import my_app.OLS as OLS
import matplotlib.pyplot as plt
X = Matrix([[1], [4], [7]])
Y = Matrix([[3], [6], [8]])
MODEL = OLS.OLS()
MODEL.fit(X=X, y=Y)
x = Matrix([1])
print(MODEL.predict(x))
xs = X.transpose()[0]
ys = Y.transpose()[0]
yhat = (X @ MODEL.beta).transpose()[0]
plt.plot(xs, ys, 'o')
plt.plot(xs, yhat)
plt.show()
