import numpy as np 
from sklearn import datasets
from sklearn.neighbors import KNeighborsClassifier

iris_X, iris_Y = datasets.load_iris(return_X_y=True)
np.unique(iris_Y)

# k-nearest neighbors classifier 

np.random.seed(0)
indices = np.random.permutation(len(iris_X))
iris_X_train = iris_X[indices[:-10]]
iris_y_train = iris_Y[indices[:-10]]
iris_X_test = iris_X[indices[-10:]]    
iris_y_test = iris_Y[indices[-10:]]

knn = KNeighborsClassifier() 
knn.fit(iris_X_train, iris_y_train)
print(knn.predict(iris_X_test))



