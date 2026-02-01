from sklearn import datasets, metrics, svm, kernel_approximation
from sklearn.model_selection import train_test_split 
import matplotlib.pyplot as plt 
import numpy as np 


digits = datasets.load_digits() 


"""_, axes = plt.subplots(nrows = 1, ncols = 4, figsize=(10,3))
for ax, image, label in zip(axes, digits.images, digits.target):
    ax.set_axis_off()
    ax.imshow(image, cmap=plt.cm.gray_r, interpolation="nearest")
    ax.set_title("Training: %i" % label)

plt.show()
"""


# building the classifier

n_samples = len(digits.images)
data = digits.images.reshape((n_samples, -1))
clf = svm.SVC(gamma=0.001)

X_train, X_test, y_train, y_test = train_test_split(data, digits.target, test_size= 0.5, shuffle=False)

clf.fit(X_train, y_train)

predicted = clf.predict(X_test)

_, axes = plt.subplots(nrows = 1, ncols = 4, figsize=(10,3))
for ax, image, prediction in zip(axes, X_test, predicted):
    ax.set_axis_off() 
    image = image.reshape(8,8)
    ax.imshow(image, cmap = plt.cm.gray_r, interpolation="nearest")
    ax.set_title(f"Prediction: {prediction}")



print(f"Classification Report {clf} :\n"
      f"{metrics.classification_report(y_test, predicted)}\n")

disp = metrics.ConfusionMatrixDisplay.from_predictions(y_test, predicted)
disp.figure_.suptitle("Confusion Matrix")
print(f"Confusion matrix :\n{disp.confusion_matrix}")
plt.show() 


"""
rng = np.random.RandomState(0)
X = rng.rand(10, 2000)
X = np.array(X, dtype='float32')
print(X.dtype)

transformer = kernel_approximation.RBFSampler()
X_new = transformer.fit_transform(X)
print(X_new.dtype)
"""

