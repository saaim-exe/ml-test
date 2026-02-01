import pandas as pd 
import numpy as np
import matplotlib  
import matplotlib.pyplot as plt 
from sklearn.linear_model import LinearRegression
from sklearn.datasets import load_breast_cancer 
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score 

breast_cancer = load_breast_cancer() 
#print(breast_cancer.DESCR)
 
#print(breast_cancer["feature_names"])
#print(len(breast_cancer["feature_names"]))

#first_feature = list(breast_cancer["feature_names"])[0]
#print(first_feature)


feature_dict = {} 

def FeatureNames_20(): 
    for i, name in enumerate(breast_cancer["feature_names"][:21]):
        print(f"{i}: {name}")
        feature_dict[i] = name
    return feature_dict


# total features -> 30
# Test 1 -> 20 features 
X,y = load_breast_cancer(return_X_y=True)
X = X[:, 0:21]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=False)
reg = LinearRegression().fit(X_train, y_train)

y_pred = reg.predict(X_test)


print(f"MSE: {mean_squared_error(y_test, y_pred):2f}")
print(f"R2: {r2_score(y_test, y_pred):.2f}")

#MLR 

fig, ax = plt.subplots(ncols = 2, figsize= (12,5), sharey=True)

#Training Set 
ax[0].scatter(y_train, reg.predict(X_train), alpha = 0.5, label= "Predictions")
ax[0].plot([y.min(), y.max()], [y.min(), y.max()], "--k", label="Perfect Fit")
ax[0].set(xlabel="Actual Target", ylabel= "Predicted Target", title= "Train: Actual vs Predicted")
ax[0].legend()

#Test Set 

ax[1].scatter(y_test, y_pred, alpha=0.5, color="tab:green", label= "Predictions")
ax[1].plot([y.min(), y.max()], [y.min(), y.max()], "--k", label="Perfect Fit")
ax[1].set(xlabel="Actual Target", ylabel= "Predicted Target", title= "Test: Actual vs Predicted")
ax[1].legend()

plt.show() 
