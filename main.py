#All code
import numpy as np
import pandas as pd
import os
# import matplotlib.pyplot as plt
# import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn import metrics
from sklearn.metrics import mean_squared_error

fname = input("Enter input file: ")#"1760525696_exercise_cal_data.csv"
input_feats = input("Enter input columns: ").split(",")#"['Heart_Rate','Body_Temp','Duration','Age']"
output_feat = input("Enter output column: ")#"Calories"
input_random_state = int(input("Enter random_state: "))
input_test_size = float(input("Enter test_size: "))
model_type = input("Enter model type (linear|decision_tree|random_forest): ")

data = pd.read_csv(fname, sep=',')
X = data[input_feats]
y = data[output_feat]


X_train,X_test,y_train,y_test = train_test_split(X,y,test_size=input_test_size,random_state=input_random_state)

if model_type == "linear":
    model = LinearRegression()
elif model_type == "decision_tree":
    model =  DecisionTreeRegressor()
elif model_type == "random_forest":
    model = RandomForestRegressor()
model.fit(X_train,y_train)

pred = model.predict(X_test)

mse = mean_squared_error(y_test, pred)
rmse = np.sqrt(mse)

print("input:",",".join(input_feats))
print("target:", output_feat)
print("random_state:", input_random_state)
print(f"test_size : {input_test_size:.2f}")
print("model type :", model_type)
print(f"RMSE: {rmse:.2f}")  