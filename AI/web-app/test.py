import streamlit as st
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import LabelEncoder
import pandas as pd

# Load the dataset
url = "https://raw.githubusercontent.com/jbrownlee/Datasets/master/iris.csv"
dataset = pd.read_csv(url)

# Use LabelEncoder to convert categorical variables into numerical values
le = LabelEncoder()
dataset['Wind'] = le.fit_transform(dataset['Wind'])
dataset['Humidity'] = le.fit_transform(dataset['Humidity'])
dataset['Rain'] = le.fit_transform(dataset['Rain'])

# Split the data into features (x) and target variables (y)
X = dataset.iloc[:, 1:-1]  # Features
y = dataset.iloc[:, -1]    # Target variable

# Split the data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)

# Training the decision tree classifiers for each weather parameter
classifier_temp = DecisionTreeClassifier(criterion='entropy', random_state=0)
classifier_temp.fit(X_train, y_train)

classifier_wind = DecisionTreeClassifier(criterion='entropy', random_state=0)
classifier_wind.fit(X_train, y_train)

classifier_humidity = DecisionTreeClassifier(criterion='entropy', random_state=0)
classifier_humidity.fit(X_train, y_train)

classifier_rain = DecisionTreeClassifier(criterion='entropy', random_state=0)
classifier_rain.fit(X_train, y_train)

# Making predictions
temp_pred = classifier_temp.predict(X_test)
wind_pred = classifier_wind.predict(X_test)
humidity_pred = classifier_humidity.predict(X_test)
rain_pred = classifier_rain.predict(X_test)

# Accuracy calculation
accuracy_temp = accuracy_score(temp_pred, y_test)
accuracy_wind = accuracy_score(wind_pred, y_test)
accuracy_humidity = accuracy_score(humidity_pred, y_test)
accuracy_rain = accuracy_score(rain_pred, y_test)

# Displaying the accuracies
st.write("Temperature prediction Accuracy: {}%".format(accuracy_temp * 100))
st.write("Wind prediction Accuracy: {}%".format(accuracy_wind * 100))
st.write("Humidity prediction Accuracy: {}%".format(accuracy_humidity * 100))
st.write("Rain prediction Accuracy: {}%".format(accuracy_rain * 100))
