import graphviz as graphviz
from sklearn.datasets import load_iris
from sklearn import tree
import streamlit as st
import pandas as pd
import numpy as np
import os
import json
import matplotlib.pyplot as plt
import datetime
import altair as alt
from sklearn import preprocessing
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier,export_graphviz
from sklearn.metrics import classification_report,confusion_matrix,accuracy_score
# pprint library is used to make the output look more pretty
from pprint import pprint
import time

from datetime import date, timedelta
import csv
import openpyxl
import sys


#connection to mongodb 
from pymongo import MongoClient

from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier 
#reverse transformation 
from six import StringIO
from IPython.display import Image
from sklearn import tree
import pydotplus

def prediction(filepath,start_date, end_date):
    wb = openpyxl.Workbook()
    wb.save(filepath)
    st.write("Predict Weather Data ")
    
    
    # weatherdata = {'Day':[],'Month':[],'Year':[],'Temprature':[],'Wind':[], 'Humidity':[],'Rain':[]}
    filename = filepath
    wb = openpyxl.load_workbook(filename=filename)
    sheet = wb['Sheet']
    new_row = ['Day','Month','Year','Temp','Wind','Humidity','Rain']
    sheet.append(new_row)
    delta= timedelta(days=1)
    while start_date <= end_date:
        year= start_date.year
        month = start_date.month
        day= start_date.day
       
        temp_pred=classifier_temp.predict([[day,month,year]])
        
        wind_pred=classifier_wind.predict([[day,month,year]])
        humidity_pred=classifier_humidity.predict([[day,month,year]])
        rain_pred=classifier_rain.predict([[day,month,year]])
        
        temp = temp_pred.astype(int)
        wind = wind_pred.astype(int)
        humidity= humidity_pred.astype(int)
        rain= rain_pred.astype(int)
            
        new_row = [int(day),int(month),int(year),int(temp),int(wind), int(humidity), int(rain)]
        
        sheet.append(new_row)
        start_date+=delta
    wb.save(filename)
    
#mongoDB connection 
@st.cache(hash_funcs={MongoClient: id})
def get_client():
    return MongoClient("mongodb://127.0.0.1/admin")
#Path selector method 
def file_selector(folder_path='../'):
    filenames= os.listdir(folder_path)
    selected_filename= st.selectbox("Select a File",filenames)
    return os.path.join(folder_path,selected_filename)
#Station selector method
def station_selector():
    station= st.sidebar.selectbox("Select City", ("Adigrat","Mekelle","Shire"))
    return station
#select clissifier method
def classifier_selector():
    station= st.sidebar.selectbox("Select Classifier", ("KNN","SVM","Random Forest"))
    return station
#get dataset from mongodb database 
@st.cache
def get_dataset(City):
    if city=="Adigrat":
        # data= db.adigrat
        data=pd.read_csv("../adigrat_final.csv")
        
    elif city=="Mekelle":
        # data= db.mekelle
        data= pd.read_csv("../MEKELLE_FINAL.csv")
    else:
        # data= db.shire 
        data = pd.read_csv("../SHIRE_FINAL.csv")
    return data
def add_parameter_ui(clf_name):
    params= dict()
    if clf_name == "KNN":
        K= st.sidebar.slider("K",1,15)
        params['K']= K
    elif clf_name == "SVM":
        C=st.sidebar.slider("C",0.01,10.0)
        params["C"]=C
    else:
        max_depth=st.sidebar.slider("max_depth",2,15)
        n_estimators= st.sidebar.slider("n_estimators",1,100)
        params["max_depth"]=max_depth
        params['n_estimators']= n_estimators
    return params
def get_classifier(clf_name,params):
    if clf_name == "KNN":
        clf= KNeighborsClassifier(n_neighbors=params['K'])
    elif clf_name == "SVM":
        clf= SVC(C=params['C'])        
    else:
        clf= RandomForestClassifier(n_estimators=params['n_estimators'],
                                    max_depth=params['max_depth'],random_state=1234)
    return clf

  #train test spliting method  
def get_train_test_split(x,y):
    x_train,x_test,y_train,y_test= train_test_split(x,y,test_size=0.2,random_state=42)
    return x_train, x_test,y_train,y_test

def get_date_range():
    
    today = datetime.date.today()
    tomorrow= today + datetime.timedelta(days=1)
    start_date= st.sidebar.date_input("Start date",today)
    end_date= st.sidebar.date_input("End date",tomorrow, min_value= start_date)
    if start_date < end_date:
        st.sidebar.success("Done!")
        return start_date, end_date 
    else:
        st.sidebar.error('Error: End date must be fall after start date') 
        return start_date, end_date

# client = MongoClient(host=127.0.0.1 port=27017 )
# db = client.weather
#check server status 
# serverStat= db.command("serverStatus")
# st.write(serverStat)

st.title("Weather prediction model")
import numpy as np 
import altair as alt

# X, y = load_iris(return_X_y=True)
# clf = tree.DecisionTreeClassifier()
# clf = clf.fit(X, y)

# dot_data  = tree.export_graphviz(clf, out_file=None)

# st.graphviz_chart(dot_data)



st.write("""
#Select the city you want to see
""")
city = station_selector()

st.write("you select `%s`" %city)

client = get_client()
db = client.weather

data = get_dataset(city)
st.write("Data heads:")
st.write(data.head(5))
st.write("Null values in the dataset before preprocessing:")
st.write(data.isnull().sum())
st.write("Filling null values with mean of that particular column")
data=data.fillna(np.mean(data))
st.write("Mean of data:")
st.write(np.mean(data))
st.write("Null values in the dataset after preprocessing:")
st.write(data.isnull().sum())
st.write("\n\nShape: ",data.shape)

data["Date"]= pd.to_datetime(data.Date,infer_datetime_format=True)
data["Day"]= data.Date.dt.day
data["Month"]= data.Date.dt.month

data["Year"]= data.Date.dt.year
st.write("""
#The sample date from the end row
""")
st.write(data.tail())

from sklearn.preprocessing import LabelEncoder

dataset = data
# dataset.iloc[:,0]=date.fit_transform(dataset.iloc[:,0])
tempr=LabelEncoder()
dataset.iloc[:,1]=tempr.fit_transform(dataset.iloc[:,1])
dataset.iloc[:,2]=tempr.fit_transform(dataset.iloc[:,2])
w=LabelEncoder()
dataset.iloc[:,3]=w.fit_transform(dataset.iloc[:,3])
h=LabelEncoder()
dataset.iloc[:,4]=h.fit_transform(dataset.iloc[:,4])
r=LabelEncoder()
dataset.iloc[:,5]=r.fit_transform(dataset.iloc[:,5])
rv=LabelEncoder()
dataset.iloc[:,6]=rv.fit_transform(dataset.iloc[:,6])


st.write("""
#The sample date from the end row after encoded 
""")
st.write(data.tail())


dataset= dataset[['Day','Month','Year','Temp','Wind','Humidity','Rain']]
#deviding data into dependant and independant sets
x = dataset[['Day','Month','Year']]
temp = dataset['Temp']
wind = dataset['Wind']
humidity = dataset['Humidity']
rain = dataset['Rain']

x_train,x_test,temp_train,temp_test=get_train_test_split(x,temp)
x_train,x_test,wind_train,wind_test=get_train_test_split(x,wind)
x_train,x_test,humidity_train,humidity_test=get_train_test_split(x,humidity)
x_train,x_test,rain_train,rain_test=get_train_test_split(x,rain)

start_date, end_date= get_date_range()
st.success("Start date: %s \n\n End date: %s" %(start_date, end_date))

#selector
# clissifierName= classifier_selector()
# params = add_parameter_ui(clissifierName)
# classifier= get_classifier(clissifierName,params)

classifier= DecisionTreeClassifier()
classifier_temp=DecisionTreeClassifier(criterion='entropy',random_state=0)
classifier_temp.fit(x,temp)

classifier_wind=DecisionTreeClassifier(criterion='entropy',random_state=0)
classifier_wind.fit(x,wind)
classifier_humidity=DecisionTreeClassifier(criterion='entropy',random_state=0)
classifier_humidity.fit(x,humidity)
classifier_rain=DecisionTreeClassifier(criterion='entropy',random_state=0)
classifier_rain.fit(x,rain)


# #predicting values for x_test and compairing result with y_test
st.write("Temprature:-")
temp_pred=classifier_temp.predict(x_test)
st.write("predicted values:-")
st.write(temp_pred.astype(int))
temp_test_arr=np.array(temp_test)
st.write("original values:-")
st.write(temp_test_arr)

#predicting values for x_test and compairing result with y_test
st.write("wind:-")
wind_pred=classifier_wind.predict(x_test)
st.write("predicted values:-")
st.write(wind_pred.astype(int))
wind_test_arr=np.array(wind_test)
st.write("original values:-")
st.write(wind_test_arr)

# #predicting values for x_test and compairing result with y_test
st.write("humidity:-")
humidity_pred=classifier_humidity.predict(x_test)
st.write("predicted values:-")
st.write(humidity_pred.astype(int))
humidity_test_arr=np.array(humidity_test)
st.write("original values:-")
st.write(humidity_test_arr)

# #predicting values for x_test and compairing result with y_test
st.write("rain:-")
rain_pred=classifier_rain.predict(x_test)
st.write("predicted values:-")
st.write(rain_pred.astype(int))
rain_test_arr=np.array(rain_test)
st.write("original values:-")
st.write(rain_test_arr)

accuracy=accuracy_score(temp_pred,temp_test)
st.write("Temprature prediction Accuracy  {}%".format(accuracy*100))

accuracy=accuracy_score(wind_pred,wind_test)
st.write("Wind prediction Accuracy {}%".format(accuracy*100))

accuracy=accuracy_score(humidity_pred,humidity_test)
st.write("Humidity prediction Accuracy {}%".format(accuracy*100))

accuracy=accuracy_score(rain_pred,rain_test)
st.write("Rain prediction Accuracy {}%".format(accuracy*100))

now = date.today()
filepath = "./forecast-"+str(now)+".xlsx"
prediction(filepath, start_date, end_date)
data_xls = pd.read_excel(filepath, 'Sheet', index_col=None)
data_xls.to_csv("./forecast-"+str(now)+".csv", encoding='utf-8', index=False)
#importing dataset
data_pred=pd.read_csv("./forecast-"+str(now)+".csv")
st.write(data_pred)

dataset =data_pred

dataset.iloc[:,3]=tempr.inverse_transform(dataset.iloc[:,3])
dataset.iloc[:,4]=w.inverse_transform(dataset.iloc[:,4])
dataset.iloc[:,5]=h.inverse_transform(dataset.iloc[:,5])
dataset.iloc[:,6]=r.inverse_transform(dataset.iloc[:,6])
st.write(dataset)

datad= StringIO()
dot_data  = tree.export_graphviz(classifier_temp, out_file=None,filled=True)

st.graphviz_chart(dot_data)
dot_data  = tree.export_graphviz(classifier_humidity, out_file=None,filled=True)

st.graphviz_chart(dot_data)

