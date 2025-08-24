import joblib
import pandas as pd 
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from pandas.plotting import scatter_matrix
from sklearn.impute import SimpleImputer

from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.preprocessing import OrdinalEncoder, OneHotEncoder

from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer

from sklearn.base import clone, BaseEstimator, TransformerMixin

from sklearn.metrics.pairwise import rbf_kernel
from sklearn.compose import ColumnTransformer

from sklearn.cluster import KMeans

import preprocessing 


final_model_reloaded = joblib.load(r"C:\ML_PROJECTS\HOUSE_PRICE_PREDICTION\exp\models\HouseXprice.pkl")



# print("Provide the details following:\n\n")

# # longitude = float(input("longitude: "))
# # latitude = float(input("latitude: "))
# # housing_median_age = float(input("housing_median_age: "))
# # total_rooms = float(input("total_rooms: "))
# # total_bedrooms = float(input("total_bedrooms: "))
# # population = float(input("population: "))
# # households = float(input("households: "))
# # median_income = float(input("median_income: "))
# # ocean_proximity = input("ocean_proximity: ")   # categorical, keep as string

# # Data preparation
# import numpy as np
# import pandas as pd

# data = np.array([longitude, latitude, housing_median_age, total_rooms,
#          total_bedrooms, population, households, median_income,
#          ocean_proximity]).reshape(1,-1)

# clms = [
#     'longitude', 'latitude', 'housing_median_age', 'total_rooms',
#     'total_bedrooms', 'population', 'households', 'median_income',
#     'ocean_proximity'
# ]

# df = pd.DataFrame(data, columns=clms)

# # Prediction
# result = final_model_reloaded.predict(df)

# print(f"\nThe predicted House Price will be Around: {result[0]:,.2f}")

