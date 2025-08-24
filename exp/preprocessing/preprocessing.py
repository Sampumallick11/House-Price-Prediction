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


# housing = pd.read_csv("files/housing.csv")
# housing_cat = housing[["ocean_proximity"]]
# housing_num = housing.select_dtypes(np.number)

# np.log(housing["total_bedrooms"])

# age_simil_35 = FunctionTransformer(
#     func=rbf_kernel,
#     kw_args={"Y": [[35]], "gamma": 0.1}
# )
# age_simil_35.fit_transform(housing_num[["housing_median_age"]])
# def add_age_simil_35(X):
#     return age_simil_35.transform(X[["housing_median_age"]])

#     age_simil_35. kw_args

#     age_simil_35.kw_args["gamma"] = 5 

#     def clm_name(x,y):
#     return "Distasnce"
#     sf_cords = [33.3349, -122.41]  # Make sure it's in list format for rbf_kernel
# sf_transformer = FunctionTransformer(
#     rbf_kernel,
#     kw_args=dict(Y=[sf_cords], gamma=0.01) , feature_names_out = clm_name)
# arr = sf_transformer.fit_transform(housing[["longitude" , "latitude" ]])


# from sklearn.preprocessing import FunctionTransformer
# from sklearn.metrics.pairwise import rbf_kernel
# import numpy as np

# # 1. Apply RBF kernel to "housing_median_age"
# age_simil_35 = FunctionTransformer(
#     func=rbf_kernel,
#     kw_args={"Y": [[35]], "gamma": 0.1},
#     feature_names_out="one-to-one"  # this makes get_feature_names_out work
# )

# age_simil_35.fit_transform(housing_num[["housing_median_age"]])

# print(age_simil_35.get_feature_names_out(["housing_median_age"]))  # ✅

# # 2. Define a correct feature name generator for SF transformer
# def clm_name(transformer, input_features):
#     return ["similarity_to_sf"]

# sf_cords = [33.3349, -122.41]
# sf_transformer = FunctionTransformer(
#     func=rbf_kernel,
#     kw_args={"Y": [sf_cords], "gamma": 0.01},
#     feature_names_out=clm_name  # must accept (transformer, input_features)
# )

# sf_transformer.fit_transform(housing[["longitude", "latitude"]])

# print(sf_transformer.get_feature_names_out(["longitude", "latitude"]))  # ✅


# from sklearn.base import BaseEstimator, TransformerMixin
# from sklearn.utils.validation import check_array, check_is_fitted

# class StandardScalerClone(BaseEstimator, TransformerMixin):
#     def __init__(self, with_mean=True):
#         self.with_mean = with_mean

#     def fit(self, X, y=None):
#         X = check_array(X)
#         self.mean_ = X.mean(axis=0)
#         self.scale_ = X.std(axis=0)
#         self.n_features_in_ = X.shape[1]
#         return self

#     def transform(self, X):
#         check_is_fitted(self)
#         X = check_array(X)
#         assert self.n_features_in_ == X.shape[1]

#         if self.with_mean:
#             return (X - self.mean_) / self.scale_
#         else:
#             return X / self.scale_
# import numpy as np

# X= np.arange(9).reshape(3, 3)

# our_scaler = StandardScalerClone()
# our_scaler.fit(x)
# x_scaled = our_scaler.transform(x)

# print("Original:\n", x)
# print("Scaled:\n", x_scaled)

# our_scaler.scale_
# our_scaler.n_features_in_

#  our_scaler.transform(X)

#  import numpy as np
# import pandas as pd

# arr2d = np.arange(9).reshape(3, 3)  # reshape to 3 rows and 3 columns
# df = pd.DataFrame(arr2d, columns=["A", "B", "C"])

# slr = StandardScalerClone(with_mean=False)
# slr.fit(df)
# slr.fit_transform(df)
# from sklearn.base import BaseEstimator, TransformerMixin
# from sklearn.cluster import KMeans
# from sklearn.metrics.pairwise import rbf_kernel

# class ClusterSimilarity(BaseEstimator, TransformerMixin):
#     def __init__(self, n_clusters=10, gamma=0.1, random_state=None):
#         self.n_clusters = n_clusters
#         self.gamma = gamma
#         self.random_state = random_state

#     def fit(self, X, y=None, sample_weight=None):
#         self.kmean_ = KMeans(n_clusters=self.n_clusters, random_state=self.random_state)
#         self.kmean_.fit(X, sample_weight=sample_weight)
#         return self

#     def transform(self, X):
#         return rbf_kernel(X, self.kmean_.cluster_centers_, gamma=self.gamma)

#     def get_feature_names_out(self, names=None):
#         return [f"cluster {i} similarity" for i in range(self.n_clusters)]
# loc = housing_num[["latitude", "longitude"]]
# cluster_similarity = ClusterSimilarity()


# # Get feature names
# clm = cluster_similarity.get_feature_names_out()

# # Create a DataFrame with transformed features
# dft= pd.DataFrame(similarities, columns=clm)
# print(similarities_df.head())

# clu_simil = ClusterSimilarity(n_clusters = 5 , gamma = 0.01 , random_state = 42)

# clu_simil.kmean_.cluster_centers_

# km = KMeans(n_clusters=2, random_state=20, tol=0.001)
# km.fit(loc)


# from sklearn.pipeline import Pipeline
# from sklearn.impute import SimpleImputer
# from sklearn.preprocessing import StandardScaler

# # Step 1: Create the pipeline for numerical attributes
# num_pipeline = Pipeline([
#     ("impute", SimpleImputer(strategy="median")),
#     ("standardscaler", StandardScaler())
# ])

# # Step 2: Fit the pipeline to the numerical data
# num_pipeline.fit(housing_num)

# print(num_pipeline.feature_names_in_)
# # Step 1: Create pipeline for numerical features
# num_pip = make_pipeline(
#     SimpleImputer(strategy="median"),
#     SimpleImputer(strategy="mean"),
#     StandardScaler(with_mean=False)
# )

# # Step 2: Fit the pipeline on your numerical data (replace with your actual DataFrame)
# num_pip.fit(housing_num)

# # Step 3: Transform the data (corrected version)
# num_pip.transform(housing_num)


# num_pip["simpleimputer-1"]


# from sklearn.pipeline import Pipeline
# from sklearn.impute import SimpleImputer
# from sklearn.preprocessing import StandardScaler, OneHotEncoder
# from sklearn.compose import ColumnTransformer

# # Numerical Pipeline
# num_pipeline = Pipeline([
#     ("imputer", SimpleImputer(strategy="median")),
#     ("standardscaler", StandardScaler())
# ])

# # Categorical Pipeline
# cat_pipeline = Pipeline([
#     ("imputer", SimpleImputer(strategy="most_frequent")),
#     ("onehot", OneHotEncoder(sparse=False, handle_unknown="ignore"))
# ])

# # Getting column names (ensure `housing_cat` and `housing_num` are defined)
# cat_attr = housing_cat.columns
# num_attr = housing_num.columns

# # ColumnTransformer: Combine numerical and categorical pipelines
# preprocessing = ColumnTransformer([
#     ("num", num_pipeline, num_attr),
#     ("cat", cat_pipeline, cat_attr)
# ])

# # Fit and transform the data
# arr = preprocessing.fit_transform(housing)

# # Get feature names (column names after transformation)
# clms = preprocessing.get_feature_names_out()

# # Convert result into DataFrame for inspection
# df = pd.DataFrame(arr, columns=clms)

# # Display the transformed DataFrame
# df

# from sklearn.compose import ColumnTransformer



# preprocessing = ColumnTransformer([
#     ("num", num_pipeline, num_attr[0:2]),              # Apply pipeline to first 2 numeric columns
#     ("cat", cat_pipeline, cat_attr),                   # Apply to categorical attributes
#     ("pass", "passthrough", [num_attr[4]]),            # Just pass through one column
#     ("drops", "drop", [num_attr[-1]])                  # Drop last column
# ], remainder='drop')  # or remainder='passthrough' if you want to keep untouched columns


# # ✅ Define full_preprocessing pipeline
# full_preprocessing = ColumnTransformer([
#     ("num", num_pipeline, num_attr),
#     ("cat", cat_pipeline, cat_attr)
# ])
# # Fit and transform the entire dataset
# arr = preprocessing.fit_transform(housing)

# # Show the output array
# arr
# # Step 1: Fit the ColumnTransformer
# full_preprocessing.fit(housing)

# # Step 2: Now get feature names
# full_preprocessing.get_feature_names_out()

# # ✅ Count how many rows have housing_median_age == 52.0
# (housing['housing_median_age'] == 52.0).value_counts()

# # ✅ Scatter plot to visualize housing_median_age distribution
# import matplotlib.pyplot as plt

# plt.scatter(housing.index, housing['housing_median_age'])
# plt.xlabel("Index")
# plt.ylabel("Housing Median Age")
# plt.title("Scatter Plot of Housing Median Age")
# plt.grid(True)
# plt.show()

# import matplotlib.pyplot as plt

# # Scatter plot with color and transparency based on housing_median_age
# plt.scatter(
#     housing["housing_median_age"],
#     list(range(len(housing))),
#     c = housing["housing_median_age"] * 0.0001,
#     alpha = housing["housing_median_age"] * 0.001
# )

# plt.xlabel("Housing Median Age")
# plt.ylabel("Index")
# plt.title("Scatter Plot of Housing Median Age with Color and Transparency")
# plt.grid(True)
# plt.show()

# from pandas.plotting import scatter_matrix
# import matplotlib.pyplot as plt

# # Selecting the relevant features
# features = ["median_house_value", "median_income"]

# # Plotting the scatter matrix
# scatter_matrix(housing[features], figsize=(12, 9), alpha=0.3)

# plt.suptitle("Scatter Matrix: Median House Value vs Median Income", fontsize=16)
# plt.show()

# import matplotlib.pyplot as plt

# # Scatter plot: Median Income vs Median House Value
# plt.scatter(housing.median_income, housing.median_house_value)
# plt.xlabel("Median Income")
# plt.ylabel("Median House Value")
# plt.title("Scatter Plot: Income vs House Value")
# plt.grid(True)
# plt.show()


# # removing upper capping records
# i = housing.housing_median_age != 52
# df_new = housing[i]


# num pipeline
num_pipeline = Pipeline([
    ("impute", SimpleImputer(strategy="median")),
    ("scale", StandardScaler(with_mean=True))
])

# cat pipeline
cat_pipeline = Pipeline([
    ("impute", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(sparse=False))
])

# ratio transformation
def ratio(X):
    return X[:, [0]] / X[:, [1]]

def column_name(function_transformer, get_features_in):
    return ["ratio"]

ratio_pipeline = Pipeline([
    ("simpleimputer", SimpleImputer(strategy="median")),
    ("ratio", FunctionTransformer(func=ratio, feature_names_out=column_name)),
    ("standardscaler", StandardScaler(with_mean=True))
])


 # cluster similarity
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.cluster import KMeans
from sklearn.metrics.pairwise import rbf_kernel

class Similarity4Cluster(BaseEstimator, TransformerMixin):
    def __init__(self, n_clusters=10, gamma=0.1, random_state=None):
        self.n_clusters = n_clusters
        self.gamma = gamma
        self.random_state = random_state

    def fit(self, X, sample_weight=None, y=None):
        self.kmeans_ = KMeans(n_clusters=self.n_clusters, random_state=self.random_state)
        self.kmeans_.fit(X, sample_weight=sample_weight)
        return self

    def transform(self, X):
        return rbf_kernel(X, self.kmeans_.cluster_centers_, gamma=self.gamma)

    def get_feature_names_out(self, input_features=None):
        return [f"similarity with {i+1} cluster" for i in range(self.n_clusters)]

# log transformation
log_pipeline = Pipeline([
    ("simpleimputer", SimpleImputer(strategy="median")),
    ("log", FunctionTransformer(np.log, feature_names_out="one-to-one")),
    ("standardscale", StandardScaler(with_mean=True))
])

# multimodes distribution similarity
def similarity_cls(function_transformer, get_features_in):
    return ["similarity with housing age: 35"]

simil1 = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("similarity", FunctionTransformer(func=rbf_kernel, kw_args={"Y": [[35]], "gamma": 0.1}, feature_names_out=similarity_cls)),
    ("standardscale", StandardScaler())
])

preprocessing = ColumnTransformer([
    ("bedrooms", ratio_pipeline, ["total_bedrooms", "total_rooms"]),
    ("rooms_per_house", ratio_pipeline, ["total_rooms", "households"]),
    ("people_per_house", ratio_pipeline, ["population", "households"]),
    ("log", log_pipeline, ["total_bedrooms", "total_rooms", "population", "households", "median_income"]),
    ("geo", Similarity4Cluster(), ["latitude", "longitude"]),
    ("cat", cat_pipeline, ["ocean_proximity"]),
    ("simil", simil1, ["housing_median_age"])
], remainder=num_pipeline)


arr = preprocessing.fit_transform(housing)

clms= preprocessing.get_feature_names_out ()
def
 preprocessing()
 return preprocessings
 