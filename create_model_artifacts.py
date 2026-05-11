import pandas as pd
import numpy as np
import pickle
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OrdinalEncoder
from sklearn.linear_model import LinearRegression

csv_path = 'gurgaon_properties_post_feature_selection_v2.csv'
df = pd.read_csv(csv_path)

X = df[['property_type','sector','bedRoom','bathroom','balcony','agePossession','built_up_area','servant room','store room','furnishing_type','luxury_category','floor_category']].copy()
y = np.log1p(df['price'])

num_cols = ['bedRoom','bathroom','built_up_area','servant room','store room']
cat_cols = ['property_type','sector','balcony','agePossession','furnishing_type','luxury_category','floor_category']
preprocessor = ColumnTransformer([
    ('num', StandardScaler(), num_cols),
    ('cat', OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1), cat_cols)
], remainder='passthrough')

pipeline = Pipeline([('preprocessor', preprocessor), ('regressor', LinearRegression())])
pipeline.fit(X, y)

with open('pipeline.pkl', 'wb') as f:
    pickle.dump(pipeline, f)
with open('df.pkl', 'wb') as f:
    pickle.dump(X, f)

print('Saved pipeline.pkl and df.pkl')
print('Example prediction:', np.expm1(pipeline.predict(X.iloc[[0]])))
