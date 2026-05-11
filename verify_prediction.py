import os
import pickle
import pandas as pd
import numpy as np

os.chdir(r'c:\Users\91930\Downloads\real-estate-app-master\real-estate-app-master')
print('cwd', os.getcwd())
print('files exist', os.path.exists('pipeline.pkl'), os.path.exists('df.pkl'))
with open('pipeline.pkl', 'rb') as f:
    pipeline = pickle.load(f)

one_df = pd.DataFrame([
    ['flat', 'sector 36', 3.0, 2.0, 2, 'New Property', 850.0, 0.0, 0.0, 'Low', 'Low', 'Low Floor']
], columns=['property_type','sector','bedRoom','bathroom','balcony','agePossession','built_up_area','servant room','store room','furnishing_type','luxury_category','floor_category'])
one_df = one_df.astype(object)

print('one_df dtypes:', one_df.dtypes.to_dict())
pred = np.expm1(pipeline.predict(one_df))
print('prediction', pred)
