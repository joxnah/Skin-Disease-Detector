import numpy as np
import pandas as pd
from sklearn.preprocessing import OneHotEncoder


class TabularPipeline:
    def __init__(self):
        self.median_age = 45.0
        self.encoder = OneHotEncoder(handle_unknown='ignore', sparse_output=False)
        self.feature_names = []

    def fit(self, df):
        self.median_age = df['age'].median()
        if pd.isna(self.median_age):
            self.median_age = 45.0
        cat_df = df[['sex', 'localization']].fillna('unknown')
        self.encoder.fit(cat_df)
        encoded_cols = self.encoder.get_feature_names_out(['sex', 'localization'])
        self.feature_names = ['age'] + list(encoded_cols)

    def transform(self, df):
        age = df['age'].fillna(self.median_age).values.reshape(-1, 1)
        cat_df = df[['sex', 'localization']].fillna('unknown')
        encoded = self.encoder.transform(cat_df)
        return np.hstack((age, encoded))
