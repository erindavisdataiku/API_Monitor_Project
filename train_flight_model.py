import argparse
import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def load_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df['DepartureDate'] = pd.to_datetime(df['DepartureDate'], errors='coerce')
    df['ArrivalDate'] = pd.to_datetime(df['ArrivalDate'], errors='coerce')
    return df


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df['DepHour'] = df['DepartureDate'].dt.hour
    df['DepWeekday'] = df['DepartureDate'].dt.weekday
    df['DepMonth'] = df['DepartureDate'].dt.month

    features = [
        'UniqueCarrier',
        'Origin',
        'Dest',
        'ActualElapsedTime',
        'CRSElapsedTime',
        'AirTime',
        'ArrDelay',
        'Distance',
        'TaxiIn',
        'TaxiOut',
        'DepHour',
        'DepWeekday',
        'DepMonth',
    ]
    return df[features]


def build_pipeline(categorical_features, numeric_features):
    categorical_transformer = Pipeline([
        ('imputer', SimpleImputer(strategy='constant', fill_value='missing')),
        ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False)),
    ])
    numeric_transformer = Pipeline([
        ('imputer', SimpleImputer(strategy='mean')),
        ('scaler', StandardScaler()),
    ])
    preprocessor = ColumnTransformer([
        ('cat', categorical_transformer, categorical_features),
        ('num', numeric_transformer, numeric_features),
    ])
    pipeline = Pipeline([
        ('preprocessor', preprocessor),
        ('classifier', LogisticRegression(max_iter=1000, class_weight='balanced')),
    ])
    return pipeline


def normalize_target(series: pd.Series) -> pd.Series:
    truthy = {True, 'True', 'true', 'TRUE', 1, '1', 'yes', 'Yes', 'YES', 'Y', 'y'}
    falsey = {False, 'False', 'false', 'FALSE', 0, '0', 'no', 'No', 'NO', 'N', 'n'}

    def to_binary(value):
        if pd.isna(value):
            return 0
        if value in truthy:
            return 1
        if value in falsey:
            return 0
        text = str(value).strip().lower()
        if text in {'true', '1', 'yes', 'y'}:
            return 1
        return 0

    return series.map(to_binary).astype(int)


def summarize_target(df: pd.DataFrame, target_col: str) -> None:
    normalized = normalize_target(df[target_col])
    counts = normalized.value_counts(dropna=False).rename(index={0: 'False/Negative', 1: 'True/Positive'})
    print(f"Target column '{target_col}' counts:")
    print(counts)
    print()


def main() -> None:
    parser = argparse.ArgumentParser(description='Train a flight prediction model.')
    parser.add_argument('--data', default='flight_data_copy_prepared.csv', help='Path to the flight data CSV file.')
    parser.add_argument('--target', default='Cancelled', choices=['Cancelled', 'Diverted'], help='Target column to predict.')
    parser.add_argument('--output', default='flight_model.joblib', help='Output model filename.')
    args = parser.parse_args()

    df = load_data(args.data)
    summarize_target(df, args.target)

    if args.target not in df.columns:
        raise ValueError(f"Target column '{args.target}' not found in dataset.")

    y = normalize_target(df[args.target])
    if y.nunique() < 2 or y.sum() == 0:
        print(f"Cannot train a predictive model for '{args.target}' because the dataset contains no positive examples.")
        print("If you want to build a model now, try '--target Diverted' or use a dataset with some cancelled flights.")
        return

    X = build_features(df)

    categorical_features = ['UniqueCarrier', 'Origin', 'Dest']
    numeric_features = [col for col in X.columns if col not in categorical_features]

    pipeline = build_pipeline(categorical_features, numeric_features)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scores = cross_val_score(pipeline, X, y, cv=cv, scoring='roc_auc')
    print(f"Cross-validated ROC AUC: {scores.mean():.4f} +/- {scores.std():.4f}")

    pipeline.fit(X, y)
    joblib.dump(pipeline, args.output)
    print(f"Saved trained model to {args.output}")


if __name__ == '__main__':
    main()
