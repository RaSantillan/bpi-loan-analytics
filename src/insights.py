import pandas as pd
import pm4py as pm

DF_STRUCTURE = {
    "Action": "string",
    "org:resource": "string",
    "concept:name": "string",
    "EventOrigin": "string",
    "EventID": "string",
    "lifecycle:transition": "string",
    "time:timestamp": "datetime64[us]",
    "case:LoanGoal": "string",
    "case:ApplicationType": "string",
    "case:concept:name": "string",
    "case:RequestedAmount": "float64",
    "FirstWithdrawalAmount": "float64",
    "NumberOfTerms": "float64",
    "Accepted": "boolean",
    "MonthlyCost": "float64",
    "Selected": "boolean",
    "CreditScore": "float64",
    "OfferedAmount": "float64",
    "OfferID": "string"
}

def load_data(path: str) -> pd.DataFrame:
    df = pm.read_xes(path)
    if not isinstance(df, pd.DataFrame):
        raise TypeError(f"Expected a DataFrame from read_xes, got {type(df).__name__}")

    df = df.dropna(subset=["concept:name", "EventID", "case:concept:name", "time:timestamp"])
    
    ts_cols = [col for col, dtype in DF_STRUCTURE.items() if str(dtype).startswith("datetime")]
    other_cols = {col: dtype for col, dtype in DF_STRUCTURE.items() if col not in ts_cols}

    df = df.astype(other_cols, errors="raise")
    for col in ts_cols:
        df[col] = pd.to_datetime(df[col], utc=True, errors="raise")

    df = df.sort_values(["case:concept:name", "time:timestamp"])
    df = df.reset_index(drop=True)
    return df

