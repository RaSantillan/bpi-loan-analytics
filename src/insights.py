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

PM_COLS = {
    "case_id": "case:concept:name",
    "activity_name": "concept:name",
    "timestamp": "time:timestamp",
    "transition": "lifecycle:transition"
}

CALL_ACTIVITIES = ["W_Call incomplete files", "W_Call after offers"]

# Each start/resume = one call attempt
CALL_TRANSITIONS = ["start", "resume"]

def load_data(path: str) -> pd.DataFrame:
    df = pm.read_xes(path)
    if not isinstance(df, pd.DataFrame):
        raise TypeError(f"Expected a DataFrame from read_xes, got {type(df).__name__}")

    df = df.dropna(subset=[PM_COLS["activity_name"], "EventID", PM_COLS["case_id"], PM_COLS["timestamp"]])
    
    ts_cols = [col for col, dtype in DF_STRUCTURE.items() if str(dtype).startswith("datetime")]
    other_cols = {col: dtype for col, dtype in DF_STRUCTURE.items() if col not in ts_cols}

    df = df.astype(other_cols, errors="raise")
    for col in ts_cols:
        df[col] = pd.to_datetime(df[col], utc=True, errors="raise")

    df = df.sort_values([PM_COLS["case_id"], PM_COLS["timestamp"]])
    df = df.reset_index(drop=True)
    return df

def top_activities(df: pd.DataFrame, n:int=10) -> pd.DataFrame:
    """
    Return a DataFrame with columns activity, count and % of events(share).
    It's sorted from most to least frequent.
    """

    top_counts = df[PM_COLS["activity_name"]].value_counts().head(n)
    top_counts = top_counts.reset_index()
    top_counts.columns = ["activity", "count"]
    top_counts["share"] = (top_counts["count"] / len(df) * 100).round(2)
    
    return top_counts

def case_duration_stats(df: pd.DataFrame) -> dict:
    """
    Return statistics in days about the case durations.
    """
    times = df.groupby(PM_COLS["case_id"])[PM_COLS["timestamp"]].agg(["min", "max"])
    durations = (times["max"]-times["min"]).dt.total_seconds() / 86400
    desc = durations.describe(percentiles=[0.5, 0.9])

    result = {
    "n_cases": int(desc["count"]),
    "median_days": round(float(desc["50%"]), 2),
    "mean_days": round(float(desc["mean"]), 2),
    "p90_days": round(float(desc["90%"]), 2),
    "max_days": round(float(desc["max"]), 2)
    }
    return result

def calls_stats(df: pd.DataFrame) -> dict:
    """
    Return total cases, share of cases with at least one call, calls per case,
    counting cases with zero calls
    """
    all_cases = df[PM_COLS["case_id"]].unique()
    n_calls_in_cases = df[
        (df[PM_COLS["activity_name"]].isin(CALL_ACTIVITIES))
        &
        (df[PM_COLS["transition"]].isin(CALL_TRANSITIONS))
       ].groupby(PM_COLS["case_id"]).size().rename("n_calls")
    # Cases with 0 calls were lost, so we use reindex to add them again.
    n_calls_in_cases = n_calls_in_cases.reindex(all_cases, fill_value=0)

    n_cases = len(n_calls_in_cases)
    mask = n_calls_in_cases > 0
    pct_cases_with_call = mask.mean() * 100

    calls_desc = n_calls_in_cases.describe(percentiles=[0.5, 0.9])

    result = {
    "n_cases": n_cases,
    "pct_cases_with_call": round(float(pct_cases_with_call), 2),
    "median_calls": round(float(calls_desc["50%"]), 2),
    "mean_calls": round(float(calls_desc["mean"]), 2),
    "p90_calls": round(float(calls_desc["90%"]), 2),
    "max_calls": int(calls_desc["max"])
    }
    return result

if __name__ == "__main__":
    df = load_data("data/BPI Challenge 2017.xes.gz")
    print(top_activities(df, 5))
    print(case_duration_stats(df))
    print(calls_stats(df))
