import numpy as np

def sharpe_ratio(returns, risk_free_rate=0.0, periods=252):
    """
    Sharpe ratio for a series of periodic returns.
    - returns: array-like of periodic returns (e.g. daily returns as decimals)
    - risk_free_rate: annual risk-free rate (decimal). Defaults to 0.
    - periods: number of periods per year (252 for daily)
    Returns annualized Sharpe (float). Returns 0.0 for insufficient data.
    """
    r = np.asarray(returns, dtype=float)
    r = r[~np.isnan(r)]
    if r.size < 2:
        return 0.0

    # convert annual risk-free to periodic
    rf_periodic = (1.0 + risk_free_rate) ** (1.0 / periods) - 1.0
    excess = r - rf_periodic

    # use sample std (ddof=1) for more robust estimate when small sample
    std_excess = np.nanstd(excess, ddof=1)
    if std_excess == 0 or np.isnan(std_excess):
        return 0.0

    return float(np.nanmean(excess) / std_excess * np.sqrt(periods))



