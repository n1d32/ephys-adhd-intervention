import os
import arviz as az
import numpy as np
import datetime



def load_traces(filepath):
    """
    Load posterior traces from disk.
    
    Args:
        filepath: Path to the saved trace file (.nc)
    
    Returns:
        ArviZ InferenceData object
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Trace file not found: {filepath}")
    
    idata = az.from_netcdf(filepath)
    print(f"Loaded traces from: {filepath}")

    return idata


def save_traces(trace, filename=None, directory='results/behavior/traces/'):
    """Save trace to disk."""
    os.makedirs(directory, exist_ok=True)

    if filename is None:
        timestamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
        filename = f'trace_{timestamp}.nc'

    if not filename.endswith('.nc'):
        filename += '.nc'

    filepath = os.path.join(directory, filename)
    trace.to_netcdf(filepath)
    print(f"Trace saved to: {filepath}")

    return filepath


def check_divergences(trace):
    """Check for divergences in the trace."""
    n_divergences = trace.sample_stats.diverging.sum().item()
    n_total = trace.sample_stats.diverging.size

    print(f"\nDivergence diagnostics:")
    print(f"  Number of divergences: {n_divergences}")
    print(f"  Percentage: {n_divergences/n_total*100:.2f}%")

    if n_divergences > 0:
        print("  WARNING: Divergences detected!")
        print("  Consider increasing target_accept or adjusting priors.")
    else:
        print("  No divergences detected.")

    return n_divergences


if __name__ == "__main__":
    load_posterior_traces('results/traces/original_model_trace.nc')