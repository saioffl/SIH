# backend/ingest.py
import os
import xarray as xr
import numpy as np
from datetime import datetime
from tqdm import tqdm

def profile_to_text(ds, float_id=None):
    """
    Convert an xarray dataset for one Argo profile into a concise text snippet suitable for embedding.
    ds: xarray.Dataset (one profile)
    """
    # Typical ARGO variables: PRES, TEMP, PSAL, LATITUDE, LONGITUDE, JULD, etc.
    def safe(var):
        return ds[var].values if var in ds else None

    lat = float(safe("LATITUDE")) if "LATITUDE" in ds else None
    lon = float(safe("LONGITUDE")) if "LONGITUDE" in ds else None
    juld = safe("JULD")  # Could be numpy datetime or float days - keep raw
    try:
        time = str(np.datetime_as_string(np.array(juld))) if juld is not None else "unknown"
    except Exception:
        time = str(juld)

    pres = safe("PRES")
    temp = safe("TEMP") if "TEMP" in ds else None
    psal = safe("PSAL") if "PSAL" in ds else None

    # Basic stats
    def stats(arr):
        if arr is None:
            return None
        a = np.array(arr, dtype=float)
        a = a[~np.isnan(a)]
        if a.size == 0:
            return None
        return {"min": float(np.nanmin(a)), "max": float(np.nanmax(a)), "mean": float(np.nanmean(a))}

    temp_stats = stats(temp)
    psal_stats = stats(psal)

    snippet = {
        "float_id": float_id or ds.attrs.get("PLATFORM_NUMBER", "unknown"),
        "latitude": lat,
        "longitude": lon,
        "time": time,
        "temp_stats": temp_stats,
        "psal_stats": psal_stats,
        "num_levels": int(pres.size) if pres is not None else 0,
    }

    # Human readable text
    text = f"ARGO float {snippet['float_id']} profile at lat {lat}, lon {lon} on {time}. "
    if temp_stats:
        text += f"Temperature (°C) mean {temp_stats['mean']:.2f}, min {temp_stats['min']:.2f}, max {temp_stats['max']:.2f}. "
    if psal_stats:
        text += f"Salinity (PSU) mean {psal_stats['mean']:.2f}, min {psal_stats['min']:.2f}, max {psal_stats['max']:.2f}. "
    text += f"Levels: {snippet['num_levels']}."
    return text, snippet

def ingest_directory(nc_dir):
    """
    Parse all netCDF files in nc_dir and return list of docs: {"text":..., "meta":...}
    Also supports .txt files for testing.
    """
    docs = []
    for fname in os.listdir(nc_dir):
        path = os.path.join(nc_dir, fname)
        if fname.endswith(".nc"):
            try:
                ds = xr.open_dataset(path)
                text, meta = profile_to_text(ds, float_id=ds.attrs.get("PLATFORM_NUMBER", fname))
                docs.append({"text": text, "meta": meta, "source_file": fname})
                ds.close()
            except Exception as e:
                print("Failed to parse", path, e)
        elif fname.endswith(".txt"):
            # Fallback: treat .txt as simple doc for testing
            with open(path) as f:
                text = f.read()
            meta = {
                "float_id": "test",
                "latitude": 0.0,
                "longitude": 0.0,
                "time": "test",
                "temp_stats": None,
                "psal_stats": None,
                "num_levels": 0
            }
            docs.append({"text": text, "meta": meta, "source_file": fname})
    return docs
