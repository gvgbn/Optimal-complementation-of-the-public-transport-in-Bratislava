import numpy as np
import pandas as pd

#################################################################################################
# Heat equation

def apply_neumann_bc(U):
    U[0, :] = U[1, :]
    U[-1, :] = U[-2, :]
    U[:, 0] = U[:, 1]
    U[:, -1] = U[:, -2]
    # corners
    U[0, 0] = U[1, 1]
    U[-1, -1] = U[-2, -2]
    U[-1, 0] = U[-2, 1]
    U[0, -1] = U[1, -2]

def solve_heat_equation(arr, D=1.0, t_final=0.01, dt=None):
    arr = np.asarray(arr, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError("arr must be a 2D array")
    if arr.shape[0] < 2 or arr.shape[1] < 2:
        raise ValueError("arr must have at least 2 rows and 2 columns")
    if D <= 0:
        raise ValueError("D must be positive")
    if t_final < 0:
        raise ValueError("t_final must be positive")

    n_rows, n_cols = arr.shape
    hx = 1.0 / n_rows
    hy = 1.0 / n_cols

    dt_max = 0.5 / (D * (1.0 / hx**2 + 1.0 / hy**2))
    if dt is None:
        dt = 0.95 * dt_max
    elif dt > dt_max:
        raise ValueError(f"dt={dt} exceeds stability limit dt_max={dt_max}")

    rx = D * dt / hx**2
    ry = D * dt / hy**2

    U = np.zeros((n_rows + 2, n_cols + 2), dtype=np.float64)
    U[1:-1, 1:-1] = arr
    apply_neumann_bc(U)

    steps = int(np.ceil(t_final / dt))
    for step in range(steps):
        Uc = U[1:-1, 1:-1]
        lap = (
            rx * (U[2:, 1:-1] - 2.0 * Uc + U[:-2, 1:-1]) +
            ry * (U[1:-1, 2:] - 2.0 * Uc + U[1:-1, :-2])
        )
        U[1:-1, 1:-1] = Uc + lap
        apply_neumann_bc(U)

        if not np.isfinite(U).all():
            raise ValueError(f"Non-finite values appeared at step {step+1}")

    return U[1:-1, 1:-1]


#################################################################################################


def logistic_function(x, k=10, x0=0.2):
    return 1/(1+np.exp(-k*(x-x0)))


def weighted_center(group, k=10, x0=0.2):
    w = group['diffused_total_count']
    
    if w.sum() == 0:
        center = group.loc[(group["row"]==4) & (group["col"]==4)].iloc[0]
        lon, lat = center['lon_center'], center['lat_center']
        return pd.Series({'lon': lon, 'lat': lat})

    row_max = group.loc[group['diffused_total_count'].idxmax()]
    x_mx = row_max['lon_center']
    y_mx = row_max['lat_center']

    mu = w.mean()
    sigma2 = ((w-mu)**2).mean()
    q = logistic_function(sigma2 / mu**2, k=k, x0=x0)
    #print(q, sigma2/mu**2)

    x = group['lon_center']
    y = group['lat_center']
    x_cm = (w * x).sum() / w.sum()
    y_cm = (w * y).sum() / w.sum()

    # 'lon': x_mx * q + x_cm * (1-q), 'lat': y_mx * q + y_cm * (1-q)
    return pd.Series({'lon': x_mx * q + x_cm * (1-q), 'lat': y_mx * q + y_cm * (1-q)})