"""Simple zero-dimensional energy balance models of the Earth.

The module collects textbook radiative-balance models of increasing
complexity:

1. a planet without atmosphere (effective / emission temperature),
2. a single grey atmospheric layer with emissivity ``eps``,
3. ``n`` fully absorbing (opaque) atmospheric layers,
4. a single-layer model with a temperature-dependent albedo
   (ice-albedo feedback), including time integration and equilibrium search.

All temperatures are in kelvin, fluxes in W m^-2.
"""

import numpy as np

S0 = 1361.0            # solar constant [W m^-2]
SIGMA = 5.670374e-8    # Stefan-Boltzmann constant [W m^-2 K^-4]
SECONDS_PER_YEAR = 365.25 * 24 * 3600

# Heat capacity per unit area of a 50 m ocean mixed layer [J m^-2 K^-1]
# (density 1000 kg m^-3 * specific heat 4186 J kg^-1 K^-1 * 50 m)
HEAT_CAPACITY = 1000.0 * 4186.0 * 50.0


# ---------------------------------------------------------------------------
# 1. Planet without atmosphere
# ---------------------------------------------------------------------------
def absorbed_solar(albedo, solar_constant=S0):
    """Globally averaged absorbed solar radiation.

    The Earth intercepts sunlight on a disc (pi R^2) but emits from its whole
    surface (4 pi R^2), hence the factor 1/4.
    """
    return solar_constant * (1.0 - albedo) / 4.0


def t_effective(albedo, solar_constant=S0):
    """Radiative equilibrium temperature of a planet without atmosphere."""
    return (absorbed_solar(albedo, solar_constant) / SIGMA) ** 0.25


# ---------------------------------------------------------------------------
# 2. One grey atmospheric layer
# ---------------------------------------------------------------------------
def t_surface_one_layer(albedo, eps, solar_constant=S0):
    """Surface temperature below one grey layer with longwave emissivity eps.

    The layer absorbs a fraction eps of the surface longwave radiation and
    emits half of its own radiation upward and half downward.
    eps = 0 recovers the planet without atmosphere.
    """
    return t_effective(albedo, solar_constant) * (2.0 / (2.0 - eps)) ** 0.25


def t_atmosphere_one_layer(albedo, eps, solar_constant=S0):
    """Temperature of the grey layer in the one-layer model."""
    return t_surface_one_layer(albedo, eps, solar_constant) / 2.0 ** 0.25


# ---------------------------------------------------------------------------
# 3. n opaque atmospheric layers
# ---------------------------------------------------------------------------
def temperature_profile_n_layers(n, albedo, solar_constant=S0):
    """Temperatures of the surface and of n fully absorbing layers.

    Returns an array of length n + 1: index 0 is the surface, index n the
    top layer. The top layer always radiates at the effective temperature,
    each layer below is warmer: T_k = T_e * (n + 1 - k)^(1/4).
    """
    k = np.arange(n + 1)
    return t_effective(albedo, solar_constant) * (n + 1 - k) ** 0.25


# ---------------------------------------------------------------------------
# 4. Ice-albedo feedback
# ---------------------------------------------------------------------------
def albedo_ice(T, alpha_ice=0.62, alpha_free=0.30, t_mid=265.0, width=10.0):
    """Temperature-dependent planetary albedo.

    Smooth transition (tanh) between an ice-covered planet (alpha_ice, cold)
    and an ice-free planet (alpha_free, warm), centred on t_mid.
    """
    return alpha_ice + 0.5 * (alpha_free - alpha_ice) * (1.0 + np.tanh((T - t_mid) / width))


def net_radiation(T, eps=0.78, solar_constant=S0, albedo_func=albedo_ice):
    """Net downward flux at the top of the atmosphere (absorbed - emitted).

    Outgoing longwave radiation of the one-layer model is
    (1 - eps/2) * sigma * T_s^4.
    """
    asr = absorbed_solar(albedo_func(T), solar_constant)
    olr = (1.0 - eps / 2.0) * SIGMA * T ** 4
    return asr - olr


def integrate_temperature(T0, years=50.0, dt_days=5.0, eps=0.78,
                          solar_constant=S0, heat_capacity=HEAT_CAPACITY):
    """Integrate C dT/dt = ASR - OLR with a forward Euler scheme.

    Returns (time in years, surface temperature in K).
    """
    dt = dt_days * 24 * 3600
    n_steps = int(years * SECONDS_PER_YEAR / dt)
    T = np.empty(n_steps + 1)
    T[0] = T0
    for i in range(n_steps):
        T[i + 1] = T[i] + dt * net_radiation(T[i], eps, solar_constant) / heat_capacity
    time = np.arange(n_steps + 1) * dt / SECONDS_PER_YEAR
    return time, T


def equilibria(eps=0.78, solar_constant=S0, t_min=180.0, t_max=340.0, n=20001):
    """Find all equilibrium temperatures and their stability.

    Equilibria are zeros of the net radiation. An equilibrium is stable if
    the net radiation decreases with temperature there (a small warming
    leads to energy loss). Returns a list of (temperature, is_stable).
    """
    T = np.linspace(t_min, t_max, n)
    f = net_radiation(T, eps, solar_constant)
    result = []
    for i in np.where(np.sign(f[:-1]) != np.sign(f[1:]))[0]:
        # linear interpolation between the two grid points
        t_root = T[i] - f[i] * (T[i + 1] - T[i]) / (f[i + 1] - f[i])
        result.append((t_root, f[i + 1] < f[i]))
    return result


def solar_constant_for_equilibrium(T, eps=0.78, albedo_func=albedo_ice):
    """Solar constant needed for temperature T to be an equilibrium.

    Inverting the balance S (1 - alpha(T)) / 4 = (1 - eps/2) sigma T^4 gives
    the full equilibrium curve (stable and unstable branches) at once.
    """
    return 4.0 * (1.0 - eps / 2.0) * SIGMA * T ** 4 / (1.0 - albedo_func(T))


if __name__ == "__main__":
    print(f"T_e (alpha=0.3):            {t_effective(0.3):.1f} K")
    print(f"T_s (alpha=0.3, eps=0.78):  {t_surface_one_layer(0.3, 0.78):.1f} K")
    print("Equilibria with ice-albedo feedback (eps=0.78):")
    for t_eq, stable in equilibria():
        print(f"  {t_eq:.1f} K  ({'stable' if stable else 'unstable'})")
