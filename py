import numpy as np
import matplotlib.pyplot as plt

S = 1361.0          # Solarkonstante, W/m²
SIGMA = 5.67e-8     # Stefan-Boltzmann-Konstante, W/(m² K⁴)

def t_effektiv(albedo):
    """Gleichgewichtstemperatur ohne Atmosphäre."""
    return (S * (1 - albedo) / (4 * SIGMA)) ** 0.25

def t_oberflaeche(albedo, eps):
    """Oberflächentemperatur mit einer Atmosphärenschicht (Emissivität eps)."""
    return t_effektiv(albedo) * (2 / (2 - eps)) ** 0.25

if __name__ == "__main__":
    print(f"T_e (alpha=0.3):        {t_effektiv(0.3):.1f} K")
    print(f"T_s (alpha=0.3, eps=0.78): {t_oberflaeche(0.3, 0.78):.1f} K")

    alpha = np.linspace(0.0, 0.7, 100)
    for eps in (0.0, 0.5, 0.78):
        plt.plot(alpha, t_oberflaeche(alpha, eps), label=f"ε = {eps}")
    plt.xlabel("Albedo α")
    plt.ylabel("Oberflächentemperatur [K]")
    plt.legend()
    plt.title("Einfaches Strahlungsbilanzmodell")
    plt.savefig("temperatur_vs_albedo.png", dpi=150)
