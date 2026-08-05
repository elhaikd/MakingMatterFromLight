# -*- coding: utf-8 -*-
import numpy as np
from core.xray import Xray      #pylint: disable=import-error
from scipy.optimize import curve_fit
import matplotlib.pyplot as plt

# --- Ton code d'initialisation et de calcul (inchangé) ---
xray_bath = Xray(fwhm=1, n_samples_angular=1000, n_samples=50)
xray_bath.move_xrays(t=10) 
coords = xray_bath.get_xray_coords()

X = coords[:, 0]
Y = coords[:, 1]
rayons = np.sqrt(X**2 + Y**2)

# Élimination des valeurs proches de 0 pour éviter la division par zéro
rayons = rayons[rayons > 0.05]

# Construction de l'histogramme
counts, bins = np.histogram(rayons, bins=50)

# Calcul des centres des bins
bin_centers = (bins[:-1] + bins[1:]) / 2
dr = bins[1] - bins[0]

# Calcul de la densité (formule cylindrique 2D)
volumes_coquilles = 2 * np.pi * bin_centers * dr
densite_physique = counts / volumes_coquilles

# Courbe théorique en 1/r²
index_ref = 10
courbe_theorique = densite_physique[index_ref] * (bin_centers[index_ref]**2) / (bin_centers**2)

# --- MODIFICATION POUR LES GRAPHIQUES EN LOG ET L'ÉCART ---

# On crée une figure avec deux sous-graphiques (1 ligne, 2 colonnes)
plt.figure(figsize=(14, 5))

# Graphique 1 : Comparaison des densités en échelle Log-Log
plt.subplot(1, 2, 1)
# On utilise plt.loglog à la place de plt.plot pour forcer les deux axes en Log
plt.loglog(bin_centers, densite_physique, 'o-', color='royalblue', linewidth=2, label="Densité simulée")
plt.loglog(bin_centers, courbe_theorique, '--', color='crimson', linewidth=2, label="Théorie ($1/r^2$)")

plt.xlabel("Distance au centre $r$ (mm)")
plt.ylabel("Densité de photons ($N / mm^3$)")
plt.title("Évolution de la densité (Échelle Log-Log)")
plt.grid(True, which="both", linestyle=':', alpha=0.6) # 'both' affiche la grille pour les sous-divisions log
plt.legend()

# Graphique 2 : Visualisation directe de l'écart relatif
plt.subplot(1, 2, 2)
# Calcul de l'erreur relative : (Simu - Théorie) / Théorie
ecart_relatif = (densite_physique - courbe_theorique) / courbe_theorique

plt.plot(bin_centers, ecart_relatif * 100, 's-', color='forestgreen', linewidth=1.5, label="Écart relatif (%)")
plt.axhline(0, color='black', linestyle='-', alpha=0.5) # Ligne de référence à 0% d'erreur

plt.xlabel("Distance au centre $r$ (mm)")
plt.ylabel("Écart relatif (%)")
plt.title("Pourcentage d'écart par rapport à la théorie")
plt.grid(True, linestyle=':', alpha=0.6)
plt.legend()

plt.tight_layout() # Aligne proprement les titres et axes pour éviter les chevauchements
plt.savefig("verification_log_ecart.png") # Sauvegarde de la figure

# =============================================================================
# --- BLOC À RAJOUTER POUR TROUVER LA MEILLEURE LOI ---
# =============================================================================

# 1. Définition des fonctions mathématiques que l'on veut tester
def modele_1_sur_r2(r, A):
    return A / (r**2)

def modele_general_puissance(r, A, n):
    return A / (r**n)

# 2. On filtre les données pour exclure le "trou central" (proche de 0) 
# pour ne pas fausser le calcul des lois en 1/r²
masque = bin_centers > 0.5  # Ajuste ce seuil (en mm) selon la taille de ton trou
r_data = bin_centers[masque]
y_data = densite_physique[masque]

# 3. Le Curve Fitting (Calcul des moindres carrés)
# Ajustement 1 : Loi en 1/r² (on cherche le coefficient A)
popt_r2, _ = curve_fit(modele_1_sur_r2, r_data, y_data)
y_fit_r2 = modele_1_sur_r2(r_data, *popt_r2)

# Ajustement 2 : Loi de puissance libre A/r^n (on cherche A ET l'exposant n)
# p0=[1, 2] donne une estimation de départ à l'algorithme (A=1, n=2)
popt_puissance, _ = curve_fit(modele_general_puissance, r_data, y_data, p0=[1, 2])
y_fit_puissance = modele_general_puissance(r_data, *popt_puissance)

# 4. Calcul du coefficient R² pour mesurer la précision (plus proche de 1 = meilleur)
def calcul_r2(y_reel, y_predit):
    residuals = y_reel - y_predit
    ss_res = np.sum(residuals**2)
    ss_tot = np.sum((y_reel - np.mean(y_reel))**2)
    return 1 - (ss_res / ss_tot)

r2_loi_r2 = calcul_r2(y_data, y_fit_r2)
r2_loi_puissance = calcul_r2(y_data, y_fit_puissance)

# 5. Affichage des résultats dans la console
print("\n" + "="*40)
print("--- RÉSULTATS DE L'ANALYSE DE DENSITÉ ---")
print(f"Modèle théorique 1/r²  : R² = {r2_loi_r2:.5f}")
print(f"Modèle libre A/r^n     : R² = {r2_loi_puissance:.5f}")
print(f"--> L'exposant 'n' réel trouvé est : {popt_puissance[1]:.3f}")
print("="*40 + "\n")

# 6. Tracé du graphique comparatif
plt.figure(figsize=(9, 5))
plt.scatter(r_data, y_data, color='black', alpha=0.5, s=25, label="Données simulation")
plt.plot(r_data, y_fit_r2, '-', color='crimson', linewidth=2, 
         label=f"Ajustement $1/r^2$ ($R^2$={r2_loi_r2:.4f})")
plt.plot(r_data, y_fit_puissance, '--', color='forestgreen', linewidth=2, 
         label=f"Ajustement libre $1/r^{{{popt_puissance[1]:.2f}}}$ ($R^2$={r2_loi_puissance:.4f})")

plt.xlabel("Distance au centre r (mm)")
plt.ylabel("Densité de photons ($N / mm^3$)")
plt.title("Identification de la loi de décroissance de la densité")
plt.grid(True, linestyle=':', alpha=0.6)
plt.legend()

plt.show()

# =============================================================================
# --- OVERLAY GRAPH : SIMULATION vs 1/r^n POWER LAW (LINEAR SCALE) ---
# =============================================================================

# Retrieving the optimal parameters found by your fit (e.g., n ~ 3.65)
n_optimal = popt_puissance[1] 
A_optimal = popt_puissance[0]

# Generating a smooth theoretical curve using the fitted power law
r_theoretical = np.linspace(r_data.min(), r_data.max(), 500)
y_theoretical_smooth = modele_general_puissance(r_theoretical, A_optimal, n_optimal)

# Creating a single plot in classical Linear Scale
plt.figure(figsize=(8, 5))

# Plotting simulation data points
plt.scatter(r_data, y_data, color='royalblue', alpha=0.7, s=30, label="Simulation Data")

# Plotting the fitted power law curve
plt.plot(r_theoretical, y_theoretical_smooth, color='crimson', linewidth=2, 
         label=f"Fitted Power Law: $1/r^{{{n_optimal:.2f}}}$")

# Setting English labels and titles
plt.xlabel("Distance from the center $r$ (mm)", fontsize=11)
plt.ylabel("Photon Density ($N / mm^3$)", fontsize=11)
plt.title("Photon Density Decay (Linear Scale)", fontsize=12, fontweight='bold')

plt.grid(True, linestyle=':', alpha=0.6)
plt.legend(fontsize=10)

plt.tight_layout()
plt.show()