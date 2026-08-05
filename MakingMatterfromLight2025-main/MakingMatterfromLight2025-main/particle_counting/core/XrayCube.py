# -*- coding: utf-8 -*-
"""
Created on Wed Jul  8 11:28:10 2026

@author: sophi
"""

import numpy as np

class XrayUniformCube3D:
    """
    Coordinates and distribution of the X-ray bath in 3D 
    using a uniform distribution within a cube of side length L.
    """
    def __init__(
            self,
            L: float,
            n_samples=1000
        ):
        self.L = L  # Côté du cube (en mm)
        self.n_samples = n_samples

        # Génération immédiate des coordonnées uniformes
        self.xray_coords = self.gen_xray_cube(self.L, self.n_samples)

    def gen_xray_cube(self, L, n_samples) -> np.ndarray:
        """Generates a uniform 3D distribution of the X-ray pulse within a cube L^3"""
        
        # Tirage uniforme entre -L/2 et +L/2 pour chaque axe
        X = np.random.uniform(-L/2, L/2, n_samples)
        Y = np.random.uniform(-L/2, L/2, n_samples)
        Z = np.random.uniform(-L/2, L/2, n_samples)
        
        # Pour conserver le format à 4 colonnes [X, Y, Z, theta] requis par ton script,
        # on attribue un angle theta par défaut (ex: 0) ou aléatoire si nécessaire.
        theta = np.zeros(n_samples) 

        # Assemblage des colonnes : shape (n_samples, 4)
        coords = np.column_stack((X, Y, Z, theta))
        
        return coords

    def move_xrays(self, t):
        """Moves 3D xray points according to their velocity or expansion profile"""
        t_sec = t * 1e-9  # Conversion ps en s (si applicable)
        
        # Exemple d'expansion uniforme isotrope (les particules s'éloignent du centre)
        # Tu peux ajuster cette loi cinétique selon ce que ton maître de stage demande.
        moved_coords = []
        for r in self.get_xray_coords():
            # Si pas de vitesse propre (bain statique), dx = dy = dz = 0
            dx = 0.0
            dy = 0.0
            dz = 0.0
            moved_coords.append([r[0] + dx, r[1] + dy, r[2] + dz, r[3]])

        self.xray_coords = np.array(moved_coords)
        return self.xray_coords

    # --- Méthodes d'accès (Access Methods) ---
    def get_L(self) -> float: return self.L
    def get_xray_coords(self) -> np.ndarray: return self.xray_coords
    def get_n_samples(self) -> int: return self.n_samples
    def get_n_samples_total(self) -> int: return self.n_samples