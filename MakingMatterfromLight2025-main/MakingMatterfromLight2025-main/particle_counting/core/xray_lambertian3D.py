# -*- coding: utf-8 -*-


import numpy as np
from core.xray import Xray 

class XrayLambertian3D:
    """
    Coordinates and distribution of the X-ray bath in 3D 
    using a Lambertian angular profile and a Gaussian volume spread.
    """
    def __init__(
            self,
            fwhm: float,
            rotation=0,
            n_samples_angular=400,
            n_samples=10
        ):
        self.fwhm = fwhm
        self.variance = (fwhm / 2.3548) ** 2  # Convert FWHM to variance
        self.rotation = rotation
        self.n_samples_angular = n_samples_angular
        self.n_samples = n_samples

        # CORRECTION : On force mean = 0 pour remplir le cœur de la distribution
        self.xray_coords, self.n_samples_lambert = self.gen_xray_seed(
            mean =0, 
            variance = self.get_variance(),
            rotation = rotation,
            n_samples_angular = n_samples_angular,
            n_samples = n_samples,
            get_n_lambert = True
        )

    def gen_xray_seed(self, mean, variance, **kwargs) -> tuple:
        """Generates a 3D lambertian distribution of the X-ray pulse"""
        rotation = kwargs.get('rotation', 0)
        n_samples_angular = kwargs.get('n_samples_angular', 400)
        n_samples = kwargs.get('n_samples', 10)
        get_n_lambert = kwargs.get('get_n_lambert', False)

        coords = []
        n_lambert = 0
        
        # Échantillonnage angulaire sur 180 degrés
        angles = np.linspace(0 + rotation, np.pi + rotation, n_samples_angular)
        
        for theta in angles:
            # Loi de Lambert : le nombre d'échantillons dépend de l'angle
            lambert_samples = int(round(n_samples * np.cos(np.pi/2 - theta + rotation)))
            if lambert_samples <= 0:
                continue  # Pas de particules générées pour les angles négatifs ou nuls
            
            # Distribution normale radiale (ici centrée en 0)
            ndist = np.random.normal(mean, variance, lambert_samples)
            # ADAPTATION 3D : Distribution normale sur l'axe Z pour donner du volume
            ndist_z = np.random.normal(0, variance, lambert_samples)

            # Matrice de rotation 2D dans le plan (X, Y)
            rot_matrix = np.array([
                [np.cos(theta), -np.sin(theta)],
                [np.sin(theta), np.cos(theta)]
            ])

            # Construction des coordonnées 3D [X, Y, Z, theta]
            for i in range(lambert_samples):
                k = ndist[i]
                z_coord = ndist_z[i]
                
                rotated_coords = np.matmul(rot_matrix, [k, 0])
                # On conserve le format à 4 colonnes requis par verify_bw
                coords.append([rotated_coords[0], rotated_coords[1], z_coord, theta])
                
            n_lambert += lambert_samples

        if get_n_lambert:
            return np.array(coords), n_lambert
        return np.array(coords)

    def move_xrays(self, t):
        """Moves 3D xray points and updates internal coordinates"""
        t_sec = t * 1e-9  # Unit conversion (ps to s)
        moved_coords = []
        for r in self.get_xray_coords():
            dx = 0.3 * t_sec * np.cos(r[3])  # c = 0.3 mm/ps
            dy = 0.3 * t_sec * np.sin(r[3])
            dz = 0  # Expansion principalement transverse par rapport à la bande
            moved_coords.append([r[0] + dx, r[1] + dy, r[2] + dz, r[3]])

        self.xray_coords = np.array(moved_coords)
        return self.xray_coords
    
    def get_effective_volume_analytical(self) -> float:
        """
        Calcule le volume effectif gaussien 3D théorique (en mm^3).
        V_eff = (2*pi)^(3/2) * sigma^3
        """
        sigma = np.sqrt(self.variance)
        return (2.0 * np.pi) ** (1.5) * (sigma ** 3)

    # --- Méthodes d'accès (Access Methods) ---
    def get_fwhm(self) -> float: return self.fwhm
    def get_variance(self) -> float: return self.variance
    def get_xray_coords(self) -> np.ndarray: return self.xray_coords
    def get_n_samples_angular(self) -> int: return self.n_samples_angular
    def get_n_samples(self) -> int: return self.n_samples
    def get_rotation(self) -> float: return self.rotation
    def get_n_samples_total(self) -> int: return self.n_samples_lambert