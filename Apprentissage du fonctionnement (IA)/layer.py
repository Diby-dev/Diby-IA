# On importe PyTorch.
import torch


# --------------------------------------------------
# 1. NOS DONNÉES D'ENTRÉE
# --------------------------------------------------

# Nous avons 3 valeurs en entrée.
#
# On peut imaginer que ces trois valeurs
# représentent trois informations différentes.
x = torch.tensor([1.0, 2.0, 3.0])


# --------------------------------------------------
# 2. LES POIDS
# --------------------------------------------------

# Nous avons 3 neurones.
#
# Chaque neurone reçoit les 3 entrées.
#
# Nous avons donc :
#
# 3 neurones × 3 poids = 9 poids
#
# Chaque ligne correspond à un neurone.
weights = torch.tensor([
    [0.5, 0.2, 0.1],   # Neurone 1
    [0.1, 0.4, 0.3],   # Neurone 2
    [0.3, 0.1, 0.5]    # Neurone 3
])


# --------------------------------------------------
# 3. LES BIAIS
# --------------------------------------------------

# Chaque neurone possède son propre biais.
bias = torch.tensor([
    0.5,   # Biais neurone 1
    0.2,   # Biais neurone 2
    0.1    # Biais neurone 3
])


# --------------------------------------------------
# 4. CALCUL DE LA COUCHE
# --------------------------------------------------

# Chaque neurone calcule :
#
# (entrée × poids) + biais
#
# torch.matmul() effectue ici la multiplication
# entre les entrées et les poids.
outputs = torch.matmul(weights, x) + bias


# --------------------------------------------------
# 5. AFFICHAGE
# --------------------------------------------------

print("Entrées :", x)

print("\nPoids :")
print(weights)

print("\nBiais :")
print(bias)

print("\nSorties des neurones :")
print(outputs)