# On importe PyTorch.
import torch

# "nn" contient les composants permettant
# de construire des réseaux neuronaux.
import torch.nn as nn


# --------------------------------------------------
# 1. CRÉATION DE NOTRE COUCHE
# --------------------------------------------------

# Nous avons :
#
# 3 valeurs en entrée
# ↓
# 3 neurones
#
# La couche possède donc :
#
# 3 × 3 = 9 poids
# + 3 biais
# = 12 paramètres
layer = nn.Linear(3, 3)


# --------------------------------------------------
# 2. NOS DONNÉES
# --------------------------------------------------

x = torch.tensor([1.0, 2.0, 3.0])


# --------------------------------------------------
# 3. FAIRE PASSER LES DONNÉES DANS LA COUCHE
# --------------------------------------------------

output = layer(x)


# --------------------------------------------------
# 4. AFFICHER LE RÉSULTAT
# --------------------------------------------------

print("Sortie :", output)


# --------------------------------------------------
# 5. AFFICHER LES PARAMÈTRES
# --------------------------------------------------

print("\nPoids :")
print(layer.weight)

print("\nBiais :")
print(layer.bias)