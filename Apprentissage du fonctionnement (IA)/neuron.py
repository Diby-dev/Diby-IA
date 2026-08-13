# On importe PyTorch.
# PyTorch va nous permettre de manipuler des nombres
# et, plus tard, d'entraîner notre réseau neuronal.
import torch


# Trois valeurs d'entrée de notre neurone.
# Pour l'instant, ce sont simplement trois nombres.
x = torch.tensor([1.0, 2.0, 3.0])


# Les "poids" du neurone.
# Chaque entrée possède un poids qui indique
# son importance dans le calcul.
weights = torch.tensor([0.5, 0.2, 0.1])


# Le biais du neurone.
# Il permet au neurone d'ajuster sa sortie.
bias = torch.tensor(0.5)


# Le neurone calcule une somme pondérée :
#
# (x1 × w1) + (x2 × w2) + (x3 × w3) + biais
#
# torch.dot() effectue :
# (1×0.5) + (2×0.2) + (3×0.1)
output = torch.dot(x, weights) + bias


# On affiche le résultat du neurone.
print("Sortie du neurone :", output)