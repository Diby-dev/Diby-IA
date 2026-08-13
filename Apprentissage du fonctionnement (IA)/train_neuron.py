# On importe PyTorch.
import torch


# --------------------------------------------------
# 1. NOS DONNÉES D'ENTRAÎNEMENT
# --------------------------------------------------

# Les entrées que notre neurone va recevoir.
x = torch.tensor([1.0, 2.0, 3.0, 4.0])


# Les réponses correctes que nous voulons obtenir.
# Notre objectif est :
#
# 1 → 2
# 2 → 4
# 3 → 6
# 4 → 8
#
# Donc : y = x × 2
y = torch.tensor([2.0, 4.0, 6.0, 8.0])


# --------------------------------------------------
# 2. LES PARAMÈTRES DU NEURONE
# --------------------------------------------------

# Notre neurone possède deux paramètres :
#
# weight = poids
# bias   = biais
#
# On commence volontairement avec de mauvaises valeurs.
weight = torch.tensor(0.0, requires_grad=True)
bias = torch.tensor(0.0, requires_grad=True)


# --------------------------------------------------
# 3. APPRENTISSAGE
# --------------------------------------------------

# On va répéter l'apprentissage plusieurs fois.
for epoch in range(1000):

    # Le neurone fait ses prédictions.
    #
    # prédiction = x × poids + biais
    predictions = x * weight + bias


    # --------------------------------------------------
    # 4. CALCUL DE L'ERREUR
    # --------------------------------------------------

    # On calcule la différence entre :
    #
    # prédictions du neurone
    #          VS
    # bonnes réponses
    #
    # MSE = Mean Squared Error
    #
    # C'est une fonction qui mesure à quel point
    # notre modèle se trompe.
    loss = torch.mean((predictions - y) ** 2)


    # --------------------------------------------------
    # 5. CALCUL DES GRADIENTS
    # --------------------------------------------------

    # PyTorch calcule automatiquement comment la loss
    # dépend du poids et du biais.
    loss.backward()


    # --------------------------------------------------
    # 6. MODIFICATION DES PARAMÈTRES
    # --------------------------------------------------

    # On ne veut pas modifier les paramètres trop brutalement.
    # "learning_rate" contrôle la vitesse d'apprentissage.
    learning_rate = 0.01

    with torch.no_grad():

        # On modifie le poids dans la direction
        # qui permet de réduire l'erreur.
        weight -= learning_rate * weight.grad

        # Même chose pour le biais.
        bias -= learning_rate * bias.grad


    # --------------------------------------------------
    # 7. RÉINITIALISATION DES GRADIENTS
    # --------------------------------------------------

    # PyTorch accumule les gradients.
    # Nous devons donc les remettre à zéro avant
    # la prochaine itération.
    weight.grad.zero_()
    bias.grad.zero_()


    # Afficher l'évolution de l'apprentissage
    # toutes les 100 itérations.
    if epoch % 100 == 0:
        print(
            f"Epoch {epoch} | "
            f"Erreur : {loss.item():.4f} | "
            f"Poids : {weight.item():.4f} | "
            f"Biais : {bias.item():.4f}"
        )


# --------------------------------------------------
# 8. TEST FINAL
# --------------------------------------------------

print("\n--- Résultat final ---")

print("Poids appris :", weight.item())
print("Biais appris :", bias.item())


# On teste une nouvelle valeur que le neurone
# n'a jamais vue pendant l'entraînement.
test = torch.tensor(5.0)

prediction = test * weight + bias

print("Pour x = 5, le neurone prédit :", prediction.item())