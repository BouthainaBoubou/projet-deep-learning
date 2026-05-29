# Projet Deep Learning — EMSI

**Année universitaire 2025–2026 — Projet de fin de module**

Ce projet implémente, en PyTorch, trois familles de réseaux de neurones appliquées à trois géométries de données différentes, accompagnées d'une application Streamlit de démonstration.

- **Partie I — MLP** : détection de transactions frauduleuses (données tabulaires, *Credit Card Fraud*)
- **Partie II — CNN (LeNet-5)** : classification d'images de vêtements (*Fashion-MNIST*)
- **Partie III — Seq2Seq (GRU)** : traduction automatique Anglais → Français (*Tatoeba*)

---

## 1. Structure du projet

```
projet_deeplearning/
├── app/                      # Application Streamlit de démonstration
│   ├── app.py
│   ├── styles.py
│   └── .streamlit/config.toml
├── data/                     # Données (téléchargées automatiquement)
├── models/                   # Modèles entraînés (.pth) + vocabulaires (.json)
├── notebooks/                # Notebooks d'entraînement (Parties I, II, III)
├── src/                      # Code réutilisable
│   ├── models.py             # Architectures des 3 modèles
│   └── utils.py              # Chargement + fonctions de prédiction
├── tests/                    # Notebooks de test sur de nouvelles données
├── report/                   # Rapport scientifique
├── requirements.txt
└── README.md
```

> _[CAPTURE 1 — insérer ici une capture de l'arborescence du projet dans VS Code]_

---

## 2. Installation

**Prérequis :** Python 3.12 et, idéalement, un GPU NVIDIA (CUDA 12.x).

```bash
# 1. Créer et activer l'environnement virtuel (Python 3.12)
py -3.12 -m venv .venv
.venv\Scripts\activate

# 2. Installer PyTorch en version GPU (CUDA 12.1) — SEPAREMENT
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

# 3. Installer les autres dépendances
pip install -r requirements.txt
```

Vérification du GPU :

```bash
python -c "import torch; print(torch.__version__); print('GPU:', torch.cuda.is_available())"
```

> _[CAPTURE 2 — insérer ici la sortie montrant `+cu121` et `GPU: True`]_

---

## 3. Méthodologie générale

Chaque partie suit la même démarche scientifique : étude théorique, implémentation PyTorch, étude expérimentale, puis analyse critique. Les modèles entraînés sont sauvegardés sous forme de `state_dict` dans `models/`, ce qui permet de les recharger sans réentraînement. Le pré-traitement appliqué aux nouvelles données est rigoureusement identique à celui de l'entraînement (normalisation, encodage, redimensionnement).

---

## 4. Partie I — MLP (données tabulaires)

**Dataset :** Credit Card Fraud Detection. **Tâche :** classification binaire (fraude / normal).

**Architecture :** MLP à deux couches cachées (64 puis 32 neurones), activations ReLU, dropout 0,3, sortie sigmoïde. Trois stratégies d'initialisation comparées (gaussienne, constante, Xavier).

**Résultats sur l'ensemble de test :**

| Métrique | Valeur |
|----------|--------|
| Accuracy | ≈ 0.998 |
| Precision | ≈ 1.00 |
| Recall (fraudes) | ≈ 0.99 |
| F1-score | ≈ 0.99 |

> _[CAPTURE 3 — insérer la matrice de confusion + le rapport de classification de la Partie I]_

### Question de synthèse — Partie I

> *Dans quelle mesure un MLP bien paramétré constitue-t-il une solution pertinente pour la classification tabulaire sur un dataset réel, et quelles sont ses principales limites au regard de la structure statistique des données étudiées ?*

Un MLP est pertinent pour les données tabulaires car celles-ci ne présentent pas de structure spatiale ou temporelle exploitable : chaque caractéristique est une variable indépendante, et les couches entièrement connectées sont précisément conçues pour combiner librement toutes les variables d'entrée. Sur le dataset de fraude, le MLP atteint un excellent rappel sur la classe minoritaire, ce qui est l'objectif premier en détection de fraude. Le bon paramétrage (initialisation de Xavier pour stabiliser la variance des signaux, dropout pour limiter le surapprentissage, normalisation des entrées pour homogénéiser les échelles) est déterminant pour cette réussite.

Ses limites tiennent à la structure statistique des données. D'abord, le déséquilibre extrême des classes (les fraudes représentent moins de 0,2 % des transactions) impose un rééchantillonnage (SMOTE) ; or si ce rééchantillonnage est appliqué avant la séparation train/test, il provoque une fuite de données qui gonfle artificiellement les scores — la mesure honnête exige d'appliquer SMOTE uniquement sur l'ensemble d'entraînement. Ensuite, un MLP ne capture pas d'interactions structurées entre variables aussi efficacement que des modèles à arbres (gradient boosting), souvent supérieurs sur le tabulaire. Enfin, le MLP ne sait traiter que le format exact sur lequel il a été entraîné (ici 30 caractéristiques) : tout changement de schéma de données nécessite un réentraînement.

---

## 5. Partie II — CNN (images)

**Dataset :** Fashion-MNIST (images 1×28×28, 10 classes). **Architecture :** LeNet-5 (deux blocs convolution + max-pooling, trois couches entièrement connectées).

Les opérations fondamentales (corrélation croisée 2D, max-pooling, average-pooling) ont été implémentées manuellement et comparées à PyTorch (différence nulle). L'étude expérimentale a fait varier le padding, le stride, le pooling, le nombre de filtres et la convolution 1×1.

**Résultats :**

| Test | Dataset | Accuracy |
|------|---------|----------|
| Domaine d'entraînement | Fashion-MNIST | ≈ 89 % |
| Hors domaine | MNIST (chiffres) | ≈ 13 % |

Le contraste 89 % / 13 % illustre qu'un CNN ne généralise qu'au type de données vu à l'entraînement.

> _[CAPTURE 4 — insérer la figure des 10 prédictions Fashion-MNIST (predictions_cnn.png)]_

> _[CAPTURE 5 — insérer la comparaison MLP vs CNN sur le même dataset d'images]_

### Question de synthèse — Partie II

> *Pourquoi un CNN est-il plus pertinent qu'un MLP pour une tâche de classification d'images sur un dataset réel, et comment les choix de padding, stride, pooling et profondeur influencent-ils réellement les performances du modèle ?*

Un CNN est plus pertinent qu'un MLP pour les images car il exploite la structure spatiale que le MLP ignore. Là où un MLP aplatit l'image en un vecteur (détruisant le voisinage des pixels) et apprend un poids par pixel — d'où une explosion du nombre de paramètres et une absence d'invariance —, le CNN applique des filtres locaux partagés sur toute l'image. Ce partage de poids apporte trois avantages décisifs : une forte réduction du nombre de paramètres, une invariance par translation (un motif est reconnu où qu'il soit), et une hiérarchie de représentations (les premières couches détectent des bords, les suivantes des motifs, puis des objets). Expérimentalement, à nombre de paramètres comparable, le CNN dépasse nettement le MLP sur Fashion-MNIST.

Les hyperparamètres structurels agissent directement sur les performances. Le **padding** préserve la taille spatiale et évite de perdre l'information des bords (un padding de 2 sur un noyau 5×5 conserve la dimension). Le **stride** sous-échantillonne en déplaçant le filtre de plusieurs pixels : il réduit le coût de calcul et la taille des cartes, au prix d'une perte de résolution. Le **pooling** introduit une invariance locale et réduit la dimension tout en gardant l'information saillante (le max-pooling retient l'activation la plus forte). La **profondeur** augmente la capacité d'abstraction : plus le réseau est profond, plus les motifs appris sont complexes — mais au-delà d'un certain point, le gain stagne et le risque de surapprentissage croît. La **convolution 1×1** permet de recombiner les canaux et d'ajuster leur nombre sans modifier la taille spatiale.

---

## 6. Partie III — RNN / LSTM / GRU / Seq2Seq (séquences)

**Dataset :** corpus bilingue Tatoeba (paires anglais–français). **Tâche :** traduction automatique.

Comparaison des trois cellules récurrentes, démonstration de la rétropropagation dans le temps (BPTT) et du gradient clipping, modèle encodeur–décodeur GRU à deux couches avec teacher forcing, décodage glouton et beam search.

**Comparaison des cellules (perte de validation finale) :**

| Modèle | Val Loss |
|--------|----------|
| RNN | ≈ 4.79 |
| LSTM | ≈ 3.28 |
| GRU | ≈ 3.18 |

**Modèle final (Seq2Seq GRU) :** Perplexité ≈ 25, BLEU (beam k=3) ≈ 0.14.

> _[CAPTURE 6 — insérer le tableau comparatif RNN/LSTM/GRU et la courbe d'entraînement]_

> _[CAPTURE 7 — insérer quelques exemples de traduction (glouton vs beam search)]_

### Question de synthèse — Partie III

> *Dans quelle mesure les architectures récurrentes permettent-elles de modéliser efficacement une séquence réelle, et comment justifier le passage d'un RNN simple vers un LSTM/GRU puis vers un schéma encodeur–décodeur pour une tâche de génération ou de traduction ?*

Les architectures récurrentes modélisent une séquence en traitant les éléments l'un après l'autre tout en maintenant un état caché qui résume le passé : elles définissent une probabilité conditionnelle de chaque token sachant les précédents, ce qui correspond exactement à la nature séquentielle et ordonnée du langage. Cette mémoire leur permet de capturer des dépendances entre mots éloignés, contrairement à un modèle qui traiterait chaque mot isolément.

Le passage du RNN simple au LSTM/GRU se justifie par le problème de la disparition (et de l'explosion) du gradient lors de la BPTT : sur une longue séquence, le RNN simple voit son gradient s'évanouir, ce qui l'empêche d'apprendre les dépendances longues — illustré expérimentalement par sa perte de validation nettement plus élevée. Le LSTM et le GRU introduisent des mécanismes de portes (oubli, entrée, sortie pour le LSTM ; mise à jour et réinitialisation pour le GRU) qui régulent le flux d'information et préservent le gradient sur de longues distances. Le GRU, plus léger que le LSTM, atteint ici la meilleure performance. Le gradient clipping complète ce dispositif en bornant la norme du gradient pour éviter les explosions.

Le passage au schéma encodeur–décodeur (Seq2Seq) est imposé par la nature de la traduction : la phrase source et la phrase cible ont des longueurs différentes et un ordre des mots différent. L'encodeur compresse toute la phrase source en une représentation, que le décodeur déroule ensuite token par token pour générer la traduction. Le teacher forcing stabilise l'entraînement, tandis que le beam search améliore la qualité du décodage en explorant plusieurs hypothèses au lieu de choisir gloutonnement le mot le plus probable à chaque étape. Les limites observées (répétitions, mots inconnus `<unk>`, baisse de qualité sur les phrases longues) tiennent à l'absence de mécanisme d'attention et à la taille finie du vocabulaire.

---

## 7. Question transversale finale

> *Comment le deep learning adapte-t-il ses architectures à la structure des données — tabulaire, image et séquentielle — et pourquoi un même paradigme d'apprentissage supervisé doit-il être décliné différemment selon la géométrie, la dépendance locale, la temporalité et la représentation des données ?*

Le fil conducteur des trois parties est que l'apprentissage supervisé reste identique dans son principe (minimiser une fonction de perte par descente de gradient et rétropropagation), mais que l'**architecture** doit refléter la structure propre de chaque type de données — c'est ce qu'on appelle le biais inductif.

Pour les **données tabulaires**, il n'existe ni voisinage ni ordre privilégié entre les variables : chaque caractéristique est autonome. L'architecture adaptée est donc le MLP entièrement connecté, qui combine librement toutes les variables sans présupposer de structure.

Pour les **images**, l'information est portée par la disposition spatiale des pixels : un pixel n'a de sens que relativement à ses voisins, et un motif doit être reconnu indépendamment de sa position. Le CNN encode ce biais par la convolution locale et le partage de poids, ce qui apporte invariance par translation et hiérarchie de représentations — impossibles à obtenir efficacement avec un MLP.

Pour les **séquences**, l'information réside dans l'ordre et les dépendances temporelles entre éléments. Les réseaux récurrents encodent ce biais par un état caché propagé dans le temps, et les variantes à portes (LSTM/GRU) puis les schémas encodeur–décodeur gèrent les dépendances longues et les correspondances entre séquences de longueurs différentes.

Ainsi, un même paradigme se décline différemment parce que la géométrie (plate, spatiale ou temporelle), la dépendance locale (absente, spatiale ou séquentielle) et la représentation des données diffèrent fondamentalement : adapter l'architecture à cette structure, c'est injecter dans le modèle la bonne hypothèse a priori, ce qui réduit le nombre de paramètres nécessaires et améliore la généralisation.

---

## 8. Application de démonstration (Streamlit)

L'application `app/app.py` réunit les trois modèles dans une interface à trois onglets. Voir la section 9 pour les commandes et la section 10 pour les scénarios de test.

> _[CAPTURE 8 — insérer une capture de l'application Streamlit (les 3 onglets)]_

---

## 9. Commandes — lancer l'application

À exécuter **depuis la racine du projet**, avec l'environnement virtuel activé :

```bash
# (une seule fois) activer l'environnement
.venv\Scripts\activate

# lancer l'application
streamlit run app/app.py
```

L'interface s'ouvre automatiquement dans le navigateur (http://localhost:8501).

**Réentraîner un modèle :** ouvrir le notebook correspondant dans `notebooks/`, sélectionner le kernel `.venv`, puis « Run All ».

**Tester un modèle sur de nouvelles données :** ouvrir le notebook correspondant dans `tests/`, sélectionner le kernel `.venv`, puis « Run All ».

---

## 10. Scénarios de test de l'application

### Onglet MLP — détection de fraude
- **Scénario normal :** garder l'exemple pré-rempli (transaction normale) et cliquer « Analyser ». Résultat attendu : *Transaction normale*, faible probabilité de fraude.
- **Scénario fraude :** dans le notebook de test, copier les 30 valeurs d'une transaction de classe 1 (par ex. la ligne 541 du CSV), les coller dans l'app. Résultat attendu : *Fraude probable*, probabilité élevée.
- **Scénario erreur :** saisir moins de 30 valeurs → l'app affiche un avertissement (validation de la saisie).

### Onglet CNN — classification d'images
- **Scénario vêtement :** téléverser une image de vêtement (chaussure, t-shirt, sac) sur fond clair. Résultat attendu : la catégorie correcte avec une confiance élevée.
- **Scénario limite :** téléverser une image hors domaine (un chiffre, un objet quelconque). Résultat attendu : une prédiction peu fiable — illustration que le CNN ne généralise qu'à son domaine.
- **Astuce :** une image carrée, contrastée et centrée donne les meilleurs résultats (elle est redimensionnée en 28×28 niveaux de gris).

### Onglet Seq2Seq — traduction
- **Scénario simple :** taper `the weather is nice .` → traduction attendue proche de *le temps est sympa*.
- **Comparaison de décodage :** tester la même phrase en *Glouton* puis en *Beam search* et observer que le beam donne souvent une formulation plus fluide.
- **Scénario limite :** taper une phrase longue ou avec des mots rares → apparition de `<unk>` et erreurs, illustrant les limites du modèle sans attention.

---

## 11. Résultats — récapitulatif

| Modèle | Dataset | Performance principale |
|--------|---------|------------------------|
| MLP | Credit Card Fraud | F1 ≈ 0.99 |
| CNN | Fashion-MNIST | Accuracy ≈ 89 % |
| Seq2Seq | Tatoeba EN-FR | Perplexité ≈ 25, BLEU ≈ 0.14 |

---

## 12. Note sur les données

Le dossier `data/` est volumineux et n'est pas destiné à être livré. Les datasets se téléchargent automatiquement au premier lancement des notebooks (Fashion-MNIST, MNIST, corpus Tatoeba). Le fichier `creditcard.csv` doit être placé manuellement dans `data/`.