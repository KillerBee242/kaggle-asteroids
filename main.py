# === 1. Importation des librairies ===
import pandas as pd
from sklearn.preprocessing import LabelEncoder

# === 2. Chargement des données ===
df = pd.read_csv('data/impacts.csv')

# === 3. Sélection des colonnes pertinentes ===
cols_to_keep = [
    'Cumulative Impact Probability',
    'Asteroid Velocity',
    'Asteroid Magnitude',
    'Asteroid Diameter (km)',
    'Cumulative Palermo Scale'
]
df = df[cols_to_keep].copy()

# === 4. Création de la variable cible : 'risk_level' (Classification multi-classes) ===
def label_palermo(score) :
    if score < -6 :
        return "Négligeable"
    elif score < -2 :
        return "Faible"
    elif score < 0 :
        return "Modéré"
    else :
        return "Élevé"

df['risk_level'] = df['Cumulative Palermo Scale'].apply(label_palermo)

# === 5. Encodage de la variable cible ===
le = LabelEncoder()
df['risk_level_encoded'] = le.fit_transform(df['risk_level'])

# === 6. Vérification des classes et de leur encodage ===
print("Classes :", list(le.classes_))
print("Mapping :", dict(zip(le.classes_, le.transform(le.classes_))))
print("\nDistribution des classes :")
print(df["risk_level"].value_counts())

# === 7. Aperçu du DataFrame prêt ===
df.head()