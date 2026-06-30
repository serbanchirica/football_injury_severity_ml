# Importăm modulul os pentru lucrul cu foldere și căi de fișiere
import os

# Importăm pandas pentru lucrul cu tabele de date
import pandas as pd

# Importăm numpy pentru calcule numerice
import numpy as np

# Importăm matplotlib pentru generarea graficelor
import matplotlib.pyplot as plt

# Importăm seaborn pentru vizualizări statistice
import seaborn as sns

# Importăm funcția pentru împărțirea datelor în train și test
from sklearn.model_selection import train_test_split

# Importăm StandardScaler pentru standardizarea predictorilor la Logistic Regression
from sklearn.preprocessing import StandardScaler

# Importăm label_binarize pentru curbele ROC multiclasă
from sklearn.preprocessing import label_binarize

# Importăm Logistic Regression
from sklearn.linear_model import LogisticRegression

# Importăm Random Forest Classifier
from sklearn.ensemble import RandomForestClassifier

# Importăm metricile pentru evaluarea modelelor
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_curve, auc

# Afișăm începutul Pasului 4
print("=== PASUL 4: Modele Machine Learning și evaluare clinică ===")

# Definim calea de bază reală a proiectului
cale_baza = "D:/Disertatite/Coduri disertatie/"

# Definim calea către datasetul curățat de la Pasul 2
cale_dataset_curat = os.path.join(cale_baza, "dataset_curat.csv")

# Definim folderul unde salvăm figurile
cale_figuri = os.path.join(cale_baza, "figuri")

# Definim folderul unde salvăm rezultatele numerice
cale_rezultate = os.path.join(cale_baza, "rezultate")

# Definim calea fișierului text cu rezultatele modelelor
cale_rezultate_modele = os.path.join(cale_rezultate, "rezultate_modele.txt")

# Afișăm că pregătim folderele necesare
print("\nCreez folderele necesare dacă nu există deja...")

# Creăm automat folderul pentru figuri
os.makedirs(cale_figuri, exist_ok=True)

# Creăm automat folderul pentru rezultate
os.makedirs(cale_rezultate, exist_ok=True)

# Afișăm confirmarea folderelor
print("Folderele figuri/ și rezultate/ sunt pregătite.")

# Afișăm calea datasetului citit
print(f"\nCitesc datasetul curățat din: {cale_dataset_curat}")

# Verificăm dacă datasetul curățat există
if not os.path.exists(cale_dataset_curat):
    # Afișăm mesaj de eroare dacă lipsește fișierul
    print("\nEROARE: Fișierul dataset_curat.csv nu a fost găsit.")

    # Afișăm calea căutată
    print(f"Fișier căutat: {cale_dataset_curat}")

    # Oprim programul
    raise SystemExit("Rulează mai întâi PASUL 2 sau verifică variabila cale_baza.")

# Încărcăm datasetul curățat
df = pd.read_csv(cale_dataset_curat)

# Afișăm confirmarea încărcării datasetului
print("Datasetul curățat a fost încărcat cu succes.")

# Afișăm dimensiunea datasetului
print("\nDimensiunea datasetului folosit pentru modele:")

# Printăm forma datasetului
print(df.shape)

# Definim lista predictorilor folosiți în modele
predictori = [
    "player_age",
    "player_position_encoded",
    "total_appearances",
    "total_minutes_played",
    "avg_minutes_per_game",
    "total_goals",
    "total_assists",
    "total_yellow_cards",
    "total_red_cards",
    "Games missed"
]

# Definim numele variabilei țintă
variabila_tinta = "injury_severity"

# Afișăm predictorii folosiți
print("\nPredictorii folosiți în modele sunt:")

# Printăm fiecare predictor
for predictor in predictori:
    # Afișăm numele predictorului
    print(f"- {predictor}")

# Afișăm variabila țintă
print(f"\nVariabila țintă este: {variabila_tinta}")

# Verificăm dacă toate coloanele necesare există în dataset
for coloana in predictori + [variabila_tinta]:
    # Dacă o coloană lipsește, afișăm eroare
    if coloana not in df.columns:
        # Afișăm coloana lipsă
        print(f"\nEROARE: Coloana necesară lipsește: {coloana}")

        # Oprim programul
        raise SystemExit("Verifică dataset_curat.csv sau pașii anteriori.")

# Eliminăm eventualele rânduri unde variabila țintă lipsește
df_model = df.dropna(subset=[variabila_tinta]).copy()

# Afișăm dimensiunea datasetului după verificarea țintei
print("\nDimensiunea datasetului după verificarea variabilei țintă:")

# Printăm forma datasetului model
print(df_model.shape)

# Construim matricea predictorilor X
X = df_model[predictori]

# Construim vectorul țintă y
y = df_model[variabila_tinta]

# Afișăm distribuția claselor țintă
print("\nDistribuția claselor în variabila țintă:")

# Printăm distribuția claselor
print(y.value_counts())

# Definim ordinea claselor pentru evaluare clinică
clase = ["Usoara", "Moderata", "Severa"]

# Împărțim datele în set de antrenare și set de testare
print("\nÎmpart datele în 80% train și 20% test...")

# Aplicăm train_test_split cu stratificare pentru păstrarea proporțiilor claselor
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Afișăm dimensiunea setului de antrenare
print(f"Dimensiune train: {X_train.shape}")

# Afișăm dimensiunea setului de testare
print(f"Dimensiune test: {X_test.shape}")

# Afișăm că standardizăm datele pentru regresia logistică
print("\nStandardizez predictorii pentru Logistic Regression...")

# Creăm obiectul StandardScaler
scaler = StandardScaler()

# Învățăm scalarea pe train și transformăm train
X_train_scaled = scaler.fit_transform(X_train)

# Transformăm test folosind aceeași scalare
X_test_scaled = scaler.transform(X_test)

# Afișăm că antrenăm Logistic Regression
print("\nAntrenez Modelul 1: Logistic Regression...")

# Definim modelul Logistic Regression
model_logistic = LogisticRegression(max_iter=1000, random_state=42)


# Antrenăm modelul Logistic Regression
model_logistic.fit(X_train_scaled, y_train)

# Prezicem clasele pe setul de test
y_pred_logistic = model_logistic.predict(X_test_scaled)

# Calculăm probabilitățile pe setul de test pentru ROC
y_proba_logistic = model_logistic.predict_proba(X_test_scaled)

# Calculăm accuracy pentru Logistic Regression
accuracy_logistic = accuracy_score(y_test, y_pred_logistic)

# Construim classification report pentru Logistic Regression
raport_logistic = classification_report(y_test, y_pred_logistic, labels=clase)

# Calculăm matricea de confuzie pentru Logistic Regression
cm_logistic = confusion_matrix(y_test, y_pred_logistic, labels=clase)

# Afișăm accuracy Logistic Regression
print(f"Accuracy Logistic Regression: {accuracy_logistic:.4f}")

# Afișăm classification report Logistic Regression
print("\nClassification Report Logistic Regression:")

# Printăm raportul
print(raport_logistic)

# Afișăm că salvăm matricea de confuzie pentru Logistic Regression
print("\nSalvez matricea de confuzie pentru Logistic Regression...")

# Creăm figura pentru matricea de confuzie
plt.figure(figsize=(12, 8))

# Construim heatmapul matricei de confuzie
sns.heatmap(cm_logistic, annot=True, fmt="d", cmap="Blues", xticklabels=clase, yticklabels=clase)

# Adăugăm titlul graficului
plt.title("Matrice de confuzie - Logistic Regression")

# Adăugăm eticheta axei X
plt.xlabel("Clasa prezisă")

# Adăugăm eticheta axei Y
plt.ylabel("Clasa reală")

# Ajustăm layoutul
plt.tight_layout()

# Salvăm figura matricei de confuzie Logistic Regression
plt.savefig(os.path.join(cale_figuri, "fig_confusion_matrix_logistic_regression.png"), dpi=300)

# Închidem figura
plt.close()

# Afișăm confirmarea salvării
print("Matricea de confuzie Logistic Regression a fost salvată.")

# Afișăm că antrenăm Random Forest
print("\nAntrenez Modelul 2: Random Forest Classifier...")

# Definim modelul Random Forest
model_random_forest = RandomForestClassifier(n_estimators=100, random_state=42)

# Antrenăm modelul Random Forest
model_random_forest.fit(X_train, y_train)

# Prezicem clasele pe setul de test
y_pred_random_forest = model_random_forest.predict(X_test)

# Calculăm probabilitățile pe setul de test pentru ROC
y_proba_random_forest = model_random_forest.predict_proba(X_test)

# Calculăm accuracy pentru Random Forest
accuracy_random_forest = accuracy_score(y_test, y_pred_random_forest)

# Construim classification report pentru Random Forest
raport_random_forest = classification_report(y_test, y_pred_random_forest, labels=clase)

# Calculăm matricea de confuzie pentru Random Forest
cm_random_forest = confusion_matrix(y_test, y_pred_random_forest, labels=clase)

# Afișăm accuracy Random Forest
print(f"Accuracy Random Forest: {accuracy_random_forest:.4f}")

# Afișăm classification report Random Forest
print("\nClassification Report Random Forest:")

# Printăm raportul
print(raport_random_forest)

# Afișăm că salvăm matricea de confuzie pentru Random Forest
print("\nSalvez matricea de confuzie pentru Random Forest...")

# Creăm figura pentru matricea de confuzie Random Forest
plt.figure(figsize=(12, 8))

# Construim heatmapul matricei de confuzie
sns.heatmap(cm_random_forest, annot=True, fmt="d", cmap="Greens", xticklabels=clase, yticklabels=clase)

# Adăugăm titlul graficului
plt.title("Matrice de confuzie - Random Forest")

# Adăugăm eticheta axei X
plt.xlabel("Clasa prezisă")

# Adăugăm eticheta axei Y
plt.ylabel("Clasa reală")

# Ajustăm layoutul
plt.tight_layout()

# Salvăm figura matricei de confuzie Random Forest
plt.savefig(os.path.join(cale_figuri, "fig_confusion_matrix_random_forest.png"), dpi=300)

# Închidem figura
plt.close()

# Afișăm confirmarea salvării
print("Matricea de confuzie Random Forest a fost salvată.")

# Afișăm că generăm curba ROC
print("\nGenerez curba ROC multiclasă pentru ambele modele...")

# Binarizăm etichetele reale pentru calculul ROC multiclasă
y_test_binarizat = label_binarize(y_test, classes=clase)

# Creăm figura pentru curbele ROC
plt.figure(figsize=(12, 8))

# Parcurgem fiecare clasă pentru Logistic Regression
for i, clasa in enumerate(clase):
    # Calculăm false positive rate și true positive rate pentru Logistic Regression
    fpr_logistic, tpr_logistic, _ = roc_curve(y_test_binarizat[:, i], y_proba_logistic[:, i])

    # Calculăm AUC pentru Logistic Regression
    auc_logistic = auc(fpr_logistic, tpr_logistic)

    # Desenăm curba ROC pentru Logistic Regression
    plt.plot(fpr_logistic, tpr_logistic, linestyle="--", label=f"Logistic {clasa} AUC={auc_logistic:.2f}")

# Parcurgem fiecare clasă pentru Random Forest
for i, clasa in enumerate(clase):
    # Calculăm false positive rate și true positive rate pentru Random Forest
    fpr_rf, tpr_rf, _ = roc_curve(y_test_binarizat[:, i], y_proba_random_forest[:, i])

    # Calculăm AUC pentru Random Forest
    auc_rf = auc(fpr_rf, tpr_rf)

    # Desenăm curba ROC pentru Random Forest
    plt.plot(fpr_rf, tpr_rf, label=f"Random Forest {clasa} AUC={auc_rf:.2f}")

# Desenăm linia de referință pentru clasificare aleatorie
plt.plot([0, 1], [0, 1], color="gray", linestyle=":")

# Adăugăm titlul graficului
plt.title("Curbe ROC multiclasă pentru Logistic Regression și Random Forest")

# Adăugăm eticheta axei X
plt.xlabel("Rata fals pozitivă")

# Adăugăm eticheta axei Y
plt.ylabel("Rata adevărat pozitivă")

# Adăugăm legenda
plt.legend(loc="lower right")

# Ajustăm layoutul
plt.tight_layout()

# Salvăm figura ROC
plt.savefig(os.path.join(cale_figuri, "fig8_roc_curve.png"), dpi=300)

# Închidem figura
plt.close()

# Afișăm confirmarea salvării ROC
print("Curba ROC a fost salvată: fig8_roc_curve.png")

# Afișăm că generăm feature importance
print("\nGenerez Feature Importance pentru Random Forest...")

# Extragem importanțele predictorilor din Random Forest
importante = model_random_forest.feature_importances_

# Construim un tabel cu predictorii și importanța lor
df_importante = pd.DataFrame({
    "Predictor": predictori,
    "Importanta": importante
})

# Sortăm predictorii descrescător după importanță
df_importante = df_importante.sort_values(by="Importanta", ascending=False)

# Afișăm tabelul feature importance
print("\nFeature Importance - Random Forest:")

# Printăm tabelul
print(df_importante)

# Creăm figura pentru feature importance
plt.figure(figsize=(12, 8))

# Construim barplotul feature importance
sns.barplot(data=df_importante, x="Importanta", y="Predictor", hue="Predictor", palette="viridis", legend=False)

# Adăugăm titlul graficului
plt.title("Importanța predictorilor în modelul Random Forest")

# Adăugăm eticheta axei X
plt.xlabel("Importanță relativă")

# Adăugăm eticheta axei Y
plt.ylabel("Predictor")

# Ajustăm layoutul
plt.tight_layout()

# Salvăm figura feature importance
plt.savefig(os.path.join(cale_figuri, "fig9_feature_importance.png"), dpi=300)

# Închidem figura
plt.close()

# Afișăm confirmarea salvării feature importance
print("Feature Importance a fost salvată: fig9_feature_importance.png")

# Stabilim modelul mai bun pe baza accuracy
print("\nCompar performanța modelelor...")

# Verificăm dacă Random Forest are accuracy mai mare sau egală
if accuracy_random_forest >= accuracy_logistic:
    # Salvăm numele modelului mai bun
    model_mai_bun = "Random Forest"

    # Salvăm accuracy modelului mai bun
    accuracy_mai_bun = accuracy_random_forest

# Dacă Logistic Regression are accuracy mai mare
else:
    # Salvăm numele modelului mai bun
    model_mai_bun = "Logistic Regression"

    # Salvăm accuracy modelului mai bun
    accuracy_mai_bun = accuracy_logistic

# Identificăm predictorul cu cea mai mare importanță în Random Forest
predictor_principal = df_importante.iloc[0]["Predictor"]

# Identificăm valoarea importanței predictorului principal
importanta_principala = df_importante.iloc[0]["Importanta"]

# Construim interpretarea clinică
interpretare_clinica = f"""
INTERPRETARE CLINICĂ:
Modelul cu performanța cea mai bună pe setul de test este {model_mai_bun}, cu accuracy = {accuracy_mai_bun:.4f}.
În termeni clinici, acest model separă cel mai bine accidentările ușoare, moderate și severe pe baza profilului jucătorului și a istoricului de performanță.
În Random Forest, cel mai important predictor al severității accidentării este {predictor_principal}, cu importanță relativă = {importanta_principala:.4f}.
Această variabilă poate fi interpretată ca principalul factor asociat cu severitatea accidentării în acest set de date.
Rezultatul este relevant pentru bioingineria clinică deoarece susține utilizarea modelelor ML interpretabile în estimarea riscului și severității accidentărilor în fotbalul de înaltă performanță.
"""

# Afișăm interpretarea clinică în terminal
print(interpretare_clinica)

# Afișăm că salvăm rezultatele în fișier text
print(f"\nSalvez rezultatele numerice în: {cale_rezultate_modele}")

# Deschidem fișierul text pentru scriere
with open(cale_rezultate_modele, "w", encoding="utf-8") as fisier:
    # Scriem titlul rezultatelor
    fisier.write("PASUL 4 - Modele Machine Learning și evaluare clinică\n")

    # Scriem linie separatoare
    fisier.write("=" * 70 + "\n\n")

    # Scriem informații despre dataset
    fisier.write("INFORMAȚII DATASET\n")

    # Scriem dimensiunea datasetului
    fisier.write(f"Dimensiune dataset model: {df_model.shape}\n")

    # Scriem dimensiunea train
    fisier.write(f"Dimensiune train: {X_train.shape}\n")

    # Scriem dimensiunea test
    fisier.write(f"Dimensiune test: {X_test.shape}\n\n")

    # Scriem predictorii
    fisier.write("PREDICTORI FOLOSIȚI\n")

    # Parcurgem predictorii
    for predictor in predictori:
        # Scriem predictorul curent
        fisier.write(f"- {predictor}\n")

    # Scriem variabila țintă
    fisier.write(f"\nVariabila țintă: {variabila_tinta}\n\n")

    # Scriem distribuția claselor
    fisier.write("DISTRIBUȚIA CLASELOR\n")

    # Scriem distribuția țintei
    fisier.write(str(y.value_counts()) + "\n\n")

    # Scriem rezultatele Logistic Regression
    fisier.write("MODEL 1 - LOGISTIC REGRESSION\n")

    # Scriem accuracy Logistic Regression
    fisier.write(f"Accuracy: {accuracy_logistic:.4f}\n\n")

    # Scriem raport Logistic Regression
    fisier.write("Classification Report:\n")

    # Scriem classification report Logistic Regression
    fisier.write(raport_logistic + "\n")

    # Scriem matricea de confuzie Logistic Regression
    fisier.write("Confusion Matrix:\n")

    # Scriem matricea de confuzie Logistic Regression
    fisier.write(str(cm_logistic) + "\n\n")

    # Scriem rezultatele Random Forest
    fisier.write("MODEL 2 - RANDOM FOREST CLASSIFIER\n")

    # Scriem accuracy Random Forest
    fisier.write(f"Accuracy: {accuracy_random_forest:.4f}\n\n")

    # Scriem raport Random Forest
    fisier.write("Classification Report:\n")

    # Scriem classification report Random Forest
    fisier.write(raport_random_forest + "\n")

    # Scriem matricea de confuzie Random Forest
    fisier.write("Confusion Matrix:\n")

    # Scriem matricea de confuzie Random Forest
    fisier.write(str(cm_random_forest) + "\n\n")

    # Scriem feature importance
    fisier.write("FEATURE IMPORTANCE - RANDOM FOREST\n")

    # Scriem tabelul feature importance
    fisier.write(df_importante.to_string(index=False) + "\n\n")

    # Scriem interpretarea clinică
    fisier.write(interpretare_clinica + "\n")

    # Scriem lista fișierelor grafice salvate
    fisier.write("FIGURI SALVATE\n")

    # Scriem matricea de confuzie Logistic Regression
    fisier.write("- fig_confusion_matrix_logistic_regression.png\n")

    # Scriem matricea de confuzie Random Forest
    fisier.write("- fig_confusion_matrix_random_forest.png\n")

    # Scriem curba ROC
    fisier.write("- fig8_roc_curve.png\n")

    # Scriem feature importance
    fisier.write("- fig9_feature_importance.png\n")

# Afișăm confirmarea salvării rezultatelor
print("Rezultatele modelelor au fost salvate cu succes.")

# Afișăm lista fișierelor generate
print("\nFișiere generate la Pasul 4:")

# Afișăm matricea de confuzie Logistic Regression
print("1. fig_confusion_matrix_logistic_regression.png")

# Afișăm matricea de confuzie Random Forest
print("2. fig_confusion_matrix_random_forest.png")

# Afișăm curba ROC
print("3. fig8_roc_curve.png")

# Afișăm feature importance
print("4. fig9_feature_importance.png")

# Afișăm fișierul text cu rezultate
print("5. rezultate_modele.txt")

# Afișăm finalizarea Pasului 4
print("\n=== PASUL 4 FINALIZAT CU SUCCES ===")

# Afișăm mesajul final
print("Modelele ML au fost antrenate, evaluate și interpretate clinic.")
