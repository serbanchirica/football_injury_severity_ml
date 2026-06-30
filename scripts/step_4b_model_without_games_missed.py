# Importăm modulul os pentru lucrul cu foldere și căi de fișiere
import os

# Importăm pandas pentru lucrul cu tabele de date
import pandas as pd

# Importăm matplotlib pentru generarea graficelor
import matplotlib.pyplot as plt

# Importăm seaborn pentru grafice statistice clare
import seaborn as sns

# Importăm funcția pentru împărțirea datelor în train și test
from sklearn.model_selection import train_test_split

# Importăm modelul Random Forest
from sklearn.ensemble import RandomForestClassifier

# Importăm metricile de evaluare
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Afișăm începutul analizei suplimentare
print("=== PASUL 4B: Model preventiv fără Games missed ===")

# Definim calea de bază reală a proiectului
cale_baza = "D:/Disertatite/Coduri disertatie/"

# Definim calea către datasetul curățat
cale_dataset_curat = os.path.join(cale_baza, "dataset_curat.csv")

# Definim calea către folderul pentru figuri
cale_figuri = os.path.join(cale_baza, "figuri")

# Definim calea către folderul pentru rezultate
cale_rezultate = os.path.join(cale_baza, "rezultate")

# Definim calea fișierului text în care salvăm comparația
cale_rezultate_4b = os.path.join(cale_rezultate, "rezultate_model_fara_games_missed.txt")

# Afișăm că pregătim folderele
print("\nCreez folderele necesare dacă nu există deja...")

# Creăm folderul pentru figuri dacă nu există
os.makedirs(cale_figuri, exist_ok=True)

# Creăm folderul pentru rezultate dacă nu există
os.makedirs(cale_rezultate, exist_ok=True)

# Afișăm confirmarea folderelor
print("Folderele figuri/ și rezultate/ sunt pregătite.")

# Afișăm calea din care citim datasetul
print(f"\nCitesc datasetul curățat din: {cale_dataset_curat}")

# Verificăm dacă datasetul există
if not os.path.exists(cale_dataset_curat):
    # Afișăm eroare dacă fișierul lipsește
    print("\nEROARE: Fișierul dataset_curat.csv nu a fost găsit.")

    # Oprim programul
    raise SystemExit("Rulează mai întâi PASUL 2.")

# Încărcăm datasetul curățat
df = pd.read_csv(cale_dataset_curat)

# Afișăm confirmarea încărcării
print("Datasetul curățat a fost încărcat cu succes.")

# Definim variabila țintă
variabila_tinta = "injury_severity"

# Definim predictorii modelului complet
predictori_cu_games_missed = [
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

# Definim predictorii modelului preventiv fără Games missed
predictori_fara_games_missed = [
    "player_age",
    "player_position_encoded",
    "total_appearances",
    "total_minutes_played",
    "avg_minutes_per_game",
    "total_goals",
    "total_assists",
    "total_yellow_cards",
    "total_red_cards"
]

# Definim ordinea claselor clinice
clase = ["Usoara", "Moderata", "Severa"]

# Afișăm predictorii modelului complet
print("\nModelul complet folosește predictorii:")

# Parcurgem predictorii modelului complet
for predictor in predictori_cu_games_missed:
    # Afișăm predictorul curent
    print(f"- {predictor}")

# Afișăm predictorii modelului preventiv
print("\nModelul preventiv folosește predictorii:")

# Parcurgem predictorii modelului preventiv
for predictor in predictori_fara_games_missed:
    # Afișăm predictorul curent
    print(f"- {predictor}")

# Verificăm dacă toate coloanele necesare există
for coloana in predictori_cu_games_missed + [variabila_tinta]:
    # Dacă o coloană lipsește, afișăm eroare
    if coloana not in df.columns:
        # Afișăm numele coloanei lipsă
        print(f"\nEROARE: Lipsește coloana {coloana}")

        # Oprim programul
        raise SystemExit("Verifică dataset_curat.csv.")

# Eliminăm eventualele rânduri cu țintă lipsă
df_model = df.dropna(subset=[variabila_tinta]).copy()

# Definim X pentru modelul complet
X_cu = df_model[predictori_cu_games_missed]

# Definim X pentru modelul preventiv
X_fara = df_model[predictori_fara_games_missed]

# Definim y pentru ambele modele
y = df_model[variabila_tinta]

# Afișăm distribuția claselor
print("\nDistribuția claselor de severitate:")

# Printăm distribuția severității
print(y.value_counts())

# Afișăm că împărțim datele
print("\nÎmpart datele în train/test 80/20 pentru ambele modele...")

# Împărțim datele pentru modelul complet
X_cu_train, X_cu_test, y_train, y_test = train_test_split(
    X_cu,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Împărțim datele pentru modelul preventiv folosind același random_state
X_fara_train, X_fara_test, y_train_fara, y_test_fara = train_test_split(
    X_fara,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Afișăm dimensiunea train
print(f"Dimensiune train: {X_cu_train.shape}")

# Afișăm dimensiunea test
print(f"Dimensiune test: {X_cu_test.shape}")

# Afișăm că antrenăm modelul complet
print("\nAntrenez Random Forest cu Games missed...")

# Definim Random Forest complet
model_cu = RandomForestClassifier(n_estimators=100, random_state=42)

# Antrenăm Random Forest complet
model_cu.fit(X_cu_train, y_train)

# Prezicem clasele pentru modelul complet
y_pred_cu = model_cu.predict(X_cu_test)

# Calculăm accuracy pentru modelul complet
accuracy_cu = accuracy_score(y_test, y_pred_cu)

# Calculăm raportul de clasificare pentru modelul complet
raport_cu = classification_report(y_test, y_pred_cu, labels=clase)

# Calculăm matricea de confuzie pentru modelul complet
cm_cu = confusion_matrix(y_test, y_pred_cu, labels=clase)

# Afișăm accuracy pentru modelul complet
print(f"Accuracy Random Forest cu Games missed: {accuracy_cu:.4f}")

# Afișăm raportul modelului complet
print("\nClassification Report - cu Games missed:")

# Printăm raportul modelului complet
print(raport_cu)

# Afișăm că antrenăm modelul preventiv
print("\nAntrenez Random Forest fără Games missed...")

# Definim Random Forest preventiv
model_fara = RandomForestClassifier(n_estimators=100, random_state=42)

# Antrenăm Random Forest preventiv
model_fara.fit(X_fara_train, y_train_fara)

# Prezicem clasele pentru modelul preventiv
y_pred_fara = model_fara.predict(X_fara_test)

# Calculăm accuracy pentru modelul preventiv
accuracy_fara = accuracy_score(y_test_fara, y_pred_fara)

# Calculăm raportul de clasificare pentru modelul preventiv
raport_fara = classification_report(y_test_fara, y_pred_fara, labels=clase)

# Calculăm matricea de confuzie pentru modelul preventiv
cm_fara = confusion_matrix(y_test_fara, y_pred_fara, labels=clase)

# Afișăm accuracy pentru modelul preventiv
print(f"Accuracy Random Forest fără Games missed: {accuracy_fara:.4f}")

# Afișăm raportul modelului preventiv
print("\nClassification Report - fără Games missed:")

# Printăm raportul modelului preventiv
print(raport_fara)

# Afișăm că salvăm graficul de comparație
print("\nGenerez graficul de comparație a acurateții...")

# Creăm tabelul pentru comparația accuracy
df_accuracy = pd.DataFrame({
    "Model": ["RF cu Games missed", "RF fără Games missed"],
    "Accuracy": [accuracy_cu, accuracy_fara]
})

# Creăm figura pentru comparație
plt.figure(figsize=(12, 8))

# Construim barplotul de comparație
sns.barplot(data=df_accuracy, x="Model", y="Accuracy", hue="Model", palette="Set2", legend=False)

# Setăm limita axei Y între 0 și 1
plt.ylim(0, 1)

# Adăugăm titlul graficului
plt.title("Comparație Random Forest cu și fără Games missed")

# Adăugăm eticheta axei X
plt.xlabel("Variantă model")

# Adăugăm eticheta axei Y
plt.ylabel("Accuracy")

# Ajustăm layoutul
plt.tight_layout()

# Salvăm figura de comparație
plt.savefig(os.path.join(cale_figuri, "fig10_comparatie_cu_fara_games_missed.png"), dpi=300)

# Închidem figura
plt.close()

# Afișăm confirmarea salvării
print("Figura a fost salvată: fig10_comparatie_cu_fara_games_missed.png")

# Afișăm că salvăm matricea de confuzie pentru modelul preventiv
print("\nGenerez matricea de confuzie pentru modelul fără Games missed...")

# Creăm figura matricei de confuzie
plt.figure(figsize=(12, 8))

# Construim heatmapul matricei de confuzie
sns.heatmap(cm_fara, annot=True, fmt="d", cmap="Oranges", xticklabels=clase, yticklabels=clase)

# Adăugăm titlul graficului
plt.title("Matrice de confuzie - Random Forest fără Games missed")

# Adăugăm eticheta axei X
plt.xlabel("Clasa prezisă")

# Adăugăm eticheta axei Y
plt.ylabel("Clasa reală")

# Ajustăm layoutul
plt.tight_layout()

# Salvăm matricea de confuzie
plt.savefig(os.path.join(cale_figuri, "fig11_confusion_matrix_rf_fara_games_missed.png"), dpi=300)

# Închidem figura
plt.close()

# Afișăm confirmarea salvării
print("Figura a fost salvată: fig11_confusion_matrix_rf_fara_games_missed.png")

# Afișăm că generăm feature importance pentru modelul preventiv
print("\nGenerez Feature Importance pentru modelul fără Games missed...")

# Extragem importanțele predictorilor din modelul preventiv
importante_fara = model_fara.feature_importances_

# Construim tabelul importanțelor
df_importante_fara = pd.DataFrame({
    "Predictor": predictori_fara_games_missed,
    "Importanta": importante_fara
})

# Sortăm predictorii descrescător după importanță
df_importante_fara = df_importante_fara.sort_values(by="Importanta", ascending=False)

# Afișăm tabelul feature importance
print("\nFeature Importance - fără Games missed:")

# Printăm tabelul
print(df_importante_fara)

# Creăm figura pentru feature importance
plt.figure(figsize=(12, 8))

# Construim barplotul feature importance
sns.barplot(data=df_importante_fara, x="Importanta", y="Predictor", hue="Predictor", palette="viridis", legend=False)

# Adăugăm titlul graficului
plt.title("Importanța predictorilor - Random Forest fără Games missed")

# Adăugăm eticheta axei X
plt.xlabel("Importanță relativă")

# Adăugăm eticheta axei Y
plt.ylabel("Predictor")

# Ajustăm layoutul
plt.tight_layout()

# Salvăm figura feature importance
plt.savefig(os.path.join(cale_figuri, "fig12_feature_importance_fara_games_missed.png"), dpi=300)

# Închidem figura
plt.close()

# Afișăm confirmarea salvării
print("Figura a fost salvată: fig12_feature_importance_fara_games_missed.png")

# Identificăm cel mai important predictor preventiv
predictor_principal_fara = df_importante_fara.iloc[0]["Predictor"]

# Identificăm importanța predictorului principal
importanta_principala_fara = df_importante_fara.iloc[0]["Importanta"]

# Construim interpretarea clinică
interpretare = f"""
INTERPRETARE CLINICĂ:
Modelul cu Games missed are accuracy = {accuracy_cu:.4f}.
Modelul fără Games missed are accuracy = {accuracy_fara:.4f}.
Modelul fără Games missed este mai apropiat de o predicție preventivă, deoarece nu folosește o variabilă care apare după accidentare.
Dacă performanța scade, acest lucru este normal clinic, deoarece eliminăm o variabilă foarte strâns legată de severitatea deja produsă.
În modelul fără Games missed, cel mai important predictor este {predictor_principal_fara}, cu importanță relativă = {importanta_principala_fara:.4f}.
Acest rezultat este mai util pentru discuția biomedicală, deoarece sugerează ce caracteristici ale jucătorului și ale expunerii sportive pot fi asociate cu severitatea accidentării.
"""

# Afișăm interpretarea clinică
print(interpretare)

# Afișăm că salvăm rezultatele text
print(f"\nSalvez rezultatele în: {cale_rezultate_4b}")

# Deschidem fișierul text pentru scriere
with open(cale_rezultate_4b, "w", encoding="utf-8") as fisier:
    # Scriem titlul analizei
    fisier.write("PASUL 4B - Comparație Random Forest cu și fără Games missed\n")

    # Scriem separator
    fisier.write("=" * 70 + "\n\n")

    # Scriem accuracy model complet
    fisier.write(f"Accuracy RF cu Games missed: {accuracy_cu:.4f}\n")

    # Scriem accuracy model preventiv
    fisier.write(f"Accuracy RF fără Games missed: {accuracy_fara:.4f}\n\n")

    # Scriem raportul modelului complet
    fisier.write("CLASSIFICATION REPORT - CU GAMES MISSED\n")

    # Scriem raportul complet
    fisier.write(raport_cu + "\n")

    # Scriem matricea de confuzie completă
    fisier.write("Confusion Matrix - cu Games missed:\n")

    # Scriem matricea completă
    fisier.write(str(cm_cu) + "\n\n")

    # Scriem raportul modelului preventiv
    fisier.write("CLASSIFICATION REPORT - FĂRĂ GAMES MISSED\n")

    # Scriem raportul preventiv
    fisier.write(raport_fara + "\n")

    # Scriem matricea de confuzie preventivă
    fisier.write("Confusion Matrix - fără Games missed:\n")

    # Scriem matricea preventivă
    fisier.write(str(cm_fara) + "\n\n")

    # Scriem feature importance preventiv
    fisier.write("FEATURE IMPORTANCE - FĂRĂ GAMES MISSED\n")

    # Scriem tabelul feature importance
    fisier.write(df_importante_fara.to_string(index=False) + "\n\n")

    # Scriem interpretarea clinică
    fisier.write(interpretare + "\n")

    # Scriem figurile salvate
    fisier.write("FIGURI SALVATE\n")

    # Scriem figura de comparație
    fisier.write("- fig10_comparatie_cu_fara_games_missed.png\n")

    # Scriem matricea de confuzie preventivă
    fisier.write("- fig11_confusion_matrix_rf_fara_games_missed.png\n")

    # Scriem feature importance preventiv
    fisier.write("- fig12_feature_importance_fara_games_missed.png\n")

# Afișăm confirmarea salvării
print("Rezultatele Pasului 4B au fost salvate cu succes.")

# Afișăm finalul scriptului
print("\n=== PASUL 4B FINALIZAT CU SUCCES ===")

# Afișăm mesajul de continuare
print("Trimite-mi rezultatul din terminal și apoi trecem la PASUL 5 clinic.")
