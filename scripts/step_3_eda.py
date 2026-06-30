# Importăm modulul os pentru lucrul cu foldere și căi de fișiere
import os

# Importăm pandas pentru lucrul cu tabele de date
import pandas as pd

# Importăm numpy pentru operații numerice
import numpy as np

# Importăm matplotlib pentru construirea graficelor
import matplotlib.pyplot as plt

# Importăm seaborn pentru grafice statistice mai clare
import seaborn as sns

# Afișăm începutul Pasului 3
print("=== PASUL 3: Analiza exploratorie a datelor EDA ===")

# Definim calea de bază reală a proiectului
cale_baza = "D:/Disertatite/Coduri disertatie/"

# Definim calea către datasetul curățat la Pasul 2
cale_dataset_curat = os.path.join(cale_baza, "dataset_curat.csv")

# Definim calea către folderul unde salvăm figurile
cale_figuri = os.path.join(cale_baza, "figuri")

# Definim calea către folderul unde salvăm rezultatele
cale_rezultate = os.path.join(cale_baza, "rezultate")

# Afișăm că pregătim folderele necesare
print("\nCreez folderele necesare dacă nu există deja...")

# Creăm automat folderul pentru figuri
os.makedirs(cale_figuri, exist_ok=True)

# Creăm automat folderul pentru rezultate
os.makedirs(cale_rezultate, exist_ok=True)

# Afișăm confirmarea folderelor
print("Folderele figuri/ și rezultate/ sunt pregătite.")

# Afișăm calea din care citim datasetul curățat
print(f"\nCitesc datasetul curățat din: {cale_dataset_curat}")

# Verificăm dacă fișierul dataset_curat.csv există
if not os.path.exists(cale_dataset_curat):
    # Afișăm mesaj de eroare dacă fișierul lipsește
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
print("\nDimensiunea datasetului folosit pentru EDA:")

# Printăm numărul de rânduri și coloane
print(df.shape)

# Setăm stilul general al graficelor seaborn
sns.set_theme(style="whitegrid")

# Setăm dimensiunea fonturilor pentru grafice
plt.rcParams.update({
    "font.size": 12,
    "axes.titlesize": 16,
    "axes.labelsize": 13,
    "xtick.labelsize": 11,
    "ytick.labelsize": 11
})

# Definim ordinea clinică a severității accidentărilor
ordine_severitate = ["Usoara", "Moderata", "Severa"]

# Definim ordinea pozițiilor principale
ordine_pozitii = ["Goalkeeper", "Defender", "Midfielder", "Forward"]

# Afișăm că începem Figura 1
print("\nGenerez Figura 1: numărul de accidentări per poziție...")

# Creăm figura cu dimensiunea cerută
plt.figure(figsize=(12, 8))

# Calculăm numărul de accidentări pentru fiecare poziție
accidentari_pozitie = df["player_position_encoded"].map({
    0: "Goalkeeper",
    1: "Defender",
    2: "Midfielder",
    3: "Forward",
    4: "Altele"
}).value_counts().reindex(ordine_pozitii)

# Construim barplotul pentru accidentări per poziție
sns.barplot(x=accidentari_pozitie.index, y=accidentari_pozitie.values, hue=accidentari_pozitie.index, palette="Set2", legend=False)

# Adăugăm titlul graficului
plt.title("Numărul de accidentări în funcție de poziția jucătorului")

# Adăugăm eticheta axei X
plt.xlabel("Poziția jucătorului")

# Adăugăm eticheta axei Y
plt.ylabel("Număr de accidentări")

# Rotunjim layoutul pentru a evita suprapuneri
plt.tight_layout()

# Salvăm figura în folderul figuri
plt.savefig(os.path.join(cale_figuri, "fig1_accidentari_pozitie.png"), dpi=300)

# Închidem figura pentru a elibera memoria
plt.close()

# Afișăm confirmarea salvării figurii 1
print("Figura 1 a fost salvată: fig1_accidentari_pozitie.png")

# Afișăm că începem Figura 2
print("\nGenerez Figura 2: vârsta jucătorului vs numărul total de accidentări per jucător...")

# Grupăm datele pe jucător pentru a calcula numărul total de accidentări
accidentari_jucator = df.groupby("player_name").agg({
    "player_age": "median",
    "Injury": "count"
}).reset_index()

# Redenumim coloana Injury în numar_accidentari
accidentari_jucator = accidentari_jucator.rename(columns={"Injury": "numar_accidentari"})

# Creăm figura cu dimensiunea cerută
plt.figure(figsize=(12, 8))

# Construim scatterplot cu linie de tendință
sns.regplot(data=accidentari_jucator, x="player_age", y="numar_accidentari", scatter_kws={"alpha": 0.45}, line_kws={"color": "red"})

# Adăugăm titlul graficului
plt.title("Relația dintre vârsta jucătorului și numărul total de accidentări")

# Adăugăm eticheta axei X
plt.xlabel("Vârsta jucătorului")

# Adăugăm eticheta axei Y
plt.ylabel("Număr total de accidentări per jucător")

# Rotunjim layoutul
plt.tight_layout()

# Salvăm figura 2
plt.savefig(os.path.join(cale_figuri, "fig2_varsta_accidentari.png"), dpi=300)

# Închidem figura
plt.close()

# Afișăm confirmarea salvării figurii 2
print("Figura 2 a fost salvată: fig2_varsta_accidentari.png")

# Afișăm că începem Figura 3
print("\nGenerez Figura 3: heatmap cu corelații între variabilele numerice...")

# Selectăm doar coloanele numerice pentru corelații
df_numeric = df.select_dtypes(include=[np.number])

# Calculăm matricea de corelații
matrice_corelatii = df_numeric.corr()

# Creăm figura cu dimensiunea cerută
plt.figure(figsize=(12, 8))

# Construim heatmapul corelațiilor
sns.heatmap(matrice_corelatii, annot=True, fmt=".2f", cmap="coolwarm", linewidths=0.5)

# Adăugăm titlul graficului
plt.title("Heatmap al corelațiilor între variabilele numerice")

# Rotunjim layoutul
plt.tight_layout()

# Salvăm figura 3
plt.savefig(os.path.join(cale_figuri, "fig3_heatmap_corelatii.png"), dpi=300)

# Închidem figura
plt.close()

# Afișăm confirmarea salvării figurii 3
print("Figura 3 a fost salvată: fig3_heatmap_corelatii.png")

# Afișăm că începem Figura 4
print("\nGenerez Figura 4: distribuția severității accidentărilor...")

# Creăm figura cu dimensiunea cerută
plt.figure(figsize=(12, 8))

# Calculăm distribuția severității în ordinea clinică
distributie_severitate = df["injury_severity"].value_counts().reindex(ordine_severitate)

# Construim barplotul severității
sns.barplot(x=distributie_severitate.index, y=distributie_severitate.values, hue=distributie_severitate.index, palette="Set1", legend=False)

# Adăugăm titlul graficului
plt.title("Distribuția severității accidentărilor")

# Adăugăm eticheta axei X
plt.xlabel("Nivel de severitate")

# Adăugăm eticheta axei Y
plt.ylabel("Număr de accidentări")

# Rotunjim layoutul
plt.tight_layout()

# Salvăm figura 4
plt.savefig(os.path.join(cale_figuri, "fig4_severitate_distributie.png"), dpi=300)

# Închidem figura
plt.close()

# Afișăm confirmarea salvării figurii 4
print("Figura 4 a fost salvată: fig4_severitate_distributie.png")

# Afișăm că începem Figura 5
print("\nGenerez Figura 5: top 15 cele mai frecvente tipuri de leziuni...")

# Calculăm top 15 tipuri de leziuni
top_leziuni = df["Injury"].value_counts().head(15)

# Creăm figura cu dimensiunea cerută
plt.figure(figsize=(12, 8))

# Construim barplotul orizontal
sns.barplot(x=top_leziuni.values, y=top_leziuni.index, hue=top_leziuni.index, palette="viridis", legend=False)

# Adăugăm titlul graficului
plt.title("Top 15 cele mai frecvente tipuri de leziuni")

# Adăugăm eticheta axei X
plt.xlabel("Număr de accidentări")

# Adăugăm eticheta axei Y
plt.ylabel("Tipul leziunii")

# Rotunjim layoutul
plt.tight_layout()

# Salvăm figura 5
plt.savefig(os.path.join(cale_figuri, "fig5_top_leziuni.png"), dpi=300)

# Închidem figura
plt.close()

# Afișăm confirmarea salvării figurii 5
print("Figura 5 a fost salvată: fig5_top_leziuni.png")

# Afișăm că începem Figura 6
print("\nGenerez Figura 6: numărul de accidentări per ligă...")

# Calculăm numărul de accidentări per ligă
accidentari_liga = df["league"].value_counts()

# Creăm figura cu dimensiunea cerută
plt.figure(figsize=(12, 8))

# Construim barplotul pe ligi
sns.barplot(x=accidentari_liga.index, y=accidentari_liga.values, hue=accidentari_liga.index, palette="Set3", legend=False)

# Adăugăm titlul graficului
plt.title("Numărul de accidentări în funcție de ligă")

# Adăugăm eticheta axei X
plt.xlabel("Liga")

# Adăugăm eticheta axei Y
plt.ylabel("Număr de accidentări")

# Rotim etichetele ligilor pentru lizibilitate
plt.xticks(rotation=25)

# Rotunjim layoutul
plt.tight_layout()

# Salvăm figura 6
plt.savefig(os.path.join(cale_figuri, "fig6_accidentari_liga.png"), dpi=300)

# Închidem figura
plt.close()

# Afișăm confirmarea salvării figurii 6
print("Figura 6 a fost salvată: fig6_accidentari_liga.png")

# Afișăm că începem Figura 7
print("\nGenerez Figura 7: distribuția minutelor jucate per severitate...")

# Creăm figura cu dimensiunea cerută
plt.figure(figsize=(12, 8))

# Construim boxplotul pentru minute jucate per severitate
sns.boxplot(data=df, x="injury_severity", y="total_minutes_played", order=ordine_severitate, hue="injury_severity", palette="Set2", legend=False)

# Adăugăm titlul graficului
plt.title("Distribuția minutelor totale jucate în funcție de severitatea accidentării")

# Adăugăm eticheta axei X
plt.xlabel("Nivel de severitate")

# Adăugăm eticheta axei Y
plt.ylabel("Total minute jucate")

# Rotunjim layoutul
plt.tight_layout()

# Salvăm figura 7
plt.savefig(os.path.join(cale_figuri, "fig7_minute_severitate.png"), dpi=300)

# Închidem figura
plt.close()

# Afișăm confirmarea salvării figurii 7
print("Figura 7 a fost salvată: fig7_minute_severitate.png")

# Afișăm lista completă a figurilor salvate
print("\nFigurile generate și salvate în folderul figuri/ sunt:")

# Afișăm figura 1
print("1. fig1_accidentari_pozitie.png")

# Afișăm figura 2
print("2. fig2_varsta_accidentari.png")

# Afișăm figura 3
print("3. fig3_heatmap_corelatii.png")

# Afișăm figura 4
print("4. fig4_severitate_distributie.png")

# Afișăm figura 5
print("5. fig5_top_leziuni.png")

# Afișăm figura 6
print("6. fig6_accidentari_liga.png")

# Afișăm figura 7
print("7. fig7_minute_severitate.png")

# Afișăm finalizarea Pasului 3
print("\n=== PASUL 3 FINALIZAT CU SUCCES ===")

# Afișăm instrucțiunea de confirmare
print("Te rog verifică folderul figuri/ și confirmă-mi ca să trecem la PASUL 4.")
