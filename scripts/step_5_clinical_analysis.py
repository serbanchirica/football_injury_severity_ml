# Importăm modulul os pentru lucrul cu foldere și căi de fișiere
import os

# Importăm pandas pentru lucrul cu tabele de date
import pandas as pd

# Importăm matplotlib pentru generarea graficelor
import matplotlib.pyplot as plt

# Importăm seaborn pentru grafice statistice clare
import seaborn as sns

# Afișăm începutul Pasului 5
print("=== PASUL 5: Analiză clinică descriptivă ===")

# Definim calea de bază reală a proiectului
cale_baza = "D:/Disertatite/Coduri disertatie/"

# Definim calea către datasetul curățat
cale_dataset_curat = os.path.join(cale_baza, "dataset_curat.csv")

# Definim calea către folderul pentru figuri
cale_figuri = os.path.join(cale_baza, "figuri")

# Definim calea către folderul pentru rezultate
cale_rezultate = os.path.join(cale_baza, "rezultate")

# Definim calea fișierului text cu analiza clinică
cale_rezultate_clinice = os.path.join(cale_rezultate, "rezultate_analiza_clinica.txt")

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

# Afișăm dimensiunea datasetului
print("\nDimensiunea datasetului pentru analiza clinică:")

# Printăm forma datasetului
print(df.shape)

# Definim ordinea severității clinice
ordine_severitate = ["Usoara", "Moderata", "Severa"]

# Definim ordinea pozițiilor
ordine_pozitii = ["Goalkeeper", "Defender", "Midfielder", "Forward"]

# Creăm o coloană nouă cu pozițiile grupate ca text clinic
print("\nCreez coloana player_position_group pentru interpretare clinică...")

# Mapăm codurile pozițiilor în denumiri clare
df["player_position_group"] = df["player_position_encoded"].map({
    0: "Goalkeeper",
    1: "Defender",
    2: "Midfielder",
    3: "Forward",
    4: "Altele"
})

# Setăm stilul graficelor
sns.set_theme(style="whitegrid")

# Setăm dimensiunile fonturilor
plt.rcParams.update({
    "font.size": 12,
    "axes.titlesize": 16,
    "axes.labelsize": 13,
    "xtick.labelsize": 11,
    "ytick.labelsize": 11
})

# Afișăm că generăm tabelul severitate pe poziție
print("\nCalculez severitatea accidentărilor pe poziție...")

# Construim tabelul cu număr de accidentări pe poziție și severitate
tabel_severitate_pozitie = pd.crosstab(
    df["player_position_group"],
    df["injury_severity"]
).reindex(index=ordine_pozitii, columns=ordine_severitate)

# Afișăm tabelul în terminal
print(tabel_severitate_pozitie)

# Afișăm că generăm graficul severitate pe poziție
print("\nGenerez Figura 13: severitatea accidentărilor pe poziție...")

# Creăm figura
plt.figure(figsize=(12, 8))

# Construim barplot stivuit folosind pandas
tabel_severitate_pozitie.plot(kind="bar", stacked=True, figsize=(12, 8), colormap="Set2")

# Adăugăm titlul
plt.title("Distribuția severității accidentărilor în funcție de poziție")

# Adăugăm eticheta axei X
plt.xlabel("Poziția jucătorului")

# Adăugăm eticheta axei Y
plt.ylabel("Număr de accidentări")

# Rotim etichetele axei X
plt.xticks(rotation=0)

# Ajustăm layoutul
plt.tight_layout()

# Salvăm figura
plt.savefig(os.path.join(cale_figuri, "fig13_severitate_pe_pozitie.png"), dpi=300)

# Închidem figura
plt.close()

# Afișăm confirmarea salvării
print("Figura a fost salvată: fig13_severitate_pe_pozitie.png")

# Afișăm că generăm tabelul severitate pe ligă
print("\nCalculez severitatea accidentărilor pe ligă...")

# Construim tabelul cu severitate pe ligă
tabel_severitate_liga = pd.crosstab(
    df["league"],
    df["injury_severity"]
).reindex(columns=ordine_severitate)

# Afișăm tabelul în terminal
print(tabel_severitate_liga)

# Afișăm că generăm graficul severitate pe ligă
print("\nGenerez Figura 14: severitatea accidentărilor pe ligă...")

# Construim figura
plt.figure(figsize=(12, 8))

# Construim barplot stivuit
tabel_severitate_liga.plot(kind="bar", stacked=True, figsize=(12, 8), colormap="Set3")

# Adăugăm titlul
plt.title("Distribuția severității accidentărilor în funcție de ligă")

# Adăugăm eticheta axei X
plt.xlabel("Liga")

# Adăugăm eticheta axei Y
plt.ylabel("Număr de accidentări")

# Rotim etichetele ligilor
plt.xticks(rotation=25)

# Ajustăm layoutul
plt.tight_layout()

# Salvăm figura
plt.savefig(os.path.join(cale_figuri, "fig14_severitate_pe_liga.png"), dpi=300)

# Închidem figura
plt.close()

# Afișăm confirmarea salvării
print("Figura a fost salvată: fig14_severitate_pe_liga.png")

# Afișăm că analizăm top leziuni severe
print("\nCalculez top 15 leziuni severe...")

# Filtrăm doar accidentările severe
df_severe = df[df["injury_severity"] == "Severa"]

# Calculăm top 15 leziuni severe
top_leziuni_severe = df_severe["Injury"].value_counts().head(15)

# Afișăm topul în terminal
print(top_leziuni_severe)

# Afișăm că generăm figura top leziuni severe
print("\nGenerez Figura 15: top 15 leziuni severe...")

# Creăm figura
plt.figure(figsize=(12, 8))

# Construim barplot orizontal
sns.barplot(x=top_leziuni_severe.values, y=top_leziuni_severe.index, hue=top_leziuni_severe.index, palette="Reds_r", legend=False)

# Adăugăm titlul
plt.title("Top 15 tipuri de leziuni asociate cu accidentări severe")

# Adăugăm eticheta axei X
plt.xlabel("Număr de accidentări severe")

# Adăugăm eticheta axei Y
plt.ylabel("Tipul leziunii")

# Ajustăm layoutul
plt.tight_layout()

# Salvăm figura
plt.savefig(os.path.join(cale_figuri, "fig15_top_leziuni_severe.png"), dpi=300)

# Închidem figura
plt.close()

# Afișăm confirmarea salvării
print("Figura a fost salvată: fig15_top_leziuni_severe.png")

# Afișăm că analizăm durata medie de absență pe tip de leziune
print("\nCalculez durata medie de absență pentru cele mai frecvente tipuri de leziuni...")

# Identificăm cele mai frecvente 15 tipuri de leziuni
top_15_leziuni = df["Injury"].value_counts().head(15).index

# Filtrăm datasetul la aceste 15 leziuni
df_top_15 = df[df["Injury"].isin(top_15_leziuni)]

# Calculăm media zilelor absente pentru fiecare tip de leziune
durata_medie_leziuni = df_top_15.groupby("Injury")["days_numeric"].mean().sort_values(ascending=False)

# Afișăm durata medie în terminal
print(durata_medie_leziuni)

# Afișăm că generăm figura durată medie leziuni
print("\nGenerez Figura 16: durata medie de absență pe tip de leziune...")

# Creăm figura
plt.figure(figsize=(12, 8))

# Construim barplot orizontal
sns.barplot(x=durata_medie_leziuni.values, y=durata_medie_leziuni.index, hue=durata_medie_leziuni.index, palette="magma", legend=False)

# Adăugăm titlul
plt.title("Durata medie de absență pentru cele mai frecvente tipuri de leziuni")

# Adăugăm eticheta axei X
plt.xlabel("Durata medie de absență (zile)")

# Adăugăm eticheta axei Y
plt.ylabel("Tipul leziunii")

# Ajustăm layoutul
plt.tight_layout()

# Salvăm figura
plt.savefig(os.path.join(cale_figuri, "fig16_durata_medie_leziuni.png"), dpi=300)

# Închidem figura
plt.close()

# Afișăm confirmarea salvării
print("Figura a fost salvată: fig16_durata_medie_leziuni.png")

# Afișăm că analizăm durata medie pe poziție
print("\nCalculez durata medie de absență pe poziție...")

# Calculăm durata medie de absență pe poziție
durata_medie_pozitie = df.groupby("player_position_group")["days_numeric"].mean().reindex(ordine_pozitii)

# Afișăm durata medie pe poziție
print(durata_medie_pozitie)

# Afișăm că generăm figura durată medie pe poziție
print("\nGenerez Figura 17: durata medie de absență pe poziție...")

# Creăm figura
plt.figure(figsize=(12, 8))

# Construim barplotul duratei medii pe poziție
sns.barplot(x=durata_medie_pozitie.index, y=durata_medie_pozitie.values, hue=durata_medie_pozitie.index, palette="Set2", legend=False)

# Adăugăm titlul
plt.title("Durata medie de absență în funcție de poziția jucătorului")

# Adăugăm eticheta axei X
plt.xlabel("Poziția jucătorului")

# Adăugăm eticheta axei Y
plt.ylabel("Durata medie de absență (zile)")

# Ajustăm layoutul
plt.tight_layout()

# Salvăm figura
plt.savefig(os.path.join(cale_figuri, "fig17_durata_medie_pozitie.png"), dpi=300)

# Închidem figura
plt.close()

# Afișăm confirmarea salvării
print("Figura a fost salvată: fig17_durata_medie_pozitie.png")

# Afișăm că salvăm tabelele clinice în fișier text
print(f"\nSalvez analiza clinică în: {cale_rezultate_clinice}")

# Deschidem fișierul text pentru scriere
with open(cale_rezultate_clinice, "w", encoding="utf-8") as fisier:
    # Scriem titlul analizei
    fisier.write("PASUL 5 - Analiză clinică descriptivă\n")

    # Scriem separator
    fisier.write("=" * 70 + "\n\n")

    # Scriem explicația generală
    fisier.write("Această analiză descrie distribuția severității accidentărilor în funcție de poziție, ligă și tipul leziunii.\n")
    fisier.write("Scopul este de a susține interpretarea biomedicală și clinică a rezultatelor ML.\n\n")

    # Scriem tabelul severitate pe poziție
    fisier.write("1. Severitatea accidentărilor pe poziție\n")
    fisier.write(str(tabel_severitate_pozitie) + "\n\n")

    # Scriem tabelul severitate pe ligă
    fisier.write("2. Severitatea accidentărilor pe ligă\n")
    fisier.write(str(tabel_severitate_liga) + "\n\n")

    # Scriem top leziuni severe
    fisier.write("3. Top 15 leziuni severe\n")
    fisier.write(str(top_leziuni_severe) + "\n\n")

    # Scriem durata medie pe leziuni
    fisier.write("4. Durata medie de absență pentru cele mai frecvente leziuni\n")
    fisier.write(str(durata_medie_leziuni) + "\n\n")

    # Scriem durata medie pe poziție
    fisier.write("5. Durata medie de absență pe poziție\n")
    fisier.write(str(durata_medie_pozitie) + "\n\n")

    # Scriem interpretare clinică
    fisier.write("INTERPRETARE CLINICĂ GENERALĂ\n")
    fisier.write("Distribuția severității pe poziție poate reflecta diferențe biomecanice între rolurile tactice.\n")
    fisier.write("Fundașii și atacanții sunt expuși frecvent la dueluri, sprinturi, accelerări și decelerări, ceea ce poate crește riscul de leziuni musculo-scheletale.\n")
    fisier.write("Durata medie de absență pe tip de leziune oferă o imagine asupra impactului funcțional al diagnosticului asupra disponibilității sportive.\n")
    fisier.write("Leziunile severe sunt relevante clinic deoarece implică recuperare prelungită, reabilitare complexă și risc crescut de recidivă.\n\n")

    # Scriem figurile salvate
    fisier.write("FIGURI SALVATE\n")
    fisier.write("- fig13_severitate_pe_pozitie.png\n")
    fisier.write("- fig14_severitate_pe_liga.png\n")
    fisier.write("- fig15_top_leziuni_severe.png\n")
    fisier.write("- fig16_durata_medie_leziuni.png\n")
    fisier.write("- fig17_durata_medie_pozitie.png\n")

# Afișăm confirmarea salvării
print("Analiza clinică a fost salvată cu succes.")

# Afișăm lista figurilor generate
print("\nFiguri generate la Pasul 5:")

# Afișăm figura 13
print("1. fig13_severitate_pe_pozitie.png")

# Afișăm figura 14
print("2. fig14_severitate_pe_liga.png")

# Afișăm figura 15
print("3. fig15_top_leziuni_severe.png")

# Afișăm figura 16
print("4. fig16_durata_medie_leziuni.png")

# Afișăm figura 17
print("5. fig17_durata_medie_pozitie.png")

# Afișăm fișierul text
print("6. rezultate_analiza_clinica.txt")

# Afișăm finalizarea Pasului 5
print("\n=== PASUL 5 FINALIZAT CU SUCCES ===")

# Afișăm mesajul final
print("Analiza clinică descriptivă este gata pentru interpretarea biomedicală din disertație.")
