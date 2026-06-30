# Importăm modulul os pentru lucrul cu foldere și căi de fișiere
import os

# Importăm pandas pentru lucrul cu tabele de date
import pandas as pd

# Importăm numpy pentru operații numerice
import numpy as np

# Afișăm începutul Pasului 2
print("=== PASUL 2: Preprocesarea datelor ===")

# Definim calea de bază reală a proiectului
cale_baza = "D:/Disertatite/Coduri disertatie/"

# Definim calea către fișierul creat la Pasul 1
cale_dataset_working = os.path.join(cale_baza, "dataset_working.csv")

# Definim calea unde vom salva fișierul curățat
cale_dataset_curat = os.path.join(cale_baza, "dataset_curat.csv")

# Definim calea către folderul pentru figuri
cale_figuri = os.path.join(cale_baza, "figuri")

# Definim calea către folderul pentru rezultate
cale_rezultate = os.path.join(cale_baza, "rezultate")

# Afișăm că pregătim folderele necesare
print("\nCreez folderele necesare dacă nu există deja...")

# Creăm automat folderul pentru figuri
os.makedirs(cale_figuri, exist_ok=True)

# Creăm automat folderul pentru rezultate
os.makedirs(cale_rezultate, exist_ok=True)

# Afișăm confirmarea folderelor
print("Folderele figuri/ și rezultate/ sunt pregătite.")

# Afișăm calea din care citim datasetul de lucru
print(f"\nCitesc datasetul de lucru din: {cale_dataset_working}")

# Verificăm dacă fișierul dataset_working.csv există
if not os.path.exists(cale_dataset_working):
    # Afișăm mesaj clar dacă fișierul lipsește
    print("\nEROARE: Fișierul dataset_working.csv nu a fost găsit.")

    # Afișăm calea căutată
    print(f"Fișier căutat: {cale_dataset_working}")

    # Oprim programul
    raise SystemExit("Rulează mai întâi PASUL 1 sau verifică variabila cale_baza.")

# Încărcăm datasetul de lucru
df = pd.read_csv(cale_dataset_working)

# Afișăm confirmarea încărcării
print("Datasetul de lucru a fost încărcat cu succes.")

# Afișăm dimensiunea inițială
print("\nDimensiunea inițială a datasetului:")

# Printăm numărul de rânduri și coloane
print(df.shape)

# Afișăm coloanele originale
print("\nColoanele originale din fișier:")

# Printăm lista coloanelor originale
print(list(df.columns))

# Afișăm că redenumim coloanele
print("\nRedenumesc coloanele în format standard pentru analiză...")

# Definim dicționarul de redenumire din română în nume tehnice standard
redenumire_coloane = {
    "Sezonul accidentarii": "Season",
    "Tipul leziunii": "Injury",
    "Zile absente": "Days",
    "Meciuri pierdute": "Games missed",
    "Data start accidentare": "injury_from_parsed",
    "Data sfarsit accidentare": "injury_until_parsed",
    "Numele jucatorului": "player_name",
    "Varsta": "player_age",
    "Pozitia": "player_position",
    "Clubul": "club",
    "Liga": "league",
    "Total aparitii": "total_appearances",
    "Total minute jucate": "total_minutes_played",
    "Minute medii per meci": "avg_minutes_per_game",
    "Total goluri": "total_goals",
    "Total pase decisive": "total_assists",
    "Total cartonase galbene": "total_yellow_cards",
    "Total cartonase rosii": "total_red_cards",
    "Prima aparitie": "first_appearance_date",
    "Ultima aparitie": "last_appearance_date"
}

# Redenumim coloanele folosind dicționarul definit
df = df.rename(columns=redenumire_coloane)

# Afișăm coloanele după redenumire
print("\nColoanele după redenumire:")

# Printăm lista coloanelor noi
print(list(df.columns))

# Afișăm valorile lipsă înainte de curățare
print("\nValori lipsă înainte de curățare:")

# Printăm valorile lipsă pe fiecare coloană
print(df.isnull().sum())

# Afișăm că începem transformarea coloanei Days
print("\nTransform coloana Days în days_numeric...")

# Verificăm dacă există coloana Days
if "Days" not in df.columns:
    # Afișăm eroare dacă lipsește coloana
    print("\nEROARE: Coloana Days nu există în dataset.")

    # Oprim programul
    raise SystemExit("Verifică numele coloanei pentru zile absente în fișierul CSV.")

# Convertim coloana Days în text
df["Days"] = df["Days"].astype(str)

# Extragem numărul din valori de tipul 43 days sau 43
df["days_numeric"] = df["Days"].str.extract(r"(\d+)")

# Convertim rezultatul extras în valoare numerică
df["days_numeric"] = pd.to_numeric(df["days_numeric"], errors="coerce")

# Afișăm exemple de conversie
print("Exemple de conversie Days -> days_numeric:")

# Printăm primele 10 exemple
print(df[["Days", "days_numeric"]].head(10))

# Afișăm că începem crearea variabilei țintă
print("\nCreez variabila țintă injury_severity...")

# Definim funcția pentru severitatea clinică
def calculeaza_severitate(zile):
    # Dacă valoarea lipsește, returnăm valoare lipsă
    if pd.isna(zile):
        return np.nan

    # Dacă durata este între 0 și 7 zile, accidentarea este ușoară
    if zile <= 7:
        return "Usoara"

    # Dacă durata este între 8 și 28 zile, accidentarea este moderată
    elif zile <= 28:
        return "Moderata"

    # Dacă durata este peste 28 zile, accidentarea este severă
    else:
        return "Severa"

# Aplicăm funcția pe coloana days_numeric
df["injury_severity"] = df["days_numeric"].apply(calculeaza_severitate)

# Afișăm distribuția severității
print("\nDistribuția variabilei țintă injury_severity:")

# Printăm câte cazuri sunt în fiecare clasă
print(df["injury_severity"].value_counts(dropna=False))


# Afișăm că începem codificarea poziției
print("\nEncodez coloana player_position în player_position_encoded...")

# Verificăm dacă există coloana player_position
if "player_position" not in df.columns:
    # Afișăm eroare dacă lipsește coloana
    print("\nEROARE: Coloana player_position nu există în dataset.")

    # Oprim programul
    raise SystemExit("Verifică numele coloanei pentru poziția jucătorului.")

# Afișăm valorile unice din coloana player_position pentru control
print("\nPoziții găsite în dataset:")

# Printăm pozițiile și frecvența lor
print(df["player_position"].value_counts())

# Definim funcția care grupează pozițiile detaliate în 4 categorii mari
def encodeaza_pozitie(pozitie):
    # Dacă poziția lipsește, o codificăm drept altă valoare
    if pd.isna(pozitie):
        return 4

    # Transformăm poziția în text cu litere mici pentru comparații mai ușoare
    pozitie_text = str(pozitie).lower()

    # Dacă textul indică portar, returnăm codul pentru Goalkeeper
    if "goalkeeper" in pozitie_text or "keeper" in pozitie_text or "portar" in pozitie_text:
        return 0

    # Dacă textul indică fundaș, returnăm codul pentru Defender
    if "defender" in pozitie_text or "back" in pozitie_text or "centre-back" in pozitie_text or "center-back" in pozitie_text or "fundas" in pozitie_text:
        return 1

    # Dacă textul indică mijlocaș, returnăm codul pentru Midfielder
    if "midfield" in pozitie_text or "midfielder" in pozitie_text or "mijlocas" in pozitie_text:
        return 2

    # Dacă textul indică atacant sau extremă ofensivă, returnăm codul pentru Forward
    if "forward" in pozitie_text or "striker" in pozitie_text or "winger" in pozitie_text or "attack" in pozitie_text or "atacant" in pozitie_text:
        return 3

    # Pentru orice altă valoare necunoscută, returnăm codul 4
    return 4

# Aplicăm funcția de codificare pe coloana player_position
df["player_position_encoded"] = df["player_position"].apply(encodeaza_pozitie)

# Convertim codificarea poziției în număr întreg
df["player_position_encoded"] = df["player_position_encoded"].astype(int)

# Afișăm distribuția pozițiilor codificate
print("\nDistribuția pozițiilor codificate după gruparea corectată:")

# Printăm frecvența fiecărui cod de poziție
print(df["player_position_encoded"].value_counts().sort_index())

# Afișăm legenda codificării pozițiilor
print("\nLegendă player_position_encoded:")

# Afișăm codul pentru portari
print("0 = Goalkeeper")

# Afișăm codul pentru fundași
print("1 = Defender")

# Afișăm codul pentru mijlocași
print("2 = Midfielder")

# Afișăm codul pentru atacanți
print("3 = Forward")

# Afișăm codul pentru alte valori
print("4 = Alte valori sau valori lipsă")


# Afișăm că pregătim completarea valorilor numerice lipsă
print("\nCompletez valorile lipsă numerice cu mediana fiecărei coloane...")

# Selectăm toate coloanele numerice
coloane_numerice = df.select_dtypes(include=[np.number]).columns

# Parcurgem fiecare coloană numerică
for coloana in coloane_numerice:
    # Calculăm mediana coloanei
    mediana = df[coloana].median()

    # Completăm valorile lipsă cu mediana
    df[coloana] = df[coloana].fillna(mediana)

    # Afișăm coloana completată și mediana folosită
    print(f"Coloana numerică {coloana} a fost completată cu mediana: {mediana}")

# Afișăm valorile lipsă după curățare
print("\nValori lipsă după curățare:")

# Printăm valorile lipsă rămase
print(df.isnull().sum())

# Afișăm distribuția finală a țintei
print("\nDistribuția finală a variabilei țintă injury_severity:")

# Printăm distribuția finală
print(df["injury_severity"].value_counts(dropna=False))

# Afișăm primele 5 rânduri după preprocesare
print("\nPrimele 5 rânduri după preprocesare:")

# Printăm primele 5 rânduri
print(df.head())

# Afișăm că salvăm datasetul curățat
print(f"\nSalvez datasetul curățat la: {cale_dataset_curat}")

# Salvăm datasetul curățat
df.to_csv(cale_dataset_curat, index=False, encoding="utf-8-sig")

# Afișăm confirmarea salvării
print("Fișierul dataset_curat.csv a fost salvat cu succes.")

# Afișăm finalizarea Pasului 2
print("\n=== PASUL 2 FINALIZAT CU SUCCES ===")

# Afișăm instrucțiunea de confirmare
print("Te rog verifică în terminal că nu există erori și confirmă-mi ca să trecem la PASUL 3.")
