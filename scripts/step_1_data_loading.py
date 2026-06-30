# Importăm modulul os pentru lucrul cu foldere și căi de fișiere
import os

# Importăm modulul sys pentru a folosi interpreterul Python curent
import sys

# Importăm modulul subprocess pentru instalarea automată a librăriilor lipsă
import subprocess

# Afișăm începutul Pasului 1
print("=== PASUL 1: Încărcarea și explorarea datelor ===")

# Definim librăriile necesare pentru analiză
librarii_necesare = ["pandas", "numpy", "matplotlib", "seaborn", "sklearn", "openpyxl"]

# Definim numele corecte pentru instalarea prin pip
nume_instalare = {
    "pandas": "pandas",
    "numpy": "numpy",
    "matplotlib": "matplotlib",
    "seaborn": "seaborn",
    "sklearn": "scikit-learn",
    "openpyxl": "openpyxl"
}

# Afișăm că verificăm librăriile
print("\nVerific librăriile necesare...")

# Parcurgem fiecare librărie necesară
for librarie in librarii_necesare:
    # Încercăm să importăm librăria
    try:
        # Importăm librăria după nume
        __import__(librarie)

        # Afișăm că librăria este deja instalată
        print(f"Librăria {librarie} este deja instalată.")

    # Dacă librăria lipsește
    except ImportError:
        # Afișăm că librăria va fi instalată
        print(f"Librăria {librarie} lipsește. O instalez acum...")

        # Instalăm librăria lipsă
        subprocess.check_call([sys.executable, "-m", "pip", "install", nume_instalare[librarie]])

        # Afișăm confirmarea instalării
        print(f"Librăria {librarie} a fost instalată cu succes.")

# Importăm pandas pentru tabele de date
import pandas as pd

# Importăm numpy pentru calcule numerice
import numpy as np

# Importăm matplotlib pentru grafice
import matplotlib.pyplot as plt

# Importăm seaborn pentru grafice statistice
import seaborn as sns

# Afișăm că librăriile sunt pregătite
print("\nToate librăriile necesare sunt pregătite.")

# IMPORTANT: aici trebuie să fie folderul real în care se află fișierul Excel
cale_baza = "D:/Disertatite/Coduri disertatie/"

# Dacă folderul tău se numește de fapt Disertatite, folosește linia de mai jos în locul celei de sus
# cale_baza = "D:/Disertatite/Coduri disertatie/"

# Definim numele fișierului Excel principal
nume_fisier_excel = "dizertatie_baza_de_date.xlsx"

# Construim calea completă către fișierul Excel
cale_excel = os.path.join(cale_baza, nume_fisier_excel)

# Definim numele sheet-ului din Excel
nume_sheet = "Dataset Final Unit"

# Definim folderul unde vor fi salvate figurile
cale_figuri = os.path.join(cale_baza, "figuri")

# Definim folderul unde vor fi salvate rezultatele
cale_rezultate = os.path.join(cale_baza, "rezultate")

# Definim calea fișierului CSV de lucru
cale_csv_working = os.path.join(cale_baza, "dataset_working.csv")

# Afișăm calea pe care programul o caută
print(f"\nProgramul caută fișierul Excel aici: {cale_excel}")

# Verificăm dacă folderul de bază există
if not os.path.exists(cale_baza):
    # Afișăm mesaj clar dacă folderul nu există
    print("\nEROARE: Folderul de bază nu există.")

    # Afișăm folderul problematic
    print(f"Folder căutat: {cale_baza}")

    # Oprim programul ca să nu apară erori mai greu de citit
    raise SystemExit("Corectează variabila cale_baza cu folderul real de pe calculatorul tău.")

# Verificăm dacă fișierul Excel există
if not os.path.exists(cale_excel):
    # Afișăm mesaj clar dacă fișierul nu există
    print("\nEROARE: Fișierul Excel nu a fost găsit.")

    # Afișăm fișierul căutat
    print(f"Fișier căutat: {cale_excel}")

    # Afișăm fișierele existente în folderul de bază
    print("\nFișiere găsite în folderul de bază:")

    # Parcurgem fișierele din folderul de bază
    for fisier in os.listdir(cale_baza):
        # Afișăm fiecare fișier găsit
        print(f"- {fisier}")

    # Oprim programul cu mesaj simplu
    raise SystemExit("Verifică numele fișierului Excel sau modifică variabila cale_baza.")

# Afișăm că vom crea folderele necesare
print("\nCreez folderele necesare dacă nu există deja...")

# Creăm automat folderul pentru figuri
os.makedirs(cale_figuri, exist_ok=True)

# Creăm automat folderul pentru rezultate
os.makedirs(cale_rezultate, exist_ok=True)

# Afișăm confirmarea pregătirii folderelor
print("Folderele figuri/ și rezultate/ sunt pregătite.")

# Afișăm că încărcăm fișierul Excel
print(f"\nÎncarc fișierul Excel din: {cale_excel}")

# Încărcăm datele din Excel
df = pd.read_excel(cale_excel, sheet_name=nume_sheet, header=1)


# Afișăm confirmarea încărcării
print("Fișierul Excel a fost încărcat cu succes.")

# Afișăm primele 5 rânduri
print("\nPrimele 5 rânduri din baza de date:")

# Printăm primele 5 rânduri
print(df.head())

# Afișăm dimensiunea bazei de date
print("\nDimensiunea bazei de date, format rânduri x coloane:")

# Printăm forma tabelului
print(df.shape)

# Afișăm lista completă a coloanelor
print("\nLista completă a coloanelor:")

# Parcurgem coloanele și le afișăm numerotat
for numar, coloana in enumerate(df.columns, start=1):
    # Afișăm numărul și numele coloanei
    print(f"{numar}. {coloana}")

# Afișăm statistici descriptive numerice
print("\nStatistici descriptive pentru coloanele numerice:")

# Printăm statisticile descriptive numerice
print(df.describe())

# Afișăm statistici descriptive generale
print("\nStatistici descriptive generale pentru toate coloanele:")

# Printăm statistici pentru toate coloanele
print(df.describe(include="all"))

# Afișăm verificarea jucătorilor unici
print("\nVerific numărul de jucători unici:")

# Verificăm dacă există coloana player_name
if "player_name" in df.columns:
    # Afișăm numărul de jucători unici
    print(f"Număr jucători unici: {df['player_name'].nunique()}")

# Dacă nu există coloana player_name
else:
    # Afișăm avertisment
    print("Coloana player_name nu a fost găsită în fișier.")

# Afișăm verificarea ligilor
print("\nVerific distribuția accidentărilor pe ligi:")

# Verificăm dacă există coloana league
if "league" in df.columns:
    # Afișăm distribuția pe ligi
    print(df["league"].value_counts())

# Dacă nu există coloana league
else:
    # Afișăm avertisment
    print("Coloana league nu a fost găsită în fișier.")

# Afișăm valorile lipsă
print("\nNumărul de valori lipsă pe fiecare coloană:")

# Printăm valorile lipsă pe coloane
print(df.isnull().sum())

# Afișăm salvarea CSV
print(f"\nSalvez copia de lucru în format CSV la: {cale_csv_working}")

# Salvăm baza de date în format CSV
df.to_csv(cale_csv_working, index=False, encoding="utf-8-sig")

# Afișăm confirmarea salvării
print("Fișierul dataset_working.csv a fost salvat cu succes.")

# Afișăm finalizarea Pasului 1
print("\n=== PASUL 1 FINALIZAT CU SUCCES ===")

# Afișăm instrucțiunea de confirmare
print("Te rog verifică în terminal că nu există erori și confirmă-mi ca să trecem la PASUL 2.")
