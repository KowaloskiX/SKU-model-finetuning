# Hackology II — Object Detection Challenge

## Harmonogram

- **Start hackathonu:** sobota **2026-05-23 12:00** (Europe/Warsaw)
- **Deadline submissions:** niedziela **2026-05-24 12:00** (Europe/Warsaw)
- **Format:** 24h on-site na uczelni
- **Komunikacja:** Discord — `TODO: invite link` (uzupełnione przed startem)

## Zadanie

Wykrywanie obiektów (object detection) w formacie COCO. Metryka: **mAP@0.5**.

## Opis Podejścia (Team 15)

Oto krótki opis tego, jak podeszliśmy do problemu (i co ostatecznie zadziałało). Zależało nam na wyciągnięciu maxa z mAP@0.5, mieszcząc się w 30-minutowym timeoucie na T4.

### 1. Model i Trening
Bazujemy na **YOLO11m**. Uznaliśmy, że wersje "l" i "x" są zbyt obciążające obliczeniowo pod wąskie ramy czasowe ewaluacji, a "m" daje najlepszy stosunek szybkości do jakości.
- **Hierarchical Loss:** Ponieważ mamy 369 klas i mnóstwo podobnych do siebie produktów (np. ta sama marka, inna pojemność), zmusiliśmy model do uczenia się taksonomii (najpierw rozpoznaj markę, potem wariant).
- **Filtrowanie danych (Real vs Synthetic):** Zbiór treningowy to mieszanka, ale na sam koniec przeprowadziliśmy fine-tuning tylko na prawdziwych zdjęciach z półek. Użyliśmy metadanych `images[*].source_dataset`, żeby wyciąć z treningu obrazy syntetyczne (`SIDG_TRAIN` i `SIDG_SYNTH_TRAIN`). Przyniosło to zauważalny wzrost mAP.
- Trening przeprowadziliśmy w rozdzielczości `imgsz=1280` z użyciem harmonogramu cosine LR oraz augmentacji Mosaic.

### 2. Inferencja (Jak zmaksymalizowaliśmy mAP@0.5)
Nasz skrypt `predict.py` przeszedł sporo iteracji. Kluczowe decyzje:
- **Odblokowanie potencjału modelu (+7.5% mAP z samego kodu):** Dobry model (z Hierarchical Loss, ~63% mAP) to nie wszystko. Zauważyliśmy, że domyślne ustawienia ukrywały jego możliwości. Wymuszenie rozdzielczości inferencji na 1280px (zamiast domyślnych 640px) i poprawne wpięcie natywnego TTA dały nam gigantyczny skok z 63% na 70.5% bez ponownego trenowania sieci.
- **Złożenie 3 modeli (WBF Ensemble):** Zamiast polegać na jednej sieci, stworzyliśmy zespół (ensemble) 3 najlepszych wariantów modeli. Predykcje łączone są za pomocą algorytmu Weighted Boxes Fusion.
- **Maksymalizacja Recall (próg 0.001):** Metryka mAP@0.5 mocno karze za pominięcie obiektu (False Negatives), a wybacza fałszywe alarmy, jeśli mają niższy wynik pewności. Obniżyliśmy próg `confidence` do 0.001, żeby złapać dosłownie wszystko, i ustawiliśmy twardy limit 300 detekcji na zdjęcie, żeby rozmiar pliku JSON nie przekroczył 50MB. Odfiltrowujemy też obiekty o zerowych wymiarach — przy tak niskim progu YOLO potrafi wygenerować zdegenerowane boxy, co powodowało odrzucenie zgłoszenia przez system ewaluacyjny.

### 3. Kompromisy i Narzędzia
- **Co wyrzuciliśmy:** Testowaliśmy OCR do czytania etykiet i dwuetapowe podejście z wycinaniem boxów (Crop-and-Reclassify), ale to było po prostu za wolne pod 30-minutowy limit na T4.
- **Infrastruktura (Płatne Chmury):** Zgodnie z regulaminem zgłaszamy wykorzystanie płatnych usług chmurowych do trenowania modeli na mocnych GPU: Hugging Face Jobs (A100) oraz RunPod (A100)
- **AI:** Używaliśmy asystentów Claude Code oraz Codex głównie do szybkiej refaktoryzacji pipeline'u inferencji, generowania boilerplate'u do testów i pomocy przy dokumentacji.

## Szybki start

```bash
# 1. Zainstaluj zależności
uv sync

# 2. Pobierz dane
./download_data.sh

# 3. Uruchom baseline
uv run predict --input data/ --output submissions/predictions.json

# 4. Zgłoś wynik
git add submissions/predictions.json
git commit -m "submission: baseline yolov8n"
git push
```

## Struktura repo

```
├── predict.py              # Twój skrypt predykcji (interfejs CLI)
├── taxonomy.json           # Mapowanie kategorii
├── download_data.sh        # Pobranie datasetu
├── checksums.sha256        # Weryfikacja integralności danych
├── pyproject.toml          # Zależności (uv)
├── submissions/            # Tutaj wrzucasz predictions.json
│   └── predictions.json
├── notebooks/
│   └── 01_exploration.ipynb  # EDA notebook
│   └── 01_train_colab.ipynb  # EDA notebook
└── .github/workflows/
    └── submit.yml          # Auto-submit po pushu do submissions/
```

## Interfejs predict.py

**Wymagany interfejs CLI** — ewaluacja prywatna uruchomi Twój skrypt dokładnie tak:

```bash
uv run predict --input <DIR_Z_OBRAZAMI> --annotations test_images.json --output predictions.json
```

**WAŻNE:** Predykcje generuj na zdjęciach z `test_images.json` — to jest zbiór testowy
na którym odbywa się ewaluacja. Plik zawiera listę zdjęć i ich ID (bez anotacji).
Predykcje na innych zdjęciach zostaną odrzucone (`unknown image_id`).

Plik `predictions.json` musi być listą w formacie COCO:

```json
[
  {
    "image_id": 1,
    "category_id": 1,
    "bbox": [x, y, width, height],
    "score": 0.95
  }
]
```

- `bbox` w formacie `[x, y, w, h]` (lewy-górny róg + rozmiar)
- `score` w zakresie `(0, 1]`
- `image_id` i `category_id` zgodne z `taxonomy.json`

## Zgłaszanie wyników

1. Umieść `predictions.json` w katalogu `submissions/`
2. Commituj i pushuj — workflow automatycznie wyśle zgłoszenie
3. Wynik (mAP@0.5) pojawi się jako **commit status** na GitHubie

### Limity

- **5 zgłoszeń na godzinę**
- **30 zgłoszeń łącznie**
- Maksymalny rozmiar pliku: **50 MB**

## Ewaluacja finalna

Na koniec hackathonu oznacz swój najlepszy commit tagiem `final`:

```bash
git tag final
git push origin final
```

Jeśli zapomnisz — użyjemy Twojego ostatniego zgłoszenia z najlepszym wynikiem.

Ewaluacja finalna odbywa się na **zbiorze prywatnym** (innym niż publiczny leaderboard).

## Środowisko ewaluacji prywatnej

Twój kod zostanie uruchomiony w następującym środowisku:

| Parametr | Wartość |
|----------|---------|
| Python | 3.11 |
| CUDA | 12.x |
| GPU | NVIDIA T4 (16 GB VRAM) |
| Timeout | 30 minut (łącznie z pobieraniem wag) |
| Package manager | uv (`uv sync` z Twojego `uv.lock`) |

**WAŻNE:**
- `uv.lock` MUSI być w repo — bez niego ewaluacja się nie powiedzie
- Jeśli model pobiera wagi z sieci, czas pobierania wlicza się w 30-minutowy timeout
- Testuj lokalnie: `uv run predict --input data/ --output test.json`

## Trening na Hugging Face Jobs

Preferowany workflow dla Phase 3: trenuj model na prywatnym Hugging Face Jobs,
a ewaluację, generowanie `submissions/predictions.json` i submit wykonuj lokalnie.

Pełny runbook jest w `docs/huggingface-jobs-training.md`.

Wymagania prywatności:
- zdefiniuj `HF_DATASET_REPO` jako prywatne repo dataset/artifact, np. `<twoj_user>/<twoj_dataset>`
- wszystkie HF datasety/repozytoria muszą być prywatne
- nie uploaduj `submissions/predictions.json` na HF

Utwórz prywatne repo datasetu, jeśli jeszcze nie istnieje:

```bash
hf repo create $HF_DATASET_REPO --type dataset --private
```

Upload snapshotu kodu wykonaj przed każdym jobem, jeśli zmienił się kod treningowy:

```bash
hf upload $HF_DATASET_REPO src/ src/ --repo-type dataset --private
hf upload $HF_DATASET_REPO scripts/ scripts/ --repo-type dataset --private
hf upload $HF_DATASET_REPO predict.py predict.py --repo-type dataset --private
hf upload $HF_DATASET_REPO pyproject.toml pyproject.toml --repo-type dataset --private
hf upload $HF_DATASET_REPO uv.lock uv.lock --repo-type dataset --private
hf upload $HF_DATASET_REPO taxonomy.json taxonomy.json --repo-type dataset --private
hf upload $HF_DATASET_REPO download_data.sh download_data.sh --repo-type dataset --private
hf upload $HF_DATASET_REPO checksums.sha256 checksums.sha256 --repo-type dataset --private
hf upload $HF_DATASET_REPO test_images.json test_images.json --repo-type dataset --private
```

To ważne: HF Job uruchamia helper `scripts/hf_train_job.py`, a helper pobiera resztę kodu z prywatnego `$HF_DATASET_REPO`. Jeśli nie zrobisz uploadu po zmianie helpera, job będzie działał na starej wersji.

Upload danych wykonuj przez resumowalny large-folder uploader. Zwykłe `hf upload data/ ...`
może zakończyć się błędem `504 Gateway Time-out` przy dużej liczbie plików.

```bash
hf upload-large-folder $HF_DATASET_REPO . \
  --repo-type dataset \
  --private \
  --include "data/**" \
  --exclude "**/.DS_Store" \
  --exclude "**/__MACOSX/**" \
  --num-workers 8
```

Startowy job treningowy:

```bash
hf jobs uv run scripts/hf_train_job.py \
  --flavor t4-small \
  --secrets HF_TOKEN \
  --env HF_DATASET_REPO=$HF_DATASET_REPO \
  --timeout 4h \
  -d -- \
  --data-source auto \
  --run-name yolov8n-hf-phase3 \
  --model yolov8n.pt \
  --epochs 30 \
  --imgsz 640 \
  --batch 16 \
  --device 0 \
  --torch-index-url https://download.pytorch.org/whl/cu128 \
  --seed 42
```

Fine-tune DPR-only ze świetnego modelu mieszanego/hierarchicznego:

```bash
hf upload $HF_DATASET_REPO \
  runs/train/hierarchical_e30/weights/best.pt \
  data/weights/hierarchical_e30_best.pt \
  --repo-type dataset \
  --private

hf jobs uv run scripts/hf_train_job.py \
  --flavor a100-large \
  --secrets HF_TOKEN \
  --env HF_DATASET_REPO=$HF_DATASET_REPO \
  --timeout 4h \
  -d -- \
  --data-source hf-dataset \
  --run-name hierarchical_e30-dpr-ft-e15 \
  --model data/weights/hierarchical_e30_best.pt \
  --epochs 15 \
  --imgsz 1024 \
  --batch 0.8 \
  --device 0 \
  --yolo-output data/yolo-dpr-ft \
  --include-source DPR_MIR_3963_QUALITY_EVALUATION_09072025 \
  --train-ratio 0.85 \
  --patience 8 \
  --seed 42
```

Helper po `uv sync` wymusza koła PyTorch CUDA 12.8, żeby nie użyć przypadkiem CUDA 13 wheeli niezgodnych ze sterownikiem HF. Potem sprawdza CUDA przed treningiem i domyślnie przerywa job, jeśli GPU nie jest widoczne. Po przygotowaniu datasetu uruchamia też preflight labeli YOLO i uploaduje artefakty z faktycznego `save_dir` Ultralytics. `--allow-cpu` używaj tylko do debugowania.

W `hf jobs stats` patrz głównie na `GPU UTIL %`, nie na `GPU MEM %`. Jeśli `GPU UTIL %` jest wysokie (np. `85-100%`), trening faktycznie używa GPU. Niskie `GPU MEM %` oznacza tylko, że model/batch/imgsz nie wypełniają VRAM. Żeby zwiększyć throughput albo wykorzystanie VRAM, zwiększ `--batch` (np. `24`, `32`) albo użyj `--batch 0.8` dla memory-targeted autobatch.

## Trening w Google Colab

Nie masz GPU? Trenuj w Google Colab na T4. Aktualny notebook E2E to
`notebooks/03_finetune_evaluate_colab.ipynb` i używa tych samych komend CLI co repo:
`prepare-yolo-dataset`, `train-detector`, `evaluate-detector` i `predict`.

Repo jest prywatne, więc najpierw sklonuj je ręcznie w Colabie. Najprostsza ścieżka:

1. W GitHub utwórz fine-grained personal access token z dostępem do tego repo.
2. W Colab wejdź w Secrets i dodaj sekret `GITHUB_TOKEN`.
3. W pierwszej komórce roboczej Colaba uruchom:

```python
from google.colab import userdata
from pathlib import Path
import os
import subprocess

repo_dir = Path("/content/team-15-detector")
token = userdata.get("GITHUB_TOKEN")
github_repo = "hackology-2026/team-15-detector"
branch = "yolo-finetuning"
clean_repo_url = f"https://github.com/{github_repo}.git"
askpass_path = Path("/tmp/git-askpass-token.sh")
askpass_path.write_text(
    '#!/bin/sh\n'
    'case "$1" in\n'
    '  *Username*) printf "%s\\n" x-access-token ;;\n'
    '  *Password*) printf "%s\\n" "$GITHUB_TOKEN" ;;\n'
    '  *) printf "\\n" ;;\n'
    'esac\n',
    encoding="utf-8",
)
askpass_path.chmod(0o700)
git_env = os.environ.copy()
git_env.update({"GIT_ASKPASS": str(askpass_path), "GIT_TERMINAL_PROMPT": "0"})
if token:
    git_env["GITHUB_TOKEN"] = token

def run_git(args, cwd=None):
    result = subprocess.run(
        ["git", *args],
        cwd=cwd,
        env=git_env,
        text=True,
        capture_output=True,
    )
    if result.returncode != 0:
        raise RuntimeError(
            f"git {' '.join(args)} failed with exit {result.returncode}\n"
            f"stdout:\n{result.stdout}\n"
            f"stderr:\n{result.stderr}"
        )
    return result

if not token:
    raise RuntimeError("Clone the private repo manually or add a Colab secret named GITHUB_TOKEN")

# Preflight: separates auth errors from a missing branch before clone/fetch.
run_git(["ls-remote", "--exit-code", "--heads", clean_repo_url, branch])

if repo_dir.exists():
    os.chdir(repo_dir)
    run_git(["remote", "set-url", "origin", clean_repo_url])
    run_git(["fetch", "origin", branch])
    run_git(["checkout", "-B", branch, f"origin/{branch}"])
else:
    run_git(["clone", "--branch", branch, clean_repo_url, str(repo_dir)])
    os.chdir(repo_dir)

run_git(["remote", "set-url", "origin", clean_repo_url])
print("cwd:", Path.cwd())
print("branch:", subprocess.check_output(["git", "branch", "--show-current"], text=True).strip())
print(run_git(["status", "--short"]).stdout)
```

Nie wpisuj tokena bezpośrednio w notebooku i nie commituj notebooka z tokenem. Snippet używa `GIT_ASKPASS`, więc token nie pojawia się w komendzie `git clone` ani w `.git/config`.

Jeśli clone/fetch kończy się statusem `128`, najczęstsze przyczyny to: token wygasł, token nie ma dostępu do prywatnego repo, fine-grained token nie obejmuje `hackology-2026/team-15-detector`, brak uprawnień `Contents: Read`, organizacja wymaga SSO authorization dla tokena, albo branch `yolo-finetuning` nie istnieje na origin.

### E2E uruchomienie notebooka

1. Otwórz `notebooks/03_finetune_evaluate_colab.ipynb` w Colabie.
2. Ustaw runtime: Runtime → Change runtime type → T4 GPU.
3. Uruchom sekcję GPU check i potwierdź, że `torch.cuda.is_available()` zwraca `True`.
4. W sekcji clone/update użyj ręcznego klonowania powyżej, jeśli automatyczny clone nie ma dostępu do prywatnego repo.
5. Uruchom `uv sync` z notebooka.
6. Uruchom `download_data.sh`; po nim powinny istnieć `data/train/` i `data/public_test/`.
7. Uruchom przygotowanie YOLO splitu; oczekiwany output dla obecnych danych to około `3319` train images, `585` val images i `369` categories.
8. Uruchom trening. Pierwszy eksperyment: `yolov8n.pt`, `epochs=30`, `imgsz=640`, `batch=16`, `device=auto`.
9. Uruchom ewaluację lokalną; metryka do porównania z celem konkursu to `map50` w `runs/val/<run-name>-val/eval_metadata.json`.
10. Jeśli walidacja wygląda sensownie, wygeneruj `submissions/predictions.json` na `data/public_test/images/`.
11. Uruchom walidację JSON w notebooku i sprawdź, że plik ma mniej niż 50 MB.
12. Commituj `submissions/predictions.json` tylko jeśli chcesz wykorzystać limit zgłoszeń leaderboardu.

## Dane

Po uruchomieniu `./download_data.sh` w katalogu `data/` znajdziesz:
- Obrazy do detekcji
- Anotacje treningowe (format COCO)
- `taxonomy.json` — mapowanie kategorii

### Jak rozpoznać dane syntetyczne

Zbiór treningowy w `data/train/` zawiera obrazy pochodzące z różnych źródeł.
Nie są one rozdzielone do osobnego katalogu `data/synthetic/`.

Rozróżnienie jest zapisane w metadanych COCO w pliku `data/train/annotations.json`,
w polu `source_dataset` dla każdego obrazu:

- `SIDG_TRAIN` — obrazy syntetyczne
- `SIDG_SYNTH_TRAIN` — obrazy syntetyczne

Przykład rekordu w `images`:

```json
{
  "id": 3427,
  "file_name": "image.9d843c17-7a14-4516-8699-f97e07629142.rgb_b97c2f79ae52a723322dbbd41012a442.jpg",
  "width": 1080,
  "height": 1920,
  "source_dataset": "SIDG_SYNTH_TRAIN"
}
```

Jeśli chcesz trenować tylko na części danych albo porównać wyniki dla różnych źródeł,
filtruj obrazy po `images[*].source_dataset` i jawnie dokumentuj przyjęty podział w README.

Sprawdź notebook `notebooks/01_exploration.ipynb` żeby zapoznać się z danymi.

## Leaderboard

Aktualny ranking: https://hackology-2026.github.io/eval-runner/

Auto-refresh co 60 sekund. Żeby zobaczyć wynik swoje ostatniego zgłoszenia, poczekaj ~10 sekund na refresh'a i sprawdź swoje miejsce na liście.

## Regulamin

1. Każda drużyna pracuje na swoim prywatnym repo
2. Zabronione jest kopiowanie rozwiązań innych drużyn
3. Dozwolone są pretrenowane modele (np. z ultralytics, torchvision)
4. `uv.lock` musi być w repo
5. `predict.py` musi implementować wymagany interfejs CLI
6. Deadline jest egzekwowany automatycznie — zgłoszenia po terminie będą odrzucone
