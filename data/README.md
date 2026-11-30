# data/

Not committed to git. After `scripts/download_data.sh` (or copying the files yourself) this folder holds:

- `raw/` – one pipe-separated `.psv` file per ICU stay from the PhysioNet/CinC Challenge 2019
  training set (`p0xxxxx` = hospital A, Beth Israel Deaconess; `p1xxxxx` = hospital B, Emory).
- `sepsis_hospital.db` – the SQLite warehouse built by `src/seed_db.py`.
