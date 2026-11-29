"""Load the INDB calorie dataset and the class->INDB mapping into SQLite (ml/db/nutriscan.db)."""
import json, sqlite3, sys
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
XLSX = Path(sys.argv[1] if len(sys.argv) > 1 else Path.home() / "Downloads/ANUVAAD_INDB_Calorie_Dataset.xlsx")
DB = ROOT / "db" / "nutriscan.db"

indb = pd.read_excel(XLSX, sheet_name="INDB")
mapping = pd.read_csv(ROOT / "data" / "class_to_indb.csv", dtype=str).fillna("")
classes = json.load(open(ROOT / "data" / "class_names.json"))
assert set(mapping.class_name) == set(classes), "mapping must cover all 43 classes"
bad = set(mapping.food_code) - set(indb.food_code) - {""}
assert not bad, f"unknown INDB codes: {bad}"

DB.parent.mkdir(exist_ok=True)
if DB.exists(): DB.unlink()
con = sqlite3.connect(DB)
indb.to_sql("indb_foods", con, index=False)
mapping.to_sql("class_food_map", con, index=False)
con.execute("CREATE UNIQUE INDEX idx_indb_code ON indb_foods(food_code)")

# Data-quality flag: INDB rows with energy/fat/serving values that look implausible for the dish.
# Values are kept exactly as supplied in the dataset; this table only documents the concern.
flags = pd.DataFrame([
    ("chole_bhature", "ASC143", "793 kcal and 83 g fat per 100 g (pure oil is ~884 kcal); 146 g serving"),
    ("dum_aloo",      "ASC214", "682 kcal and 74 g fat per 100 g; 671 g 'bowl' serving"),
    ("pakode",        "ASC354", "674 kcal and 72 g fat per 100 g; 675 g 'plate' serving"),
    ("samosa",        "ASC361", "577 kcal and 59 g fat per 100 g"),
    ("gulab_jamun",   "ASC348", "586 kcal and 47 g fat per 100 g (average of two entries is 529)"),
    ("burger",        "ASC375", "520 kcal and 51 g fat per 100 g; 515 g serving"),
], columns=["class_name", "food_code", "concern"])
flags.to_sql("data_quality_flags", con, index=False)
con.execute("""
CREATE VIEW class_nutrition AS
SELECT m.class_name,
       GROUP_CONCAT(DISTINCT m.match_type)                                  AS match_type,
       COUNT(f.food_code)                                                   AS n_indb_entries,
       GROUP_CONCAT(f.food_name, ' | ')                                     AS indb_foods,
       AVG(f.energy_kcal) AS kcal_per_100g, AVG(f.protein_g) AS protein_g_per_100g,
       AVG(f.carb_g)      AS carb_g_per_100g, AVG(f.fat_g)   AS fat_g_per_100g,
       AVG(f.fibre_g)     AS fibre_g_per_100g,
       AVG(f.unit_serving_energy_kcal) AS kcal_per_serving,
       AVG(f.unit_serving_energy_kcal * 100.0 / NULLIF(f.energy_kcal, 0)) AS serving_g,
       MIN(f.servings_unit) AS serving_unit
FROM class_food_map m LEFT JOIN indb_foods f ON f.food_code = m.food_code
GROUP BY m.class_name""")
con.commit()
print(pd.read_sql("SELECT class_name, match_type, n_indb_entries n, ROUND(kcal_per_100g) kcal100, ROUND(protein_g_per_100g,1) prot, ROUND(carb_g_per_100g,1) carb, ROUND(fat_g_per_100g,1) fat, ROUND(serving_g) serv_g, serving_unit FROM class_nutrition ORDER BY class_name", con).to_string(index=False))
print(pd.read_sql("SELECT match_type, COUNT(*) n FROM class_nutrition GROUP BY match_type", con).to_string(index=False))
con.close()
