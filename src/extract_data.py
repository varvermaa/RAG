import pandas as pd
import kagglehub

from storage import local_path

path = kagglehub.dataset_download("sooryaprakash12/cleaned-indian-recipes-dataset")
df = pd.read_csv(f"{path}/Cleaned_Indian_Food_Dataset.csv")
df = df.drop(columns=["Cleaned-Ingredients"])  # it lost names like haldi, we use TranslatedIngredients
df.to_csv(local_path("raw_recipes"))
