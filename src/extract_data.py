import pandas as pd
import kagglehub

path = kagglehub.dataset_download("sooryaprakash12/cleaned-indian-recipes-dataset")
df = pd.read_csv(f"{path}/Cleaned_Indian_Food_Dataset.csv")
df.to_csv('indian_recipes.csv')

# Documents → Chunking → Embedding → Vector DB Storage
