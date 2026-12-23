import kagglehub
import os

dataset_path = "./dataset/PokemonDB Dataset/pokemon_db_dataset_unpacked"

os.makedirs(dataset_path, exist_ok=True)
path = kagglehub.dataset_download("divyanshusingh369/complete-pokemon-library-32k-images-and-csv", output_dir=dataset_path)

print("Path to dataset files:", path)