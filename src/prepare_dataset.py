import os
import shutil

def unpack_subfolders(root_folder: str, output_dir: str):

    root_folder = os.path.join(os.getcwd(), root_folder)
    output_dir = os.path.join(os.getcwd(), output_dir, "data")

    os.makedirs(output_dir, exist_ok=True)

    for (root, dirs, file) in os.walk(root_folder):
        for f in file:
            if ".png" in f:

                src_file_path = f"{root}\\{f}"
                new_file_name = f"{root.split(root_folder)[1].replace("\\", "_").replace(" ", "_").replace(",", "_")[1:]}_{f}".lower()
                output_path = os.path.join(output_dir, new_file_name)

                shutil.copy2(src_file_path, output_path)


    

unpack_subfolders(root_folder="./dataset/PokemonDB Dataset/Pokemon Dataset/Pokemon Dataset", output_dir="./dataset/pokemon_db_dataset_unpacked")