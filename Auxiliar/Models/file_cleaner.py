"""
Normalises the image file names written inside the .txt and .yaml files of a
trained run: ASCII, lowercase, spaces to underscores, only [a-z0-9_.-] kept.
Only the last path component after the project folder name is changed; the
folders are left as they are.

Usage examples
--------------
# Clean the file names inside every .txt/.yaml of the run set in __main__
python Auxiliar/Models/file_cleaner.py

Notes
-----
- There are no command-line flags: the run is hard-coded as `training_id` in
  the __main__ block (currently "no_aug_1"); edit it before running. The run
  folder is resolved with Trainings/model_store.py (run_dir), i.e.
  Trained_models/<group>/<run>/.
- Files are rewritten in place (UTF-8) and only when a line changes; only lines
  that contain the project folder name are touched.
"""

import re
import sys
import unicodedata
from pathlib import Path

def clean_name(text):
    """
    Cleans a single file name.
    Keeps the hyphen (-) for your IDs.
    """
    if not text:
        return text
        
    # 1. Remove accents and normalize characters
    text = unicodedata.normalize('NFKD', text).encode('ascii', 'ignore').decode('utf-8')
    
    # 2. Convert everything to lowercase
    text = text.lower()
    
    # 3. Replace ONLY spaces with underscores
    text = re.sub(r'\s+', '_', text)
    
    # 4. Remove everything that is NOT a-z, 0-9, underscore, dot, or hyphen (\-)
    text = re.sub(r'[^a-z0-9_\.\-]', '', text)
    
    # 5. Prevent multiple underscores
    text = re.sub(r'_+', '_', text)
    
    return text

def clean_internal_file_paths(target_directory, project_name="Tiny_Machine_Learning_For_Aereal_Ship_Detecion"):
    """
    Reads .txt and .yaml files and cleans ONLY the file names written inside them,
    leaving the folder structures (like 'Dataset') exactly as they are.
    """
    target_folder = Path(target_directory)
    if not target_folder.exists():
        print(f"Error: Directory '{target_directory}' does not exist.")
        return

    modified_files_count = 0

    for file_path in target_folder.rglob('*'):
        if file_path.suffix in ['.txt', '.yaml']:
            with file_path.open('r', encoding='utf-8') as f:
                lines = f.readlines()
            
            new_lines = []
            file_was_modified = False
            
            for line in lines:
                if project_name in line:
                    start_index = line.find(project_name)
                    
                    # Everything before AND including the project name
                    prefix = line[:start_index + len(project_name)]
                    
                    # The rest of the path that points to the dataset
                    path_remainder = line[start_index + len(project_name):]
                    
                    has_newline = path_remainder.endswith('\n')
                    if has_newline:
                        path_remainder = path_remainder[:-1]
                        
                    # Split the path by slashes
                    path_parts = path_remainder.replace('\\', '/').split('/')
                    
                    # >>> THIS IS THE KEY CHANGE <<<
                    # We ONLY clean the very last part (the file name itself).
                    # We leave all directories (path_parts[:-1]) completely untouched.
                    if len(path_parts) > 0:
                        file_name = path_parts[-1]
                        path_parts[-1] = clean_name(file_name)
                    
                    # Rejoin the path with forward slashes
                    cleaned_path_remainder = '/'.join(path_parts)
                    
                    if has_newline:
                        cleaned_path_remainder += '\n'
                        
                    new_line = prefix + cleaned_path_remainder
                    
                    if new_line != line:
                        file_was_modified = True
                        
                    new_lines.append(new_line)
                else:
                    new_lines.append(line)
                    
            if file_was_modified:
                with file_path.open('w', encoding='utf-8') as f:
                    f.writelines(new_lines)
                modified_files_count += 1
                print(f"Cleaned file names inside: {file_path.name}")
                
    print(f"\nDone. Cleaned paths inside {modified_files_count} files.")

if __name__ == "__main__":
    training_id = "no_aug_1"
    
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "Trainings"))
    import model_store as ms
    training_folder = ms.run_dir(training_id).as_posix()
    
    # Run the cleaner
    clean_internal_file_paths(target_directory=training_folder)