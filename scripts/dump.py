import os
import json
import fnmatch
import logging
from pathlib import Path
from typing import List, Set, Dict, Tuple, Any, Optional
import datetime


# --- CONFIGURATION DU LOGGING ---
# Met en place un logger simple qui affiche les messages dans la console.
# Changez le level à logging.INFO pour voir moins de détails.
logging.basicConfig(level=logging.DEBUG, format='[%(levelname)s] %(message)s')


# --- Configuration par défaut ---
DEFAULT_EXCLUDED_DIRS: Set[str] = {
    "__pycache__", ".git", "venv", ".vscode", "node_modules", "notebooks/", "dataset/",
    "report/", "src/models", "env"
}

# ### CORRIGÉ ET ROBUSTE ###
# Les motifs utilisent des wildcards (*) et sont en minuscules.
# "*.doc" signifie "tout ce qui se termine par .doc".
DEFAULT_EXCLUDED_FILES: Set[str] = {
    ".ds_store",
    "*.idx",
    "*.doc",
    "*.docx",
    "*.pkl",
    "*.pdf",
    "*.joblib"
}

DEFAULT_PROCESS_EXTENSIONS: Tuple[str, ...] = (".py", ".yml", ".sh")

FILE_TYPE_MAPPING: Dict[str, str] = {
    ".py": "Python", ".ipynb": "Notebook", ".md": "Markdown",
    ".toml": "TOML", ".json": "JSON", ".html.j2": "Jinja2 Template",
    ".j2": "Jinja2 Template",
}
# --- Fin de la Configuration ---

TREE_BRANCH = "├── "
TREE_LAST_BRANCH = "└── "
TREE_CONTINUE = "│   "
TREE_EMPTY = "    "


def _is_excluded(
    path: Path,
    excluded_dirs: Set[str],
    excluded_files: Set[str],
    script_to_ignore: Optional[Path],
    output_to_ignore: Optional[Path],
    start_path: Path,
) -> bool:
    """Vérifie si un chemin doit être exclu, avec des logs détaillés."""
    if script_to_ignore and path == script_to_ignore:
        logging.debug(f"Exclusion (script) : {path.name}")
        return True
    if output_to_ignore and path == output_to_ignore:
        logging.debug(f"Exclusion (output) : {path.name}")
        return True

    logging.debug(f"Vérification d'exclusion pour : '{path}'")

    try:
        relative_path_str = str(path.relative_to(start_path)).replace('\\', '/')
    except ValueError:
        relative_path_str = ""

    name = path.name
    name_lower = name.lower()
    
    if path.is_dir():
        # Règle spéciale pour les répertoires commençant par un point
        if name.startswith('.'):
            logging.info(f"  -> EXCLU (Répertoire caché) : {name}")
            return True
            
        # --- LOGIQUE AMÉLIORÉE ---
        # Pour chaque motif, on vérifie s'il correspond SOIT au nom du dossier,
        # SOIT à son chemin relatif.
        for pattern in excluded_dirs:
            clean_pattern = pattern.strip('/').lower()

            # 1. Comparaison avec le NOM simple (pour "__pycache__", "venv", etc.)
            if fnmatch.fnmatch(name_lower, clean_pattern):
                logging.info(f"  -> EXCLU (Motif de nom '{pattern}') : {name}")
                return True

            # 2. Comparaison avec le CHEMIN RELATIF (pour "src/doc_agent/generation", etc.)
            # On vérifie que le chemin relatif n'est pas vide pour éviter les faux positifs à la racine.
            if relative_path_str and fnmatch.fnmatch(relative_path_str.lower(), clean_pattern):
                logging.info(f"  -> EXCLU (Motif de chemin '{pattern}') : {relative_path_str}")
                return True
                
    else:  # C'est un fichier
        for pattern in excluded_files:
            # La logique pour les fichiers est déjà correcte
            if fnmatch.fnmatch(name_lower, pattern):
                logging.info(f"  -> EXCLU (Motif de fichier '{pattern}') : {name}")
                return True
    
    display_path = relative_path_str if relative_path_str else name
    logging.debug(f"  -> INCLUS : {display_path}")
    return False


def _build_tree_recursive(
    current_path: Path,
    parent_prefix: str,
    is_last_parent_level: bool,
    structure_lines_collector: List[str],
    files_to_process_collector: List[Dict[str, Any]],
    start_path_for_relative: Path,
    excluded_dirs: Set[str],
    excluded_files: Set[str],
    process_extensions: Tuple[str, ...],
    script_to_ignore: Optional[Path],
    output_to_ignore: Optional[Path],
):
    """Fonction récursive pour construire l'arborescence et collecter les fichiers."""
    try:
        # --- APPEL CORRIGÉ ---
        entries = sorted(
            [p for p in current_path.iterdir() if not _is_excluded(p.resolve(), excluded_dirs, excluded_files, script_to_ignore, output_to_ignore, start_path_for_relative)],
            key=lambda p: (p.is_file(), p.name.lower())
        )
    except (PermissionError, FileNotFoundError) as e:
        structure_lines_collector.append(f"{parent_prefix}{TREE_LAST_BRANCH}[Erreur d'accès à {current_path.name}: {e}]")
        return

    # Le reste de la fonction est identique
    for i, entry in enumerate(entries):
        is_last_entry = (i == len(entries) - 1)
        connector = TREE_LAST_BRANCH if is_last_entry else TREE_BRANCH
        display_name = entry.name

        if entry.is_dir():
            structure_lines_collector.append(f"{parent_prefix}{connector}{display_name}/")
            new_parent_prefix = parent_prefix + (TREE_EMPTY if is_last_entry else TREE_CONTINUE)
            _build_tree_recursive(
                entry, new_parent_prefix, is_last_entry,
                structure_lines_collector, files_to_process_collector,
                start_path_for_relative, excluded_dirs, excluded_files,
                process_extensions, script_to_ignore, output_to_ignore
            )
        else:
            structure_lines_collector.append(f"{parent_prefix}{connector}{display_name}")
            if any(display_name.endswith(ext) for ext in process_extensions):
                logging.debug(f"Fichier '{display_name}' marqué pour traitement de contenu.")
                file_type = "Inconnu"
                for ext, f_type in FILE_TYPE_MAPPING.items():
                    if display_name.endswith(ext):
                        file_type = f_type
                        break
                
                files_to_process_collector.append({
                    "path": entry.resolve(),
                    "name": display_name,
                    "type": file_type,
                    "relative_path": entry.resolve().relative_to(start_path_for_relative)
                })

def generate_repo_scan_report(
    start_path_str: str = ".",
    output_file_str: str = "repo_scan_report.txt",
    excluded_dirs_override: Optional[Set[str]] = None,
    excluded_files_override: Optional[Set[str]] = None,
    process_extensions_override: Optional[Tuple[str, ...]] = None,
) -> None:
    """Fonction principale qui génère le rapport."""
    start_path = Path(start_path_str).resolve()
    output_file_path = Path(output_file_str).resolve()
    
    try:
        script_path = Path(__file__).resolve()
    except NameError:
        script_path = None

    excluded_dirs = excluded_dirs_override if excluded_dirs_override is not None else DEFAULT_EXCLUDED_DIRS
    excluded_files = excluded_files_override if excluded_files_override is not None else DEFAULT_EXCLUDED_FILES
    process_extensions = process_extensions_override if process_extensions_override is not None else DEFAULT_PROCESS_EXTENSIONS
    
    logging.info("--- DÉBUT DE L'ANALYSE ---")
    logging.info(f"Répertoire racine : {start_path}")
    logging.info(f"Fichier de sortie : {output_file_path}")
    logging.info(f"Exclusion répertoires : {excluded_dirs}")
    logging.info(f"Exclusion fichiers (motifs) : {excluded_files}")
    logging.info(f"Traitement extensions : {process_extensions}")
    logging.info("-" * 20)

    structure_lines: List[str] = []
    content_items: List[Dict[str, Any]] = []

    structure_lines.append(f"{start_path.name}/")

    # Note: la logique de filtrage a été déplacée dans la boucle de _build_tree_recursive pour la clarté
    _build_tree_recursive(
        start_path, "", True,
        structure_lines, content_items, start_path,
        excluded_dirs, excluded_files, process_extensions,
        script_path, output_file_path
    )
    
    # ... (le reste du script pour écrire le fichier est identique et correct) ...
    # Le code ci-dessous est inchangé car il est correct.
    counts: Dict[str, int] = {}
    for item in content_items:
        counts[item['type']] = counts.get(item['type'], 0) + 1

    with open(output_file_path, "w", encoding="utf-8") as out_f:
        out_f.write("=" * 80 + "\n")
        out_f.write(f"Analyse du Dépôt : {start_path.name}\n")
        out_f.write(f"Chemin Absolu : {start_path}\n")
        if script_path:
             out_f.write(f"Généré par : {script_path.name}\n")
        out_f.write(f"Fichier de Sortie : {output_file_path.name}\n")
        out_f.write(f"Date de l'analyse : {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        out_f.write("=" * 80 + "\n\n")

        out_f.write("Structure du Dépôt :\n")
        out_f.write("-" * 80 + "\n")
        for line in structure_lines:
            out_f.write(line + "\n")
        out_f.write("\n\n")

        out_f.write("Contenu des Fichiers Sélectionnés :\n")
        out_f.write("=" * 80 + "\n\n")

        if not content_items:
            out_f.write("Aucun fichier correspondant aux critères n'a été trouvé pour afficher le contenu.\n\n")

        content_items.sort(key=lambda x: x['relative_path'])

        for item in content_items:
            out_f.write(f"--- Fichier : {item['relative_path']} ({item['type']}) ---\n")
            try:
                if item['type'] == "Notebook":
                    with open(item['path'], "r", encoding="utf-8", errors='replace') as f_in:
                        notebook_json = json.load(f_in)
                    cells = notebook_json.get("cells", [])
                    for cell_idx, cell in enumerate(cells, start=1):
                        cell_type = cell.get("cell_type", "unknown")
                        cell_type_display = "Markdown" if cell_type == "markdown" else "Code" if cell_type == "code" else cell_type.capitalize()
                        out_f.write(f"\n>>> Cellule {cell_idx} [{cell_type_display}] :\n")
                        source = cell.get("source", [])
                        out_f.write("".join(source) if isinstance(source, list) else str(source))
                        out_f.write("\n")
                else:
                    with open(item['path'], "r", encoding="utf-8", errors='replace') as f_in:
                        out_f.write(f_in.read())
            except Exception as e:
                out_f.write(f"Erreur lors du traitement du fichier {item['path']} : {e}\n")
            finally:
                out_f.write("\n--- Fin du Fichier : " + str(item['relative_path']) + " ---\n")
                out_f.write("\n" + "=" * 40 + "\n\n")
        
        out_f.write("=" * 80 + "\n")
        out_f.write("Résumé de l'Analyse :\n")
        if not counts:
             out_f.write("  Aucun fichier n'a été traité.\n")
        else:
            type_to_ext_map: Dict[str, List[str]] = {}
            for ext, f_type in FILE_TYPE_MAPPING.items():
                if f_type not in type_to_ext_map:
                    type_to_ext_map[f_type] = []
                type_to_ext_map[f_type].append(ext)
            sorted_counts = sorted(counts.items())
            for file_type, count in sorted_counts:
                ext_str = ", ".join(type_to_ext_map.get(file_type, ["inconnu"]))
                out_f.write(f"  Nombre de fichiers {file_type} ({ext_str}) traités : {count}\n")
        out_f.write(f"  Nombre total d'éléments de contenu traités : {len(content_items)}\n")
        out_f.write("=" * 80 + "\n")

    print(f"\nAnalyse du dépôt terminée. Résultat écrit dans : {output_file_path}")
    print("Vérifiez les messages [INFO] et [DEBUG] dans la console pour voir le détail des exclusions.")


if __name__ == "__main__":
    # 1. Chemin de départ de l'analyse : ".." signifie "le répertoire parent".
    #    Puisque le script est dans 'scripts/', '..' pointe vers 'DID.SIMO/'.
    start_directory = ".."

    # 2. Fichier de sortie : "mon_analyse.txt" sera créé dans le répertoire
    #    courant où le script est exécuté, c'est-à-dire 'scripts/'.
    output_file = "mon_analyse5.txt"

    # 3. (RECOMMANDÉ) Exclure le dossier 'scripts' lui-même de l'arborescence.
    #    Cela évite que l'analyse ne décrive le dossier contenant le script
    #    et son rapport, ce qui rend le résultat plus propre.
    #    On récupère les exclusions par défaut et on y ajoute 'scripts'.
    dossiers_exclus = DEFAULT_EXCLUDED_DIRS.union({"scripts"})

    print(f"Lancement de l'analyse depuis le script situé dans : {Path.cwd()}")
    print(f"Analyse du répertoire : {Path(start_directory).resolve()}")
    print(f"Le rapport sera sauvegardé dans : {Path(output_file).resolve()}")
    print(f"Les répertoires suivants seront exclus : {dossiers_exclus}")

    generate_repo_scan_report(
        start_path_str=start_directory,
        output_file_str=output_file,
        excluded_dirs_override=dossiers_exclus,
        process_extensions_override=(".py",)
    )