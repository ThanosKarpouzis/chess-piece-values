"""DuckDB settings shared by extract and counts (kept apart to avoid an import cycle)."""

DUCKDB_CONFIG = {
    "memory_limit": "6GB",
    "max_temp_directory_size": "3.5GB",
    "autoinstall_known_extensions": False,
    "autoload_known_extensions": False,
}
