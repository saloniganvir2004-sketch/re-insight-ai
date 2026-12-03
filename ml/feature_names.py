"""Exact 2,381-dimensional EMBER-2018 v2 feature names and group mappings."""

from __future__ import annotations

DATA_DIRECTORY_NAMES = [
    "EXPORT_TABLE",
    "IMPORT_TABLE",
    "RESOURCE_TABLE",
    "EXCEPTION_TABLE",
    "CERTIFICATE_TABLE",
    "BASE_RELOCATION_TABLE",
    "DEBUG",
    "ARCHITECTURE",
    "GLOBAL_PTR",
    "TLS_TABLE",
    "LOAD_CONFIG_TABLE",
    "BOUND_IMPORT",
    "IAT",
    "DELAY_IMPORT_DESCRIPTOR",
    "CLR_RUNTIME_HEADER",
]

EMBER_FEATURE_DIM = 2381


def get_ember_feature_names() -> list[str]:
    """Return ordered list of 2,381 human-readable EMBER-2018 v2 feature names."""
    names: list[str] = []

    # 1. ByteHistogram (256)
    names.extend([f"byte_hist_{i:03d}" for i in range(256)])

    # 2. ByteEntropyHistogram (256)
    for ent_bin in range(16):
        for byte_bin in range(16):
            names.append(f"byte_entropy_e{ent_bin:02d}_b{byte_bin:02d}")

    # 3. StringExtractor (104)
    names.extend(["strings_numstrings", "strings_avlength", "strings_printables"])
    names.extend([f"strings_char_dist_{i + 0x20:02x}" for i in range(96)])
    names.extend(
        [
            "strings_entropy",
            "strings_paths",
            "strings_urls",
            "strings_registry",
            "strings_mz_headers",
        ]
    )

    # 4. GeneralFileInfo (10)
    names.extend(
        [
            "general_file_size",
            "general_virtual_size",
            "general_has_debug",
            "general_export_count",
            "general_import_count",
            "general_has_relocations",
            "general_has_resources",
            "general_has_signature",
            "general_has_tls",
            "general_symbol_count",
        ]
    )

    # 5. HeaderFileInfo (62)
    names.append("header_coff_timestamp")
    names.extend([f"header_machine_hash_{i:02d}" for i in range(10)])
    names.extend([f"header_characteristics_hash_{i:02d}" for i in range(10)])
    names.extend([f"header_subsystem_hash_{i:02d}" for i in range(10)])
    names.extend([f"header_dll_characteristics_hash_{i:02d}" for i in range(10)])
    names.extend([f"header_magic_hash_{i:02d}" for i in range(10)])
    names.extend(
        [
            "header_major_image_version",
            "header_minor_image_version",
            "header_major_linker_version",
            "header_minor_linker_version",
            "header_major_os_version",
            "header_minor_os_version",
            "header_major_subsystem_version",
            "header_minor_subsystem_version",
            "header_sizeof_code",
            "header_sizeof_headers",
            "header_sizeof_heap_commit",
        ]
    )

    # 6. SectionInfo (255)
    names.extend(
        [
            "section_total_count",
            "section_zero_size_count",
            "section_empty_name_count",
            "section_rx_count",
            "section_w_count",
        ]
    )
    names.extend([f"section_size_hash_{i:02d}" for i in range(50)])
    names.extend([f"section_entropy_hash_{i:02d}" for i in range(50)])
    names.extend([f"section_vsize_hash_{i:02d}" for i in range(50)])
    names.extend([f"section_entry_name_hash_{i:02d}" for i in range(50)])
    names.extend([f"section_entry_props_hash_{i:02d}" for i in range(50)])

    # 7. ImportsInfo (1280)
    names.extend([f"imports_library_hash_{i:03d}" for i in range(256)])
    names.extend([f"imports_function_hash_{i:04d}" for i in range(1024)])

    # 8. ExportsInfo (128)
    names.extend([f"exports_hash_{i:03d}" for i in range(128)])

    # 9. DataDirectories (30)
    for dd_name in DATA_DIRECTORY_NAMES:
        names.append(f"datadir_{dd_name.lower()}_size")
        names.append(f"datadir_{dd_name.lower()}_rva")

    assert len(names) == EMBER_FEATURE_DIM, f"Expected {EMBER_FEATURE_DIM}, got {len(names)}"
    return names


def get_feature_group(feature_name: str) -> str:
    """Map an EMBER feature name to its high-level semantic group."""
    prefix = feature_name.split("_", 1)[0]
    mapping = {
        "byte": "Byte & Entropy Histograms",
        "strings": "String Statistics",
        "general": "General File Info",
        "header": "COFF/PE Header",
        "section": "Section Metadata",
        "imports": "Imported Libraries & APIs",
        "exports": "Exported Symbols",
        "datadir": "PE Data Directories",
    }
    return mapping.get(prefix, "Other")
