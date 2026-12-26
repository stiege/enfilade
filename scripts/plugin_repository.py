"""
Write plugins.xml, which lets QGIS install and update the plugin from an address.

  python3 scripts/plugin_repository.py dist/enfilade-0.3.0.zip https://example.com/folder

The second argument is where the zip will be downloaded from. Writes plugins.xml
next to the zip. In QGIS its address goes under Plugins → Manage and Install
Plugins → Settings → Plugin Repositories.
"""
import sys
import zipfile
from configparser import ConfigParser
from pathlib import Path
from xml.etree import ElementTree

# plugins.xml's name for each setting in the plugin's metadata.txt
FIELDS = {
    "description": "description", "about": "about", "version": "version", "homepage": "homepage",
    "qgis_minimum_version": "qgisMinimumVersion", "qgis_maximum_version": "qgisMaximumVersion",
    "author_name": "author", "tags": "tags", "category": "category", "tracker": "tracker",
    "repository": "repository", "experimental": "experimental", "deprecated": "deprecated",
}


def main():
    package, folder = Path(sys.argv[1]), sys.argv[2].rstrip("/")
    metadata = ConfigParser(interpolation=None)
    metadata.read_string(zipfile.ZipFile(package).read("enfilade/metadata.txt").decode("utf-8"))
    general = metadata["general"]

    root = ElementTree.Element("plugins")
    plugin = ElementTree.SubElement(root, "pyqgis_plugin", name=general["name"], version=general["version"])
    for tag, setting in FIELDS.items():
        ElementTree.SubElement(plugin, tag).text = general[setting]
    ElementTree.SubElement(plugin, "file_name").text = package.name
    ElementTree.SubElement(plugin, "download_url").text = f"{folder}/{package.name}"
    ElementTree.indent(root)
    out = package.with_name("plugins.xml")
    ElementTree.ElementTree(root).write(out, encoding="utf-8", xml_declaration=True)
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
