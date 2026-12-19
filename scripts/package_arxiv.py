"""Build and package the preprint's local TeX dependencies for arXiv."""
import argparse
from pathlib import Path
import subprocess
import zipfile


def package(root, output):
    root = root.resolve()
    subprocess.run(['latexmk', '-pdf', '-interaction=nonstopmode',
                    '-halt-on-error', 'main.tex'], cwd=root, check=True)
    files = set()
    for line in (root / 'main.fls').read_text().splitlines():
        if not line.startswith('INPUT '):
            continue
        path = Path(line[6:])
        path = (root / path).resolve() if not path.is_absolute() else path.resolve()
        if not path.is_relative_to(root) or not path.is_file():
            continue
        if path.suffix.lower() in {'.tex', '.cls', '.sty', '.bbl', '.tfm', '.ttf',
                                  '.enc', '.map', '.pfb', '.vf', '.png', '.jpg', '.jpeg', '.pdf'}:
            if path != root / 'main.pdf':
                files.add(path)
    files.update([root / 'references.bib', root / 'assets/plainnat.bst'])
    for name in ['main.tex', 'main.bbl', 'fairmeta.cls', 'assets/optimistic.tfm',
                 'assets/Optimistic.ttf', 'assets/T1-WGL4.enc']:
        if root / name not in files:
            raise ValueError(f'Required dependency absent from build: {name}')
    output.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(output, 'w', compression=zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(files):
            archive.write(path, path.relative_to(root).as_posix())
    print(f'Packaged {len(files)} files into {output}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--paper-root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    package(args.paper_root, args.output.resolve())
