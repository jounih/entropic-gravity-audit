# Ghost Instabilities, Lorentzian Krein Obstructions, Unstable de Sitter Saddles, and Perturbed Black Holes in Logarithmic Entropic Gravity

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24953103.svg)](https://doi.org/10.5281/zenodo.24953103)

Standalone preprint, figure generation script, and self-contained numerical/symbolic verification suite auditing logarithmic relative-entropy gravity.

- **Preprint PDF:** [`main.pdf`](main.pdf)
- **Zenodo Archive (v1.0.0):** [10.5281/zenodo.24953103](https://zenodo.org/records/24953103) (Concept DOI: `10.5281/zenodo.24953102`)

## Reproducibility

Run the standalone verification check:

```bash
python3 -B -W error verify_entropic_gravity_audit.py
```

To rebuild the PDF from LaTeX source:

```bash
pdflatex main && bibtex main && pdflatex main && pdflatex main
```

## License

Code and scripts are released under the [MIT License](LICENSE). The manuscript (`main.tex`, `main.pdf`) is distributed under CC-BY-4.0 (matching the Zenodo record).
