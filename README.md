# Reproduction code: Leslie-matrix analysis of Nigeria (WPP 2024)

Requirements: Python 3 with numpy, scipy, pandas, pyreadr.

1. Get the UN WPP 2024 data package:
   git clone --depth 1 https://github.com/PPgp/wpp2024.git
2. Extract the Nigeria series (country code 566) to CSV:
   mkdir -p data/ng
   python3 extract_ng.py wpp2024 data/ng
3. Main analysis (matrix, eigen-analysis, elasticities, scenarios, trajectory, LTRE, projection, momentum):
   mkdir -p out
   python3 leslie_nigeria.py data/ng out        # writes out/results.json and out/inputs_2023.csv
4. Extra analyses (matrix R0, NDHS 2023-24 fertility scenarios, Horiuchi line-integral decomposition):
   python3 extra_analyses.py data/ng out        # writes out/extra.json
