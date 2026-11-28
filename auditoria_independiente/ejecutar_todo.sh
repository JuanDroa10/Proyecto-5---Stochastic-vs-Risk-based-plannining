#!/bin/zsh
# Ejecuta toda la auditoria independiente. Requiere python3 con numpy, scipy,
# matplotlib, pillow, y pdftoppm (poppler). Ejecutar desde esta carpeta.
set -e
cd "$(dirname "$0")"
PDF="../Why risk analysis outperforms probabilistic choice as the effective decision support paradigm for power system planning.pdf"
export PYTHONWARNINGS="ignore::RuntimeWarning"
for s in 01_recalculo_exacto_y_areas 02_riesgo_PC_vs_RA 03_fig6_familias_no_lineales; do
  echo "===== $s"; python3 $s.py; done
echo "===== 04 (renderiza paginas 5 y 6 del articulo)"; python3 04_superposicion_fig4_fig6_fig7.py "$PDF"
for s in 05_superposicion_fig5_fig8 06_fig6_LP_regret_convexo 07_fig6_LP_robustez 08_robustez_ruido_costos 09_progresion_Lp_compromiso; do
  echo "===== $s"; python3 $s.py; done
