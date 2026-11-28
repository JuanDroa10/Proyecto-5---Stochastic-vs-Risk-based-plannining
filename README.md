# Auditoría independiente — Proyecto 5 (Miranda & Proença, 1998)

Scripts de verificación escritos **sin reutilizar** el código de `validacion_articulo.py`,
para contrastar sus resultados y extender la validación. Ejecutar:

```bash
./ejecutar_todo.sh
```

Requiere `python3` con numpy, scipy, matplotlib y pillow, y `pdftoppm` (poppler).
La salida completa queda en `salida_auditoria.txt`.

| Script | Qué verifica | Resultado clave |
|---|---|---|
| 01 | Ideales, regrets, dominancia (aritmética exacta); regiones PC como polígonos exactos; áreas por centroides | Todo coincide con el proyecto (±0,1 pp). Áreas exactas PC: 28 = 15,48 %, 30 = 0,54 %, 31 = 67,41 %, 32 = 16,57 %. Estabilidad PC = RA: 50,87 % del área. |
| 02 | Afirmación «PC es más riesgosa», en todo el simplex | PC tiene mayor regret máximo sin ponderar en el 92 % de la zona de desacuerdo, pero en la zona donde RA elige 42, RA es mucho peor (96,3 frente a 34,5/39,1). |
| 03 | Familias de regret no lineal para la Fig. 6 | La ec. (3) literal nunca produce 42. `g(r) = r + (r−T)²` para `r ≥ T`, con T = 10–25, sí reproduce el conjunto de etiquetas de la Fig. 6. |
| 04, 05 | Superposición de fronteras calculadas (rojo) sobre las figuras escaneadas | Figs. 4, 5 y 7 coinciden geométricamente; la Fig. 8 coincide de forma aproximada. En la Fig. 5 encaja `‖w⊙r‖₂` y no `√(Σ w r²)`. |
| 06, 07 | LP: ¿existe una g creciente y convexa que reproduzca las regiones de la Fig. 6? | No (exactitud máxima 81 %), con tolerancias de digitalización de 1–2,5 %. El control con la Fig. 4 sí es factible. |
| 08 | Ruido en los costos (±0,05 a ±1) | 29 y 42 nunca son elegibles por PC (robusto). La exclusión de 33 depende de una diferencia de 0,2 (frágil). |
| 09 | Progresión L₁ → L∞ (conjunto de compromiso de Zeleny) | 4 → 5 → 6 → 7 soluciones; la región de 31 baja de 67 % a 34 %. |

Al ejecutar `ejecutar_todo.sh` se generan en esta carpeta las imágenes
`overlay_fig*.png` (fronteras calculadas en rojo sobre el escaneo del artículo), los
renders intermedios `pg-5.png` y `pg-6.png`, y `g_fit_fig6.npy`. No se guardan porque
se regeneran en cada ejecución.

Revise y pruebe estos scripts antes de incluirlos en el informe: son verificaciones
de apoyo, no código validado formalmente.
