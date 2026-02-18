# Conclusiones v2 – Modelos de Predicción de Regímenes (Gaussian Regimes)

## 1. Objetivo de la versión v2
La versión v2 buscó evaluar la capacidad predictiva de modelos ML para:
- **(a) Clasificar el régimen futuro exacto (`regime_next`, 0–5)** → problema multiclase.
- **(b) Detectar si habrá un cambio de régimen o no (`change_next`)** → problema binario.

El dataset utilizado proviene del pipeline Gaussian Regimes v2, incorporando:
- variables macro semanales,
- régimen actual,
- derivados simples,
- y etiquetas generadas automáticamente por el modelo GMM.

---

## 2. Resultados – Multiclase (`regime_next`)
### Resumen
El rendimiento fue muy bajo en todos los modelos (LR, RF, XGBoost):
- **Accuracy ≈ 0.14–0.15** (peor que el azar: 1/6 ≈ 0.17).
- Matrices de confusión sesgadas.
- Varias clases con **precision = recall = 0.0**.

### Interpretación
- Las features actuales **no contienen suficiente información** para anticipar el régimen exacto una semana adelante.
- Esto no es un problema de tuning sino **limitación estructural del target**.

### Conclusión multiclase
**Los modelos multiclase v2 NO son operativos ni útiles.**

---

## 3. Resultados – Binario (`change_next`)
### Resumen
- La clase “hay cambio” ≈ **2 %** → altísimo desbalance.
- Aun así, RF obtiene:
  - **Accuracy ≈ 0.987**
  - **Average Precision ≈ 0.35**
  - Señal informativa real.
  - Importancias macroeconómicamente coherentes (VIX, balance sheet, M2, curva 10y–2y).

### Interpretación
El modelo sí detecta patrones previos a cambios de régimen.
Sirve para:
- filtro de riesgo,
- evitar operar en semanas inestables,
- identificar transición inminente.

### Conclusión binario
**El modelo binario de v2 sí aporta valor y debe mantenerse.**

---

## 4. Conclusión general v2
- **Multiclase → descartar.**
- **Binario → mantener y refinar.**
- Pipeline correcto; la limitación es informativa, no técnica.

---

## 5. Próximos pasos hacia v3
1. Ampliar horizonte a 4 semanas.
2. Agregar features de dinámica de regímenes:
   - duración,
   - prob soft,
   - entropía,
   - distancia Mahalanobis.
3. Incorporar features de mercado de alta frecuencia:
   - spreads crédito,
   - VIX term structure.
4. Testear modelos secuenciales (LSTM liviano).
5. Rebalanceo para el binario.

---

Fin del documento.