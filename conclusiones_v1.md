# 📘 Conclusión del Proyecto RegimeFlow v1

## 1. Objetivo del proyecto
RegimeFlow v1 tuvo como propósito construir un pipeline completo para:

- Descargar y preparar datos macroeconómicos + S&P500  
- Generar un dataset semanal consolidado  
- Identificar regímenes de mercado mediante clustering  
- Caracterizar esos regímenes estadísticamente  
- Crear datasets supervisados  
- Evaluar la capacidad predictiva del sistema para:
  - Predecir el régimen futuro  
  - Anticipar cambios de régimen  

---

## 2. Hallazgos clave

### **2.1. Los regímenes detectados son consistentes y económicamente interpretables**
El clustering (KMeans) identificó **4 regímenes** estables y coherentes con períodos macro reales:

- Expansión prolongada  
- Choques de volatilidad  
- Etapas inflacionarias  
- Períodos de ajuste o fragilidad  

---

### **2.2. Alta persistencia de los regímenes**
- El mercado **permanece en el mismo régimen ~98.7% del tiempo**.  
- Los cambios de régimen son **eventos extremadamente raros (<2%)**.

Esto implica:

> **Un baseline simple de “mañana = hoy” supera a cualquier modelo supervisado estándar.**

---

### **2.3. Modelos supervisados para predecir el régimen_next**
Modelos evaluados:
- Logistic Regression  
- Random Forest  
- XGBoost  

**Resultado:**  
Ninguno supera al baseline. Las clases minoritarias son imposibles de predecir con datos semanales.

---

### **2.4. Predicción binaria de cambios de régimen**
Variable `change_next`:  
- 0 = no cambia  
- 1 = cambia  

Distribución real: **98.7% vs 1.3%**

Ningún modelo detecta la clase 1.  
La curva Precision–Recall confirma la ausencia de señal predictiva.

---

## 3. Conclusión general

RegimeFlow v1:

✔️ Describe bien los regímenes  
❌ No predice regímenes futuros  
❌ No anticipa cambios  

> **v1 sirve para ENTENDER el mercado, no para PREDECIR cambios semanales.**

---

## 4. Próximos pasos (v2)

### **4.1. Cambiar horizonte**
- Predecir 4–8 semanas adelante.  
- Evaluar señales mensuales.

### **4.2. Más series macro**
- PMI, ISM, NFIB  
- Spreads de crédito  
- MOVE, breakevens  

### **4.3. Mejor clustering**
- HMM  
- GMM  
- HDBSCAN  
- Change-point detection  

### **4.4. Modelos para eventos raros**
- Focal loss  
- SMOTE  
- scale_pos_weight  

### **4.5. Features globales**
- DXY, oro, petróleo  
- MSCI EM  
- Índices de liquidez crypto  

---

## 5. Cierre
RegimeFlow v1 construye una **base sólida**.  
RegimeFlow v2 debe enfocarse en **transiciones de mediano plazo**, no en 1 semana.