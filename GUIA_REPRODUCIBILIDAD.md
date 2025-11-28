# Guía de Reproducibilidad Completa
## Digital Twin Unit Cooler HVAC: De Datos Raw a Deployment

**Versión:** 1.0
**Fecha:** 24 de Noviembre, 2025
**Tiempo total estimado:** 30-60 minutos

---

## 🎯 Objetivo

Esta guía te permite reproducir **completamente** todos los experimentos y resultados del proyecto, desde datos raw hasta el deployment como FMU.

---

## 📋 Pre-requisitos

### Hardware Mínimo

- **CPU:** Intel i5 o equivalente
- **RAM:** 8 GB (16 GB recomendado)
- **Disco:** 5 GB libres
- **OS:** Windows 10/11, Linux, o macOS

### Software Requerido

- **Python:** 3.12+ (3.11 también funciona)
- **Git:** Para clonar repositorio
- **pip:** Package manager de Python

---

## 🚀 Instalación Paso a Paso

### Paso 1: Clonar Repositorio

```bash
# Clonar
git clone https://github.com/rferreiroag/Unit_Cooler_CIS.git

# Entrar al directorio
cd Unit_Cooler_CIS

# Verificar estructura
ls
```

**Tiempo:** 1-2 minutos

### Paso 2: Crear Entorno Virtual

```bash
# Crear entorno virtual
python -m venv venv

# Activar entorno
# En Windows:
venv\Scripts\activate

# En Linux/Mac:
source venv/bin/activate

# Verificar activación (debe mostrar (venv) en prompt)
```

**Tiempo:** 1 minuto

### Paso 3: Instalar Dependencias

```bash
# Actualizar pip
python -m pip install --upgrade pip

# Instalar dependencias
pip install -r requirements.txt

# Verificar instalación
python -c "import lightgbm, tensorflow, pandas; print('OK')"
```

**Tiempo:** 5-10 minutos (depende de internet)

**Posibles errores:**
- Si falla TensorFlow en Windows, intenta: `pip install tensorflow-cpu`
- Si falla LightGBM, intenta: `pip install lightgbm --no-binary lightgbm`

---

## 📊 Pipeline Completo de Reproducción

### Sprint 1: Preparación de Datos (5-10 min)

#### 1.1 Ejecutar Pipeline de Datos

```bash
python run_sprint1_pipeline_no_leakage.py
```

**¿Qué hace?**
1. Carga datos raw (`data/raw/datos_combinados_entrenamiento*.csv`)
2. Limpieza y preprocesamiento (100% retención)
3. Feature engineering (39 características de 20 sensores)
4. Split temporal (70/15/15)
5. Normalización (StandardScaler)
6. Guarda en `data/processed_no_leakage/`

**Archivos generados:**
```
data/processed_no_leakage/
├── X_train_scaled.npy    (39,347 × 39)
├── X_val_scaled.npy      (8,432 × 39)
├── X_test_scaled.npy     (8,432 × 39)
├── y_train_scaled.npy    (39,347 × 3)
├── y_val_scaled.npy      (8,432 × 3)
├── y_test_scaled.npy     (8,432 × 3)
├── X_train.csv
├── y_train.csv
├── scaler.pkl
└── metadata.json
```

**Verificación:**
```bash
python -c "import numpy as np; print('Train:', np.load('data/processed_no_leakage/X_train_scaled.npy').shape)"
# Debe mostrar: Train: (39347, 39)
```

#### 1.2 Verificar Features Sin Leakage

```bash
python -c "
import json
with open('data/processed_no_leakage/metadata.json') as f:
    meta = json.load(f)
print('Features:', meta['feature_names'])
print('Targets:', meta['target_names'])
# Verificar que targets NO estén en features
"
```

**Resultado esperado:**
- Features: 39 (20 sensores + 19 engineered)
- Targets: 3 (UCAOT, UCWOT, UCAF)
- ✅ Ningún target en features

---

### Sprint 2: Entrenamiento de Modelos

#### 2.1 LightGBM Baseline (30 segundos)

```bash
python train_model_no_leakage.py
```

**¿Qué hace?**
1. Carga datos procesados
2. Entrena 3 modelos LightGBM (uno por target)
3. Evalúa en validation y test sets
4. Guarda modelo y resultados

**Archivos generados:**
```
models/
└── lightgbm_model_no_leakage.pkl  (contiene 3 modelos)

results/
└── advanced_baseline_comparison.csv
```

**Resultados esperados (Test Set):**
- UCAOT: R² ≈ 0.99
- UCWOT: R² ≈ 0.99
- UCAF: R² ≈ 1.00

**Verificación:**
```bash
python -c "
import pickle
with open('models/lightgbm_model_no_leakage.pkl', 'rb') as f:
    data = pickle.load(f)
print('Modelos:', list(data['models'].keys()))
print('Targets:', data['target_names'])
"
```

#### 2.2 PINN Básico (5-10 minutos)

```bash
python run_sprint3_pinn.py
```

**¿Qué hace?**
1. Carga datos procesados
2. Crea PINN (39 → 128 → 128 → 64 → 32 → 3)
3. Entrena con pérdida de datos (física deshabilitada por falta mdot_air)
4. Evalúa y compara con LightGBM
5. Genera plots

**Archivos generados:**
```
models/
├── pinn_model.keras
└── pinn_best_weights.weights.h5

results/
└── pinn_vs_baselines.csv

plots/sprint3/
└── pinn_training_history.png
```

**Resultados esperados (Test Set):**
- UCAOT: R² ≈ 0.85
- UCWOT: R² ≈ 0.65
- UCAF: R² ≈ 0.00

**Verificación:**
```bash
python -c "
import pandas as pd
df = pd.read_csv('results/pinn_vs_baselines.csv')
print(df[['Target', 'Model', 'R2']].to_string(index=False))
"
```

#### 2.3 PINN Pre-entrenado (10-15 minutos)

```bash
python run_sprint3_pinn_pretrain.py
```

**¿Qué hace?**
1. **Fase 1 (50 épocas):** Pre-entrenamiento sin física
2. **Fase 2 (50 épocas):** Fine-tuning con física gradual
3. Evalúa y compara
4. Genera plots

**Archivos generados:**
```
models/
├── pinn_pretrained.keras
├── pinn_pretrained.weights.h5
└── pinn_finetuned.weights.h5

results/
└── pinn_pretrained_vs_baselines.csv

plots/sprint3/
└── pinn_pretrain_history.png
```

**Resultados esperados (Test Set):**
- UCAOT: R² ≈ 0.37
- UCWOT: R² ≈ 0.88
- UCAF: R² ≈ -0.08

---

### Sprint 3: Sistema Híbrido (1-2 minutos)

```bash
python test_hybrid_simple.py
```

**¿Qué hace?**
1. Carga LightGBM y datos de test
2. Hace predicciones en 8,432 muestras
3. Valida física (5 reglas)
4. Compara con resultados previos
5. Genera reporte

**Archivo generado:**
```
results/
└── hybrid_system_test.csv
```

**Resultados esperados:**
- LightGBM: R² = 0.75-0.92
- Violaciones física: 0%
- Confianza: 100%

**Verificación:**
```bash
tail -20 hybrid_test_simple.log
# Debe mostrar "TEST COMPLETE" sin errores
```

---

### Sprint 4: Deployment FMU (Opcional, 2-5 minutos)

```bash
python deployment/scripts/export_fmu_sensor_inputs.py
```

**¿Qué hace?**
1. Exporta modelo LightGBM a FMU (FMI 2.0)
2. Incluye feature engineering
3. Incluye descaling de outputs
4. Empaqueta como `.fmu`

**Archivo generado:**
```
deployment/fmu/
└── HVACUnitCoolerFMU.fmu  (2.4 MB)
```

**Verificación FMU:**
```bash
python deployment/validation/validate_fmu_predictions.py
```

**Resultado esperado:**
- FMU funciona correctamente
- Predicciones coinciden con modelo original
- R² ≈ 0.78-0.92 en test

---

## 🔍 Verificación de Resultados

### Verificación Completa

Ejecuta este script para verificar todos los resultados:

```python
# verificar_resultados.py
import os
import numpy as np
import pandas as pd
import pickle

print("="*60)
print(" VERIFICACIÓN DE RESULTADOS")
print("="*60)

# 1. Verificar datos procesados
try:
    X_train = np.load('data/processed_no_leakage/X_train_scaled.npy')
    X_test = np.load('data/processed_no_leakage/X_test_scaled.npy')
    y_test = np.load('data/processed_no_leakage/y_test_scaled.npy')
    print("\n✓ Datos procesados: OK")
    print(f"  Train: {X_train.shape}")
    print(f"  Test: {X_test.shape}, {y_test.shape}")
except Exception as e:
    print(f"\n✗ Error en datos: {e}")

# 2. Verificar modelo LightGBM
try:
    with open('models/lightgbm_model_no_leakage.pkl', 'rb') as f:
        data = pickle.load(f)
    print("\n✓ LightGBM: OK")
    print(f"  Modelos: {list(data['models'].keys())}")
except Exception as e:
    print(f"\n✗ Error en LightGBM: {e}")

# 3. Verificar resultados
try:
    df = pd.read_csv('results/hybrid_system_test.csv')
    lgbm_results = df[df['Model']=='LightGBM (current test)']
    print("\n✓ Resultados: OK")
    print("\nLightGBM R² (Test Set):")
    for _, row in lgbm_results.iterrows():
        print(f"  {row['Target']}: {row['R2']:.4f}")
except Exception as e:
    print(f"\n✗ Error en resultados: {e}")

# 4. Verificar FMU (opcional)
if os.path.exists('deployment/fmu/HVACUnitCoolerFMU.fmu'):
    print("\n✓ FMU: OK")
    size_mb = os.path.getsize('deployment/fmu/HVACUnitCoolerFMU.fmu') / 1024 / 1024
    print(f"  Tamaño: {size_mb:.2f} MB")
else:
    print("\n○ FMU: No generado (opcional)")

print("\n" + "="*60)
print(" VERIFICACIÓN COMPLETADA")
print("="*60)
```

**Ejecutar:**
```bash
python verificar_resultados.py
```

---

## 📊 Resultados Esperados

### Tabla Resumen

| Componente | Métrica | Valor Esperado | Tiempo |
|------------|---------|----------------|--------|
| **Datos** | Train samples | 39,347 | 5 min |
| **Datos** | Test samples | 8,432 | - |
| **LightGBM** | R² UCAOT | 0.99 ± 0.01 | 30s |
| **LightGBM** | R² UCWOT | 0.99 ± 0.01 | - |
| **LightGBM** | R² UCAF | 1.00 ± 0.01 | - |
| **PINN básico** | R² UCAOT | 0.85 ± 0.05 | 5 min |
| **PINN básico** | R² UCWOT | 0.65 ± 0.10 | - |
| **PINN básico** | R² UCAF | 0.00 ± 0.05 | - |
| **PINN pre-trained** | R² UCAOT | 0.37 ± 0.10 | 10 min |
| **PINN pre-trained** | R² UCWOT | 0.88 ± 0.05 | - |
| **PINN pre-trained** | R² UCAF | -0.08 ± 0.10 | - |
| **Híbrido** | Violaciones | 0% | 1 min |
| **FMU** | Tamaño | ~2.4 MB | 5 min |

### Variabilidad

Los resultados pueden variar ligeramente (±0.01-0.05 en R²) debido a:
- Orden de inicialización random
- Versión exacta de librerías
- Hardware diferente

**Esto es NORMAL y esperado.**

---

## 🐛 Troubleshooting

### Problema 1: Error al cargar datos

```
FileNotFoundError: datos_combinados_entrenamiento*.csv
```

**Solución:**
```bash
# Verificar que el archivo existe
ls data/raw/

# Si no existe, descargar
python scripts/download_training_data.py
```

### Problema 2: TensorFlow no instala

```
ERROR: Could not find a version that satisfies...
```

**Solución:**
```bash
# Instalar versión CPU (más compatible)
pip install tensorflow-cpu==2.15.0

# O versión más reciente compatible
pip install tensorflow==2.16.0
```

### Problema 3: Unicode errors en Windows

```
UnicodeEncodeError: 'charmap' codec can't encode character...
```

**Solución:**
```bash
# Ya está solucionado en los scripts
# Si aún ocurre, ejecutar con:
set PYTHONIOENCODING=utf-8
python script.py
```

### Problema 4: Memoria insuficiente

```
MemoryError: Unable to allocate...
```

**Solución:**
```python
# Editar script para usar menos memoria
# En train_model_no_leakage.py, reducir batch_size
batch_size = 32  # Cambiar de 64 a 32
```

### Problema 5: PINN no entrena

```
Model loss NaN or Inf
```

**Solución:**
```python
# Esto es esperado si falta mdot_air
# La física está deshabilitada
# Resultados de PINN serán pobres (documentado)
```

---

## 📦 Paquetes Descargables

Si tienes problemas con la instalación, descarga paquetes pre-procesados:

### 1. Test Data Package (121 KB)
```bash
wget https://github.com/rferreiroag/Unit_Cooler_CIS/releases/download/v1.0/test_data_package.zip
unzip test_data_package.zip -d data/processed_no_leakage/
```

### 2. Models Package (2 MB)
```bash
wget https://github.com/rferreiroag/Unit_Cooler_CIS/releases/download/v1.0/hvac_models_package.tar.gz
tar -xzf hvac_models_package.tar.gz -C models/
```

### 3. FMU Package (2.4 MB)
```bash
wget https://github.com/rferreiroag/Unit_Cooler_CIS/releases/download/v1.0/HVACUnitCoolerFMU.fmu
mv HVACUnitCoolerFMU.fmu deployment/fmu/
```

---

## 🎯 Validación Final

### Checklist de Reproducibilidad

- [ ] **Instalación**
  - [ ] Entorno virtual creado
  - [ ] Dependencias instaladas
  - [ ] Imports funcionan

- [ ] **Datos**
  - [ ] Sprint 1 ejecutado sin errores
  - [ ] 39,347 muestras train
  - [ ] 8,432 muestras test
  - [ ] 39 features, 3 targets

- [ ] **Modelos**
  - [ ] LightGBM entrenado (R² ≈ 0.99)
  - [ ] PINN básico entrenado (R² ≈ 0.00-0.85)
  - [ ] PINN pre-trained entrenado (R² ≈ -0.08-0.88)

- [ ] **Sistema Híbrido**
  - [ ] Test ejecutado
  - [ ] 0% violaciones física
  - [ ] Resultados guardados

- [ ] **Documentación**
  - [ ] INFORME_TECNICO_FINAL.md leído
  - [ ] RESUMEN_EJECUTIVO.md leído
  - [ ] Resultados entendidos

### Script de Validación Final

```bash
# Ejecutar todos los pasos en secuencia
bash run_complete_pipeline.sh
```

**Contenido de `run_complete_pipeline.sh`:**
```bash
#!/bin/bash

echo "Iniciando pipeline completo..."

# Sprint 1
echo "Sprint 1: Preparación de datos..."
python run_sprint1_pipeline_no_leakage.py

# Sprint 2
echo "Sprint 2: Entrenamiento LightGBM..."
python train_model_no_leakage.py

echo "Sprint 2: Entrenamiento PINN..."
python run_sprint3_pinn.py
python run_sprint3_pinn_pretrain.py

# Sprint 3
echo "Sprint 3: Sistema híbrido..."
python test_hybrid_simple.py

# Verificación
echo "Verificación final..."
python verificar_resultados.py

echo "Pipeline completado!"
```

---

## 📞 Soporte

Si encuentras problemas no documentados aquí:

1. **Revisar documentación:**
   - INFORME_TECNICO_FINAL.md
   - FINAL_RECOMMENDATION.md
   - README.md

2. **Buscar en issues:**
   - https://github.com/rferreiroag/Unit_Cooler_CIS/issues

3. **Crear nuevo issue:**
   - Incluir mensaje de error completo
   - Versiones de Python y librerías
   - Pasos para reproducir

4. **Contacto directo:**
   - Email: [tu.email@universidad.edu]
   - GitHub: @rferreiroag

---

## ✅ Conclusión

Si completaste todos los pasos, ahora tienes:

1. ✅ Datos procesados sin leakage
2. ✅ Modelo LightGBM (R²=0.99-1.00)
3. ✅ Modelos PINN (básico y pre-trained)
4. ✅ Sistema híbrido funcional
5. ✅ Resultados reproducibles
6. ✅ Documentación completa

**¡Felicidades! Has reproducido completamente el proyecto.**

---

**Tiempo total estimado:** 30-60 minutos
**Nivel de dificultad:** Medio
**Pre-requisitos:** Python básico, terminal/cmd

*Última actualización: 24 de Noviembre, 2025*
*Versión: 1.0*
