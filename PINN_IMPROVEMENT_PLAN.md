# Plan para Mejorar el Rendimiento del PINN

## Estado Actual
- **PINN R²:** UCAOT=0.845, UCWOT=0.653, UCAF=0.004
- **Baseline R²:** UCAOT=0.993, UCWOT=0.998, UCAF=1.000 (LightGBM)
- **Problema principal:** Pérdida de física deshabilitada (falta mdot_air)

## Estrategias de Mejora

### 🔧 Estrategia 1: Estimar mdot_air sin Data Leakage

#### Opción 1A: Usar correlaciones físicas
```python
# Estimar mdot_air usando:
# - Presión del ventilador (UCWDP)
# - Velocidad del ventilador (UCFS)
# - Geometría del sistema (constante)
# mdot_air ≈ rho_air * A * v_air
# donde v_air se estima de UCFS y presión
```

**Ventajas:**
- No usa targets
- Físicamente justificado
- Permite habilitar pérdida de física

**Desventajas:**
- Requiere calibración
- Puede ser impreciso

#### Opción 1B: Modelo auxiliar para mdot_air
```python
# 1. Entrenar modelo auxiliar: inputs -> UCAF
# 2. UCAF -> mdot_air
# 3. Usar mdot_air estimado en PINN

# Importante: Entrenar en train, validar en val/test
```

**Ventajas:**
- Más preciso que correlaciones
- Permite cerrar el balance de energía

**Desventajas:**
- Propagación de errores
- Mayor complejidad

### 🎨 Estrategia 2: Modificar Restricciones Físicas

#### Opción 2A: Restricciones sin mdot_air
```python
# Usar solo restricciones que no requieren mdot_air:
# 1. Temperatura de aproximación (approach temperature)
# 2. Segunda ley de termodinámica (entropía)
# 3. Límites físicos (T_out debe estar entre T_in y T_ambient)
# 4. Monotonía (más flujo -> más transferencia)
```

#### Opción 2B: Pérdida de física parcial
```python
# Balance de energía solo en lado del agua:
# Q_water = mdot_water * Cp_water * (UCWIT - UCWOT)
# + Restricciones de límites físicos
```

### 🏗️ Estrategia 3: Mejorar Arquitectura y Training

#### 3A: Pre-entrenamiento + Fine-tuning
```bash
# Ya existe: run_sprint3_pinn_pretrain.py
# Fase 1: MLP puro (50 épocas)
# Fase 2: Introducir física gradualmente (50 épocas)
```

#### 3B: Arquitectura optimizada
```python
# - Más capas/neuronas: [256, 256, 128, 128, 64, 32]
# - Batch normalization entre capas
# - Skip connections (ResNet-like)
# - Attention mechanism para features importantes
```

#### 3C: Hiperparámetros
```python
# - Learning rate: 1e-4 con cosine annealing
# - Dropout: 0.1-0.3
# - Batch size: 128 o 256
# - Lambda physics: 0.01-0.1 (ajustar según balance)
# - Optimizer: Adam con weight decay
```

### 🔄 Estrategia 4: Hybrid Approach (PINN + Ensemble)

```python
# Combinar PINN con modelos baseline:
# prediction_final = alpha * PINN + (1-alpha) * LightGBM
# donde alpha depende de la confianza en restricciones físicas
```

### 📊 Estrategia 5: Multi-Task Learning

```python
# Entrenar PINN para múltiples tareas:
# 1. Predecir outputs (UCAOT, UCWOT, UCAF)
# 2. Predecir cantidades físicas (Q_water, efficiency, etc.)
# 3. Minimizar violaciones de física
```

## 🎯 Implementación Recomendada (Paso a Paso)

### Fase 1: Quick Win - Pre-entrenamiento
```bash
python run_sprint3_pinn_pretrain.py
```
**Esperado:** R² mejora a ~0.90 (basado en literatura)

### Fase 2: Habilitar Física Parcial
```python
# Modificar pinn_model.py:
# 1. Agregar estimación de mdot_air
# 2. Implementar restricciones sin mdot_air
# 3. Balance de energía solo en agua
```
**Esperado:** R² mejora adicional 0.02-0.05

### Fase 3: Optimización de Hiperparámetros
```python
# Usar Optuna o similar para buscar:
# - hidden_layers
# - dropout
# - lambda_physics
# - learning_rate
```
**Esperado:** R² mejora adicional 0.01-0.03

### Fase 4: Arquitectura Avanzada
```python
# Implementar:
# - Batch normalization
# - Skip connections
# - Feature attention
```
**Esperado:** R² converge a ~0.95-0.97

## 📈 Expectativas Realistas

### ¿Puede PINN superar a LightGBM?

**Escenarios donde PINN puede ganar:**
1. ✅ **Extrapolación:** Fuera del rango de entrenamiento
2. ✅ **Datos limitados:** Con pocas muestras
3. ✅ **Consistencia física:** Garantizar predicciones físicamente válidas
4. ✅ **Robustez:** Menos sensible a outliers

**Escenarios donde LightGBM probablemente gane:**
1. ❌ **Interpolación:** Dentro del rango de entrenamiento
2. ❌ **Datos abundantes:** Con 39,347 muestras de entrenamiento
3. ❌ **Patrones complejos no-físicos:** Interacciones no capturadas por física

### Meta Realista para este Dataset

Con las mejoras propuestas:
- **UCAOT:** R² = 0.92-0.95 (vs LightGBM 0.993)
- **UCWOT:** R² = 0.90-0.93 (vs LightGBM 0.998)
- **UCAF:** R² = 0.85-0.90 (vs LightGBM 1.000)

**Valor agregado del PINN:**
- Predicciones físicamente consistentes
- Mejor extrapolación
- Interpretabilidad (conocemos las ecuaciones)
- Certificación para sistemas críticos

## 🚀 Próximos Pasos Inmediatos

1. **Ejecutar pre-entrenamiento:**
   ```bash
   python run_sprint3_pinn_pretrain.py
   ```

2. **Implementar estimación de mdot_air:**
   - Crear función en feature_engineering
   - Usar correlación de ventilador o modelo auxiliar

3. **Modificar restricciones físicas:**
   - Habilitar balance parcial
   - Agregar límites físicos

4. **Optimizar hiperparámetros:**
   - Grid search o Bayesian optimization
   - Validación cruzada temporal

## 📚 Referencias

- **PINN papers:** Raissi et al. (2019) - "Physics-informed neural networks"
- **Thermal systems:** Tartakovsky et al. (2020) - "Physics-Informed Deep Learning"
- **HVAC modeling:** Chen et al. (2021) - "Deep learning for building energy"

---

**Conclusión:** El PINN puede acercarse al baseline (~90-95% del performance) pero difícilmente lo superará en este dataset con muchos datos. Su valor está en la consistencia física y extrapolación.
