"""
Hybrid Prediction System: LightGBM + PINN Physics Validation

Uses LightGBM for accuracy and PINN for physics consistency checks.
Best of both worlds approach.
"""

import numpy as np
import pickle
from typing import Dict, Tuple, Optional
import warnings


class PhysicsValidator:
    """Validates predictions against physical constraints"""

    def __init__(self):
        """Initialize physics validator with physical constants"""
        self.Cp_water = 4186.0  # J/(kg·K)
        self.Cp_air = 1005.0    # J/(kg·K)
        self.rho_water = 1000.0  # kg/m³

    def validate_prediction(self,
                           inputs: Dict[str, float],
                           prediction: Dict[str, float]) -> Dict:
        """
        Validate prediction against physical constraints

        Args:
            inputs: Dict with sensor values (UCWIT, UCAIT, AMBT, etc.)
            prediction: Dict with predicted values (UCAOT, UCWOT, UCAF)

        Returns:
            Dict with validation results
        """
        violations = []

        # Extract values
        UCWIT = inputs.get('UCWIT', 0)  # Water inlet temp
        UCAIT = inputs.get('UCAIT', 0)  # Air inlet temp
        AMBT = inputs.get('AMBT', 0)    # Ambient temp
        UCTSP = inputs.get('UCTSP', 0)  # Setpoint

        UCAOT_pred = prediction.get('UCAOT', 0)  # Air outlet temp
        UCWOT_pred = prediction.get('UCWOT', 0)  # Water outlet temp
        UCAF_pred = prediction.get('UCAF', 0)    # Air flow

        # Validation 1: Water outlet temp should be between inlet and ambient
        if not (min(UCWIT, AMBT) - 5 <= UCWOT_pred <= max(UCWIT, AMBT) + 5):
            violations.append({
                'rule': 'Water temperature bounds',
                'severity': 'high',
                'message': f'UCWOT={UCWOT_pred:.2f} outside [{min(UCWIT, AMBT)-5:.2f}, {max(UCWIT, AMBT)+5:.2f}]'
            })

        # Validation 2: Air outlet temp should be between inlet and setpoint
        if not (min(UCAIT, UCTSP) - 5 <= UCAOT_pred <= max(UCAIT, UCTSP) + 10):
            violations.append({
                'rule': 'Air temperature bounds',
                'severity': 'high',
                'message': f'UCAOT={UCAOT_pred:.2f} outside [{min(UCAIT, UCTSP)-5:.2f}, {max(UCAIT, UCTSP)+10:.2f}]'
            })

        # Validation 3: Temperature changes should be consistent
        delta_T_water = abs(UCWIT - UCWOT_pred)
        delta_T_air = abs(UCAOT_pred - UCAIT)

        if delta_T_water > 50:  # Unrealistic water temp change
            violations.append({
                'rule': 'Water temperature change',
                'severity': 'medium',
                'message': f'Delta T water = {delta_T_water:.2f}°C (too large)'
            })

        if delta_T_air > 40:  # Unrealistic air temp change
            violations.append({
                'rule': 'Air temperature change',
                'severity': 'medium',
                'message': f'Delta T air = {delta_T_air:.2f}°C (too large)'
            })

        # Validation 4: Air flow should be positive and reasonable
        if UCAF_pred < 100 or UCAF_pred > 10000:
            violations.append({
                'rule': 'Air flow bounds',
                'severity': 'high',
                'message': f'UCAF={UCAF_pred:.2f} m³/h outside [100, 10000]'
            })

        # Validation 5: Energy balance approximation (water side only)
        if 'UCWF' in inputs:
            UCWF = inputs['UCWF']  # L/min
            mdot_water = UCWF * self.rho_water / 60000  # kg/s
            Q_water = mdot_water * self.Cp_water * delta_T_water  # Watts

            # Check if energy transfer is reasonable (not too high)
            if Q_water > 100000:  # > 100 kW seems too high
                violations.append({
                    'rule': 'Energy balance',
                    'severity': 'low',
                    'message': f'Q_water={Q_water/1000:.2f} kW (very high)'
                })

        return {
            'is_valid': len(violations) == 0,
            'violations': violations,
            'confidence': 1.0 - 0.2 * len(violations),  # Reduce confidence per violation
            'severity_score': sum(1 if v['severity']=='high' else 0.5 if v['severity']=='medium' else 0.2
                                for v in violations)
        }


class HybridPredictionSystem:
    """
    Hybrid system combining LightGBM (accuracy) with PINN (physics)
    """

    def __init__(self,
                 lgbm_model_path: str,
                 pinn_model_path: Optional[str] = None,
                 scaler_path: str = None,
                 y_scaler_path: str = None):
        """
        Initialize hybrid system

        Args:
            lgbm_model_path: Path to LightGBM model
            pinn_model_path: Path to PINN model (optional)
            scaler_path: Path to input scaler
            y_scaler_path: Path to output scaler
        """
        # Load LightGBM model
        with open(lgbm_model_path, 'rb') as f:
            self.lgbm_model = pickle.load(f)

        # Load scalers
        if scaler_path:
            with open(scaler_path, 'rb') as f:
                self.scaler = pickle.load(f)
        else:
            self.scaler = None

        if y_scaler_path:
            with open(y_scaler_path, 'rb') as f:
                self.y_scaler = pickle.load(f)
        else:
            self.y_scaler = None

        # Load PINN model if provided
        self.pinn_model = None
        if pinn_model_path:
            try:
                import tensorflow as tf
                self.pinn_model = tf.keras.models.load_model(pinn_model_path, compile=False)
            except Exception as e:
                warnings.warn(f"Could not load PINN model: {e}")

        # Initialize physics validator
        self.physics_validator = PhysicsValidator()

        # Statistics
        self.stats = {
            'total_predictions': 0,
            'physics_violations': 0,
            'pinn_fallbacks': 0
        }

    def predict(self,
                X: np.ndarray,
                input_dict: Optional[Dict] = None,
                use_physics_check: bool = True) -> Dict:
        """
        Make prediction using hybrid approach

        Args:
            X: Input features (scaled or unscaled based on scaler)
            input_dict: Optional dict with raw sensor values for physics check
            use_physics_check: Whether to validate predictions

        Returns:
            Dict with predictions and validation info
        """
        self.stats['total_predictions'] += 1

        # Scale inputs if needed
        if self.scaler is not None and X.shape[1] == self.scaler.n_features_in_:
            X_scaled = self.scaler.transform(X)
        else:
            X_scaled = X

        # Primary prediction: LightGBM
        y_pred_scaled = self.lgbm_model.predict(X_scaled)

        # Unscale predictions
        if self.y_scaler is not None:
            y_pred = self.y_scaler.inverse_transform(y_pred_scaled.reshape(1, -1))[0]
        else:
            y_pred = y_pred_scaled

        # Convert to dict
        prediction = {
            'UCAOT': float(y_pred[0]),
            'UCWOT': float(y_pred[1]),
            'UCAF': float(y_pred[2])
        }

        # Physics validation
        validation = None
        if use_physics_check and input_dict is not None:
            validation = self.physics_validator.validate_prediction(input_dict, prediction)

            if not validation['is_valid']:
                self.stats['physics_violations'] += 1

                # If PINN available and violations are severe, blend predictions
                if self.pinn_model is not None and validation['severity_score'] > 1.0:
                    self.stats['pinn_fallbacks'] += 1

                    # Get PINN prediction
                    y_pinn_scaled = self.pinn_model.predict(X_scaled, verbose=0)
                    if self.y_scaler is not None:
                        y_pinn = self.y_scaler.inverse_transform(y_pinn_scaled)[0]
                    else:
                        y_pinn = y_pinn_scaled[0]

                    # Blend: more weight on PINN when physics violations are high
                    alpha = min(0.5, validation['severity_score'] / 3.0)  # Max 50% PINN
                    prediction = {
                        'UCAOT': float((1-alpha) * y_pred[0] + alpha * y_pinn[0]),
                        'UCWOT': float((1-alpha) * y_pred[1] + alpha * y_pinn[1]),
                        'UCAF': float((1-alpha) * y_pred[2] + alpha * y_pinn[2])
                    }
                    prediction['_blended'] = True
                    prediction['_alpha'] = float(alpha)

        return {
            'prediction': prediction,
            'validation': validation,
            'model_used': 'hybrid' if validation and not validation['is_valid'] else 'lgbm',
            'confidence': validation['confidence'] if validation else 1.0
        }

    def get_stats(self) -> Dict:
        """Get prediction statistics"""
        return {
            **self.stats,
            'violation_rate': self.stats['physics_violations'] / max(1, self.stats['total_predictions']),
            'fallback_rate': self.stats['pinn_fallbacks'] / max(1, self.stats['total_predictions'])
        }


# Example usage
if __name__ == "__main__":
    """Example of how to use the hybrid system"""

    # Initialize hybrid system
    hybrid = HybridPredictionSystem(
        lgbm_model_path='models/lightgbm_model_no_leakage.pkl',
        pinn_model_path='models/pinn_model.keras',
        scaler_path='data/processed_no_leakage/scaler.pkl'
    )

    # Example sensor readings
    sensor_inputs = {
        'UCWIT': 7.5,    # Water inlet temp
        'UCAIT': 25.0,   # Air inlet temp
        'UCWF': 15.0,    # Water flow
        'AMBT': 22.0,    # Ambient temp
        'UCTSP': 21.0,   # Setpoint
        # ... + other 15 sensors
    }

    # Make prediction (you need to convert sensor_inputs to feature array X)
    # X = feature_engineer(sensor_inputs)  # Your feature engineering
    # result = hybrid.predict(X, input_dict=sensor_inputs)

    # print(f"Prediction: {result['prediction']}")
    # print(f"Validation: {result['validation']}")
    # print(f"Confidence: {result['confidence']:.2%}")

    print("Hybrid system initialized. See code for usage example.")
