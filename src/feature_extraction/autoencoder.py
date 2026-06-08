# src/feature_extraction/autoencoder.py 

import warnings
warnings.filterwarnings('ignore')
warnings.filterwarnings('ignore', category=DeprecationWarning)
warnings.filterwarnings('ignore', category=FutureWarning)

import h5py
import numpy as np
import os
import yaml
import pandas as pd
import matplotlib.pyplot as plt
from typing import Dict, Tuple, List, Optional

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

import tensorflow as tf
import keras
from keras import layers
from keras.optimizers import Adam
from keras.callbacks import EarlyStopping, ReduceLROnPlateau


class AutoencoderFeatureExtractor:
    
    BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    
    def __init__(self, config_path: str = None):
        self.config = self._load_config(config_path)

        sig_cfg = self.config.get('signal', {})
        self.fs = sig_cfg.get('fs', 200000)
        self.f_sig = sig_cfg.get('f_sig', 2000)
        self.duration = sig_cfg.get('duration', 0.02)
        self.lut_size = sig_cfg.get('lut_size', 4096)

        ae_cfg = self.config.get('features', {}).get('autoencoder', {})
        self.latent_dim = ae_cfg.get('latent_dim', 32)
        self.epochs = ae_cfg.get('epochs', 100)
        self.batch_size = ae_cfg.get('batch_size', 32)
        self.validation_split = ae_cfg.get('validation_split', 0.2)

        self.n_samples = int(self.fs * self.duration)
        self.input_dim = self.n_samples

        data_cfg = self.config.get('data', {})
        self.source = data_cfg.get('source', 'synthetic')
        
        if self.source == 'synthetic':
            self.data_dir = 'data/synthetic'
        else:
            self.data_dir = data_cfg.get('real', {}).get('raw_dir', 'data/real/raw')

        self.autoencoder = None
        self.encoder = None
        self.history = None
        
        print(f"[AutoencoderExtractor] Initialized: source={self.source}, "
              f"latent_dim={self.latent_dim}, epochs={self.epochs}")

    def _find_config(self) -> Optional[str]:
        candidates = [
            os.path.join(self.BASE_DIR, 'configs', 'config.yaml'),
            os.path.join(self.BASE_DIR, 'config.yaml'),
            'config.yaml',
            '../config.yaml',
        ]
        for path in candidates:
            if os.path.exists(path):
                return path
        return None

    def _load_config(self, config_path: str = None) -> Dict:
        if config_path is None:
            config_path = self._find_config()
        
        if config_path and os.path.exists(config_path):
            try:
                with open(config_path, 'r', encoding='utf-8') as f:
                    cfg = yaml.safe_load(f)
                if cfg is not None:
                    print(f"[AutoencoderExtractor] Loaded config: {config_path}")
                    return cfg
            except Exception as e:
                print(f"[AutoencoderExtractor] Error loading config: {e}")
        
        print("[AutoencoderExtractor] Using default configuration")
        return self._default_config()

    def _default_config() -> Dict:
        return {
            'signal': {'fs': 200000, 'f_sig': 2000, 'duration': 0.02, 'lut_size': 4096},
            'data': {'source': 'synthetic'},
            'features': {'autoencoder': {
                'latent_dim': 32, 'epochs': 100, 'batch_size': 32, 'validation_split': 0.2
            }},
            'output': {'models_dir': 'models', 'results_dir': 'results', 'verbose': True}
        }

    def load_signal_file(filepath: str) -> Dict:
        ext = os.path.splitext(filepath)[1].lower()
        
        if ext == '.npz':
            data = np.load(filepath, allow_pickle=True)
            return {
                'sin_float': data['sin_float'],
                'cos_float': data['cos_float']
            }
        elif ext == '.csv':
            df = pd.read_csv(filepath)
            return {
                'sin_float': df['sin_float'].values,
                'cos_float': df['cos_float'].values
            }
        else:
            raise ValueError(f"Unsupported format: {ext}")

    def load_data_by_source(self) -> Tuple[List, np.ndarray, List]:
        source = self.source
        
        signals = []
        labels = []
        filenames = []

        if source == 'synthetic':
            data_dir = 'data/synthetic/raw'
            labels_file = 'data/synthetic/labels/labels.csv'
            
            if not os.path.exists(data_dir):
                raise FileNotFoundError(
                    f"Synthetic data not found: {data_dir}. "
                    f"Run 'python src/generate_signals.py' first."
                )
            
            if os.path.exists(labels_file):
                labels_df = pd.read_csv(labels_file, sep=';')
                label_map = dict(zip(labels_df['signal_id'], labels_df['class_label']))
            else:
                label_map = {}

            for fname in sorted(os.listdir(data_dir)):
                if fname.endswith('.npz'):
                    data = np.load(os.path.join(data_dir, fname), allow_pickle=True)
                    signals.append((data['sin_float'], data['cos_float']))
                    sid = fname.replace('.npz', '')
                    labels.append(label_map.get(sid, -1))
                    filenames.append(fname)

        elif source == 'real':
            real_cfg = self.config.get('data', {}).get('real', {})
            data_dir = real_cfg.get('raw_dir', 'data/real/raw')
            file_pattern = real_cfg.get('file_pattern', None)
            
            if not os.path.exists(data_dir):
                raise FileNotFoundError(f"Real data directory not found: {data_dir}")
            
            extensions = ('.npz', '.csv')
            files = sorted([f for f in os.listdir(data_dir) if f.endswith(extensions)])
            
            if file_pattern:
                import fnmatch
                files = [f for f in files if fnmatch.fnmatch(f, file_pattern)]

            label_map = {}
            for label_loc in [
                os.path.join(data_dir, 'labels.csv'),
                os.path.join(os.path.dirname(data_dir), 'labels', 'labels.csv'),
            ]:
                if os.path.exists(label_loc):
                    lbl_df = pd.read_csv(label_loc, sep=';')
                    if 'signal_id' in lbl_df.columns:
                        label_map = dict(zip(lbl_df['signal_id'], lbl_df['class_label']))
                    elif 'filename' in lbl_df.columns:
                        label_map = dict(zip(lbl_df['filename'], lbl_df['class_label']))
                    break
            
            for fname in files:
                try:
                    sig = self.load_signal_file(os.path.join(data_dir, fname))
                    signals.append((sig['sin_float'], sig['cos_float']))
                    filenames.append(fname)
                    sid = fname.replace('.npz', '').replace('.csv', '')
                    labels.append(label_map.get(sid, label_map.get(fname, -1)))
                except Exception as e:
                    print(f"  Warning: Could not load {fname}: {e}")
        else:
            raise ValueError(f"Unknown data source: {source}")

        return signals, np.array(labels), filenames
    
    def build_model(self):
        total_input_dim = self.input_dim * 2  
        
        input_layer = layers.Input(shape=(total_input_dim,), name='encoder_input')
        
        # Encoder
        x = layers.Dense(1024, activation='relu', name='enc_dense1')(input_layer)
        x = layers.BatchNormalization(name='enc_bn1')(x)
        x = layers.Dropout(0.2, name='enc_dropout1')(x)
        
        x = layers.Dense(512, activation='relu', name='enc_dense2')(x)
        x = layers.BatchNormalization(name='enc_bn2')(x)
        x = layers.Dropout(0.2, name='enc_dropout2')(x)
        
        x = layers.Dense(256, activation='relu', name='enc_dense3')(x)
        x = layers.BatchNormalization(name='enc_bn3')(x)
        
        x = layers.Dense(128, activation='relu', name='enc_dense4')(x)
        x = layers.BatchNormalization(name='enc_bn4')(x)
        
        # Latent space
        latent = layers.Dense(self.latent_dim, activation='tanh', name='latent')(x)
        
        # Decoder
        x = layers.Dense(128, activation='relu', name='dec_dense1')(latent)
        x = layers.BatchNormalization(name='dec_bn1')(x)
        
        x = layers.Dense(256, activation='relu', name='dec_dense2')(x)
        x = layers.BatchNormalization(name='dec_bn2')(x)
        
        x = layers.Dense(512, activation='relu', name='dec_dense3')(x)
        x = layers.BatchNormalization(name='dec_bn3')(x)
        x = layers.Dropout(0.2, name='dec_dropout1')(x)
        
        x = layers.Dense(1024, activation='relu', name='dec_dense4')(x)
        x = layers.BatchNormalization(name='dec_bn4')(x)
        x = layers.Dropout(0.2, name='dec_dropout2')(x)
        
        output_layer = layers.Dense(total_input_dim, activation='tanh', name='decoder_output')(x)

        self.autoencoder = keras.Model(input_layer, output_layer, name='autoencoder')
        self.encoder = keras.Model(input_layer, latent, name='encoder')

        self.autoencoder.compile(optimizer=Adam(learning_rate=0.001), loss='mse', metrics=['mae'])
        
        return self.autoencoder

    def prepare_data(self, signals: List[Tuple]) -> Tuple[np.ndarray, np.ndarray]:
        X = []
        for sin_sig, cos_sig in signals:
            combined = np.concatenate([sin_sig[:self.input_dim], cos_sig[:self.input_dim]])
            X.append(combined)
        
        X = np.array(X)
        
        # Normalize to [-1, 1]
        X = 2 * (X - X.min()) / (X.max() - X.min()) - 1
        
        # Split
        split_idx = int(len(X) * (1 - self.validation_split))
        indices = np.random.permutation(len(X))
        X = X[indices]
        
        return X[:split_idx], X[split_idx:]

    def train(self, train_data: np.ndarray, val_data: np.ndarray = None, save_plots: bool = True):
        if self.autoencoder is None:
            self.build_model()
        
        callbacks = [
            EarlyStopping(
                monitor='val_loss' if val_data is not None else 'loss',
                patience=15,
                restore_best_weights=True,
                verbose=0
            ),
            ReduceLROnPlateau(
                monitor='val_loss' if val_data is not None else 'loss',
                factor=0.5,
                patience=5,
                min_lr=1e-6,
                verbose=0
            )
        ]
        
        validation_data = (val_data, val_data) if val_data is not None else None
        verbose = 1 if self.config.get('output', {}).get('verbose', True) else 0
        
        self.history = self.autoencoder.fit(
            train_data, train_data,
            epochs=self.epochs,
            batch_size=self.batch_size,
            validation_data=validation_data,
            callbacks=callbacks,
            verbose=verbose
        )

        if save_plots:
            self._plot_training_history()
        
        return self.history


    def _plot_training_history(self):
        if self.history is None:
            print("No training history available.")
            return
        
        hist = self.history.history
        epochs_range = range(1, len(hist['loss']) + 1)

        plots_dir = self.config.get('output', {}).get('plots_dir', 'outputs/plots')
        if self.source == 'synthetic':
            save_dir = os.path.join(self.BASE_DIR, plots_dir, 'synthetic', 'training')
        else:
            save_dir = os.path.join(self.BASE_DIR, plots_dir, 'real', 'training')
        
        os.makedirs(save_dir, exist_ok=True)

        fig, axs = plt.subplots(3, 1, figsize=(18, 10))
        fig.suptitle('Autoencoder Training History', fontsize=14, fontweight='bold')
        
        # 1. Loss
        axs[0].plot(epochs_range, hist['loss'], 'b-', linewidth=2, label='Training Loss')
        axs[0].plot(epochs_range, hist['val_loss'], 'r-', linewidth=2, label='Validation Loss')
        axs[0].set_title('Model Loss')
        axs[0].set_xlabel('Epoch')
        axs[0].set_ylabel('Loss (MSE)')
        axs[0].legend()
        axs[0].grid(True, alpha=0.3)
        best_epoch = hist['val_loss'].index(min(hist['val_loss'])) + 1
        best_val = min(hist['val_loss'])
        axs[0].axvline(x=best_epoch, color='g', linestyle='--', alpha=0.5, 
                        label=f'Best: epoch {best_epoch}')
        axs[0].scatter(best_epoch, best_val, color='g', s=100, zorder=5)
        axs[0].legend()
        
        # 2. MAE
        axs[1].plot(epochs_range, hist['mae'], 'b-', linewidth=2, label='Training MAE')
        axs[1].plot(epochs_range, hist['val_mae'], 'r-', linewidth=2, label='Validation MAE')
        axs[1].set_title('Model MAE')
        axs[1].set_xlabel('Epoch')
        axs[1].set_ylabel('MAE')
        axs[1].legend()
        axs[1].grid(True, alpha=0.3)
        
        # 3. Loss 
        axs[2].semilogy(epochs_range, hist['loss'], 'b-', linewidth=2, label='Training Loss')
        axs[2].semilogy(epochs_range, hist['val_loss'], 'r-', linewidth=2, label='Validation Loss')
        axs[2].set_title('Model Loss (Log Scale)')
        axs[2].set_xlabel('Epoch')
        axs[2].set_ylabel('Loss (MSE) - log scale')
        axs[2].legend()
        axs[2].grid(True, alpha=0.3)
 
        axs[2].axis('off')
        
        plt.tight_layout()

        plot_path = os.path.join(save_dir, 'training_history.png')
        plt.savefig(plot_path)
        plt.close()
        print(f"Training plot saved to: {os.path.relpath(plot_path, self.BASE_DIR)}")
        

    def extract_features(self, signals: List[Tuple]) -> np.ndarray:
        if self.encoder is None:
            raise ValueError("Model not trained. Call train() first.")
        
        X = []
        for sin_sig, cos_sig in signals:
            combined = np.concatenate([sin_sig[:self.input_dim], cos_sig[:self.input_dim]])
            X.append(combined)
        
        X = np.array(X)
        X = 2 * (X - X.min()) / (X.max() - X.min()) - 1
        
        return self.encoder.predict(X, verbose=0)

    def compute_reconstruction_error(self, signals: List[Tuple]) -> np.ndarray:
        if self.autoencoder is None:
            raise ValueError("Model not trained. Call train() first.")
        
        X = []
        for sin_sig, cos_sig in signals:
            combined = np.concatenate([sin_sig[:self.input_dim], cos_sig[:self.input_dim]])
            X.append(combined)
        
        X = np.array(X)
        X = 2 * (X - X.min()) / (X.max() - X.min()) - 1
        
        X_pred = self.autoencoder.predict(X, verbose=0)
        mse = np.mean((X - X_pred)**2, axis=1)
        
        return mse

    def save_model(self, filepath: str = None):
        if self.autoencoder is None:
            raise ValueError("No model to save. Train first.")
        
        if filepath is None:
            models_dir = self.config.get('output', {}).get('models_dir', 'models')
            os.makedirs(models_dir, exist_ok=True)
            filepath = os.path.join(models_dir, 'autoencoder.h5')
        
        self.autoencoder.save(filepath, save_format='h5')
        print(f"Model saved to: {filepath}")

    def load_model(self, filepath: str):
        self.autoencoder = keras.models.load_model(filepath)
        self.encoder = keras.Model(
            self.autoencoder.input,
            self.autoencoder.get_layer('latent').output
        )
        print(f"Model loaded from: {filepath}")
    
    def run_pipeline(self) -> Tuple[np.ndarray, np.ndarray, pd.DataFrame]:
        signals, y, fnames = self.load_data_by_source()
        
        if len(signals) == 0:
            raise ValueError("No signals loaded!")

        train_data, val_data = self.prepare_data(signals)

        print(f"\n[AutoencoderExtractor] Training autoencoder...")
        self.train(train_data, val_data)

        print(f"\n[AutoencoderExtractor] Extracting features...")
        X = self.extract_features(signals)

        feature_names = [f'ae_feature_{i}' for i in range(self.latent_dim)]
        df = pd.DataFrame(X, columns=feature_names)
        df.insert(0, 'filename', fnames)
        df['label'] = y

        if self.source == 'synthetic':
            output_dir = os.path.join('data', 'synthetic', 'processed')
        else:
            real_cfg = self.config.get('data', {}).get('real', {})
            output_dir = real_cfg.get('processed_dir', os.path.join('data', 'real', 'processed'))

        full_output_dir = os.path.join(self.BASE_DIR, output_dir)
        os.makedirs(full_output_dir, exist_ok=True)

        output_path = os.path.join(full_output_dir, 'autoencoder_features.csv')
        df.to_csv(output_path, index=False, float_format='%.6f', sep=';')
        print(f"Features saved to: {os.path.relpath(output_path, self.BASE_DIR)}")

        self.save_model()
        
        return X, y, df


if __name__ == "__main__":
    print("\n" + "="*60)
    print("AUTOENCODER FEATURE EXTRACTION")
    print("="*60)

    extractor = AutoencoderFeatureExtractor()

    X, y, df = extractor.run_pipeline()