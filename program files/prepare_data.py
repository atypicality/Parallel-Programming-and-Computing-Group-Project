import glob
import sys
import numpy as np
import librosa

def build_spectrogram_bin(audio_dir, out_path, n_fft=4094, target_cols=131072):
    # n_fft=4094 -> F = n_fft // 2 + 1 = 2048 frequency bins
    files = sorted(glob.glob(f"{audio_dir}/**/*.mp3", recursive=True) +
                   glob.glob(f"{audio_dir}/**/*.wav", recursive=True))
    if not files:
        raise RuntimeError(f"No audio files found in {audio_dir}")

    specs = []
    total_t = 0
    for path in files:
        y, _ = librosa.load(path, sr=22050, mono=True)
        S = np.abs(librosa.stft(y, n_fft=n_fft, hop_length=512)).astype(np.float32)
        specs.append(S)
        total_t += S.shape[1]
        if total_t >= target_cols:
            break

    V = np.concatenate(specs, axis=1)
    # Tile if corpus is shorter than target_cols
    while V.shape[1] < target_cols:
        V = np.concatenate([V, V], axis=1)
    V = np.ascontiguousarray(V[:, :target_cols], dtype=np.float32)
    V.tofile(out_path)
    print(f"Wrote {out_path}: shape={V.shape}, size={V.nbytes / 1e9:.2f} GB")

if __name__ == "__main__":
    build_spectrogram_bin(sys.argv[1], sys.argv[2], target_cols=int(sys.argv[3]))