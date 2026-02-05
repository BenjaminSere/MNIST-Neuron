import gzip
import pickle
import numpy as np
from pathlib import Path

class MNISTDataset:
    _cache = None  # cache global pour éviter de recharger plusieurs fois

    def __new__(cls, data_path, set_name="train"):
        if cls._cache is not None:
            print("⚡ Dataset déjà en mémoire (cache global).")
            return cls._cache
        instance = super().__new__(cls)
        cls._cache = instance
        return instance

    def __init__(self, data_path: str | Path, set_name: str = "train"):
        if hasattr(self, "images"):
            return  # évite de recharger si déjà initialisé
        self.data_path = Path(data_path)
        self.set_name = set_name
        self.cache_path = Path(f"data\mnist_cache_{set_name}.npz")
        self._load()

    def _load(self):
        if self.cache_path.exists():
            print("⚡ Chargement rapide depuis le cache disque.")
            npz = np.load(self.cache_path)
            self.images = npz["images"]
            self.labels = npz["labels"]
        else:
            print("⏳ Chargement initial depuis gzip...")
            with gzip.open(self.data_path, "rb") as f:
                train_set, valid_set, test_set = pickle.load(f, encoding="latin1")

            data_map = {"train": train_set, "valid": valid_set, "test": test_set}
            if self.set_name not in data_map:
                raise ValueError(f"Set inconnu : {self.set_name}. Choisir 'train', 'valid' ou 'test'.")
            
            images, labels = data_map[self.set_name]
            self.images = images.astype(np.float32)  # garder en float pour normalisation
            self.labels = labels.astype(int)

            np.savez_compressed(self.cache_path, images=self.images, labels=self.labels)
            print(f"✅ Cache créé : {self.cache_path}")

    def __len__(self):
        return len(self.images)

    def __getitem__(self, key):
        # key peut être un int ou un tuple (idx, as_2d)
        if isinstance(key, tuple):
            idx, as_2d = key
        else:
            idx = key
            as_2d = False

        if idx < 0 or idx >= len(self.images):
            raise IndexError(f"Index {idx} hors limites.")

        img = self.images[idx]
        if as_2d:
            img = img.reshape(28, 28)
        return idx, img, self.labels[idx]


    def get_all_images(self, as_2d: bool = False):
        """Retourne toutes les images dans un array numpy."""
        if as_2d:
            return self.images.reshape(-1, 28, 28)
        return self.images
